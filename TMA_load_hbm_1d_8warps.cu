// =============================================================================
//  TMA_load_hbm_1d_8warps.cu
//  -------------------------------------------------------------------------
//  Single-SM TMA-LOAD bandwidth benchmark with 8 PARALLEL PRODUCER WARPS.
//
//  Rationale
//  ---------
//  The 1-producer baseline (TMA_load_hbm_1d.cu) has a single warp issuing
//  cp.async.bulk one tile at a time.  That warp can keep at most
//  `kNumStages` requests in flight on the SM's TMA engine.  This benchmark
//  runs 8 INDEPENDENT producer warps that each own:
//      * their own kNumStages SMEM buffers
//      * their own full/empty mbarriers
//      * their own consumer warp (1:1 pairing, no contention)
//      * their own disjoint sub-stream of source tiles in GMEM
//
//  The goal is to measure whether the per-SM TMA load bandwidth scales
//  past the single-warp ceiling, and if so, what the true single-SM
//  ceiling is.  Each producer operates on a different HBM address range,
//  so no two producers share a GMEM line / L2 cacheline.
//
//  NO-PIPELINE MODE (this file variant)
//  ------------------------------------
//  Each producer warp issues exactly ONE cp.async.bulk at a time and
//  WAITS for that request to drain (consumer signals empty) before
//  issuing the next.  In-flight request count per warp is fixed to 1.
//  Effective pipeline depth per warp = 1, so set K_NUM_STAGES = 1 (the
//  kernel ignores stage rotation regardless of kNumStages).  The 8
//  producer warps still run in parallel, but each warp on its own is
//  fully latency-bound rather than bandwidth-bound.
//
//  Architecture
//  ------------
//    * 1 CTA (single SM)
//    * 16 warps  (512 threads):
//        - warp  0..7  : TMA producers (elect-one lane issues cp.async.bulk 1D)
//        - warp  8..15 : matching consumers (warp i+8 consumes warp i's data)
//    * SMEM layout (flat, aligned to 1024B):
//          [ w0_stages ][ w1_stages ] ... [ w7_stages ]
//          [ full_bars (8 * stages) ][ empty_bars (8 * stages) ]
//      where each wX_stages is  kNumStages * (BLOCK_M * BLOCK_K) bytes.
//
//  Tunables (compile-time)
//  -----------------------
//    BLOCK_M, BLOCK_K          : tile shape, FP8 => BLOCK_M*BLOCK_K bytes
//    K_NUM_STAGES              : pipeline depth PER producer warp
//    NUM_PRODUCER_WARPS        : number of parallel producer warps (<=8)
//
//  SMEM budget (H20 cap = 228 KB, we use 224 KB envelope):
//    default BLOCK_M=64, BLOCK_K=128, STAGES=2, WARPS=8
//      tile = 8 KB
//      data SMEM = 8 warps * 2 stages * 8 KB = 128 KB
//      bars      = 8 warps * 2 stages * 2 * 8 B = 256 B
//      total     ~= 128.25 KB   <= 224 KB cap     OK
//
//  Build (Hopper H100 / H20):
//      nvcc -O3 -arch=sm_90a -std=c++17 TMA_load_hbm_1d_8warps.cu \
//           -o TMA_load_hbm_1d_8warps -lcuda
//
//  Run:
//      ./TMA_load_hbm_1d_8warps                    # default: SAME source
//      ./TMA_load_hbm_1d_8warps --mode diff        # DIFFERENT source (HBM)
//      ./TMA_load_hbm_1d_8warps --mode diff --tiles 10000
// =============================================================================

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>

// --------------------------------------------------------------------------
//  Error checking
// --------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n",                    \
                         __FILE__, __LINE__, cudaGetErrorString(_e));         \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

#define CU_CHECK(call)                                                        \
    do {                                                                      \
        CUresult _e = (call);                                                 \
        if (_e != CUDA_SUCCESS) {                                             \
            const char *err_str = nullptr;                                    \
            cuGetErrorString(_e, &err_str);                                   \
            std::fprintf(stderr, "CU error %s:%d: %s\n",                      \
                         __FILE__, __LINE__, err_str ? err_str : "unknown");  \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// --------------------------------------------------------------------------
//  Static config
// --------------------------------------------------------------------------
#ifndef BLOCK_M
#define BLOCK_M 64                // tile height (rows)
#endif
#ifndef BLOCK_K
#define BLOCK_K 128               // tile width (FP8 => 128B per row)
#endif
#ifndef K_NUM_STAGES
// NO-PIPELINE variant: per-warp in-flight = 1 always.  Keep stages=1 so
// SMEM budget is minimal.  Values >1 are tolerated but unused (the kernel
// always operates on stage 0).
#define K_NUM_STAGES 1            // pipeline depth PER producer warp
#endif
#ifndef NUM_PRODUCER_WARPS
#define NUM_PRODUCER_WARPS 8      // parallel producer warps (max 8 for this file)
#endif

static_assert(NUM_PRODUCER_WARPS >= 1 && NUM_PRODUCER_WARPS <= 8,
              "NUM_PRODUCER_WARPS must be in [1, 8]");

// Each producer is paired with a consumer warp => 2 * NUM_PRODUCER_WARPS warps total
#define TOTAL_WARPS    (2 * NUM_PRODUCER_WARPS)
#define TOTAL_THREADS  (32 * TOTAL_WARPS)

// Default number of distinct tiles PER PRODUCER WARP for DIFF_SOURCE mode.
// Total working set = NUM_PRODUCER_WARPS * DIFF_NUM_TILES_PER_WARP * tile_bytes
#ifndef DIFF_NUM_TILES_PER_WARP_DEFAULT
#define DIFF_NUM_TILES_PER_WARP_DEFAULT (2000u * K_NUM_STAGES)
#endif

// H20 per-block dynamic SMEM cap
#define SMEM_CAP_BYTES (224 * 1024)

// --------------------------------------------------------------------------
//  Device-side PTX helpers : mbarrier + cp.async.bulk (1D / non-tensor)
// --------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_ptr(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t arrive_count) {
    uint32_t ba = smem_ptr(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(ba), "r"(arrive_count));
}

__device__ __forceinline__ void fence_mbar_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__
void mbar_arrive_expect_tx(uint64_t *bar, uint32_t tx_bytes) {
    uint32_t ba = smem_ptr(bar);
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(ba), "r"(tx_bytes));
}

__device__ __forceinline__ void mbar_arrive(uint64_t *bar) {
    uint32_t ba = smem_ptr(bar);
    asm volatile(
        "{\n\t"
        ".reg .b64 state;\n\t"
        "mbarrier.arrive.shared::cta.b64 state, [%0];\n\t"
        "}\n\t"
        :: "r"(ba));
}

__device__ __forceinline__ void mbar_wait(uint64_t *bar, uint32_t phase) {
    uint32_t ba = smem_ptr(bar);
    asm volatile(
        "{\n\t"
        ".reg .pred P;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
        "@P bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n\t"
        :: "r"(ba), "r"(phase));
}

__device__ __forceinline__ bool elect_one_sync() {
    uint32_t pred = 0;
    uint32_t laneid = 0;
    asm volatile(
        "{\n\t"
        ".reg .b32 %%rx;\n\t"
        ".reg .pred %%px;\n\t"
        "     elect.sync %%rx|%%px, 0xFFFFFFFF;\n\t"
        "@%%px mov.s32 %1, 1;\n\t"
        "     mov.s32 %0, %%rx;\n\t"
        "}\n"
        : "+r"(laneid), "+r"(pred) ::);
    return pred != 0;
}

// -------------------------------------------------------------------------
//  1D TMA LOAD  (non-tensor, linear bulk copy)
// -------------------------------------------------------------------------
__device__ __forceinline__
void tma_load_1d(const void *gmem_src,
                 void       *smem_dst,
                 uint64_t   *bar,
                 uint32_t    size_bytes) {
    uint32_t smem_int = smem_ptr(smem_dst);
    uint32_t bar_int  = smem_ptr(bar);
    constexpr uint64_t kCacheHint = 0x1000000000000000ull; // EVICT_NORMAL
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1], %2, [%3], %4;"
        ::
        "r"(smem_int),
        "l"(gmem_src),
        "r"(size_bytes),
        "r"(bar_int),
        "l"(kCacheHint)
        : "memory");
}

// --------------------------------------------------------------------------
//  Kernel : SAME_SOURCE
//    Every producer warp i reloads tile i of a tiny set -> once warm the
//    NUM_PRODUCER_WARPS * tile_bytes set is fully L2-resident => upper bound
//    is the SM's L2 read bandwidth.
// --------------------------------------------------------------------------
template <int BLOCK_DIM0, int BLOCK_DIM1, int kNumStages,
          int kNumProducerWarps, uint32_t kNumIters>
__global__ __launch_bounds__(64 * kNumProducerWarps, 1)
void tma_load_same_kernel_8w(const uint8_t * __restrict__ gmem_src,
                             float *d_output)
{
    static constexpr int      kElemSize         = 1;   // FP8
    static constexpr uint32_t kTileBytes        = BLOCK_DIM0 * BLOCK_DIM1 * kElemSize;
    static_assert((kTileBytes % 16) == 0,
                  "1D TMA requires transfer size to be a multiple of 16 bytes");

    static constexpr uint32_t kDataBytesPerWarp = kNumStages * kTileBytes;
    static constexpr uint32_t kTotalDataBytes   = kNumProducerWarps * kDataBytesPerWarp;
    static constexpr uint32_t kBarsPerArray     = kNumProducerWarps * kNumStages;

    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    // SMEM layout:
    //   [ warp0 data ][ warp1 data ] ... [ warp(P-1) data ]
    //   [ full_bars (P*stages) ][ empty_bars (P*stages) ]
    auto smem_data = [&](uint32_t warp, uint32_t stage) -> uint8_t* {
        return smem_buffer + warp * kDataBytesPerWarp + stage * kTileBytes;
    };
    uint64_t *full_bars  = reinterpret_cast<uint64_t*>(
                              smem_buffer + kTotalDataBytes);
    uint64_t *empty_bars = full_bars + kBarsPerArray;

    auto bar_idx = [](uint32_t warp, uint32_t stage) -> uint32_t {
        return warp * kNumStages + stage;
    };

    const uint32_t warp_idx = threadIdx.x / 32;

    // Thread 0 initializes all barriers
    if (threadIdx.x == 0) {
        #pragma unroll
        for (uint32_t w = 0; w < kNumProducerWarps; ++w) {
            #pragma unroll
            for (uint32_t s = 0; s < kNumStages; ++s) {
                mbar_init(&full_bars[bar_idx(w, s)],  1);
                mbar_init(&empty_bars[bar_idx(w, s)], 1);
            }
        }
        fence_mbar_init();
    }
    __syncthreads();

    // -------- Producer warps (warp 0 .. P-1) --------
    // NO-PIPELINE: every iteration issues exactly one TMA load and waits
    // for the consumer to release the SINGLE buffer (stage 0) before
    // issuing the next.  In-flight TMA requests per warp = 1 at all times.
    if (warp_idx < kNumProducerWarps) {
        if (elect_one_sync()) {
            const uint32_t pw = warp_idx;
            // SAME source: each producer warp always reloads its own fixed tile.
            const uint8_t *src_tile = gmem_src + (size_t)pw * kTileBytes;

            // Single-buffer bookkeeping: stage is fixed at 0; phase toggles
            // every iteration (that is the mbarrier parity for a 1-slot ring).
            const uint32_t full_b  = bar_idx(pw, 0);
            const uint32_t empty_b = bar_idx(pw, 0);
            uint32_t phase = 0;

            #pragma unroll 1
            for (uint32_t iter = 0; iter < kNumIters; ++iter) {
                // Wait until consumer released the buffer.  Initial phase
                // of empty_bar is 0 (arrive_count=1, no arrive yet), so on
                // the VERY FIRST iter we must pass parity=1 to fall through
                // immediately (try_wait.parity returns true when the
                // barrier's current phase != queried phase).
                mbar_wait(&empty_bars[empty_b], phase ^ 1);
                tma_load_1d(src_tile, smem_data(pw, 0),
                            &full_bars[full_b], kTileBytes);
                mbar_arrive_expect_tx(&full_bars[full_b], kTileBytes);
                phase ^= 1u;   // toggle for next iteration
            }
        }
    }
    // -------- Consumer warps (warp P .. 2P-1) --------
    else if (warp_idx < 2 * kNumProducerWarps) {
        if (elect_one_sync()) {
            const uint32_t pw = warp_idx - kNumProducerWarps;   // paired producer
            const uint32_t full_b  = bar_idx(pw, 0);
            const uint32_t empty_b = bar_idx(pw, 0);
            uint32_t phase = 0;
            float    local_sum = 0.0f;

            #pragma unroll 1
            for (uint32_t iter = 0; iter < kNumIters; ++iter) {
                mbar_wait(&full_bars[full_b], phase);
                uint8_t *tile = smem_data(pw, 0);
                local_sum += static_cast<float>(tile[0]);
                mbar_arrive(&empty_bars[empty_b]);
                phase ^= 1u;
            }
            if (d_output != nullptr && pw == 0) {
                d_output[blockIdx.x] = local_sum;
            }
        }
    }
}

// --------------------------------------------------------------------------
//  Kernel : DIFFERENT_SOURCE
//    Each producer warp walks its OWN disjoint sub-stream of tiles.
//    warp i reads tiles [i*tiles_per_warp .. (i+1)*tiles_per_warp - 1].
//    If NUM_PRODUCER_WARPS * tiles_per_warp * tile_bytes >> L2, every
//    load goes to HBM => measures true single-SM HBM-read bandwidth.
// --------------------------------------------------------------------------
template <int BLOCK_DIM0, int BLOCK_DIM1, int kNumStages,
          int kNumProducerWarps, uint32_t kNumIters>
__global__ __launch_bounds__(64 * kNumProducerWarps, 1)
void tma_load_diff_kernel_8w(const uint8_t * __restrict__ gmem_src,
                             uint32_t tiles_per_warp,   // tiles per producer
                             uint32_t stride,           // tile stride (>=1)
                             float *d_output)
{
    static constexpr int      kElemSize         = 1;
    static constexpr uint32_t kTileBytes        = BLOCK_DIM0 * BLOCK_DIM1 * kElemSize;
    static_assert((kTileBytes % 16) == 0,
                  "1D TMA requires transfer size to be a multiple of 16 bytes");

    static constexpr uint32_t kDataBytesPerWarp = kNumStages * kTileBytes;
    static constexpr uint32_t kTotalDataBytes   = kNumProducerWarps * kDataBytesPerWarp;
    static constexpr uint32_t kBarsPerArray     = kNumProducerWarps * kNumStages;

    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    auto smem_data = [&](uint32_t warp, uint32_t stage) -> uint8_t* {
        return smem_buffer + warp * kDataBytesPerWarp + stage * kTileBytes;
    };
    uint64_t *full_bars  = reinterpret_cast<uint64_t*>(
                              smem_buffer + kTotalDataBytes);
    uint64_t *empty_bars = full_bars + kBarsPerArray;

    auto bar_idx = [](uint32_t warp, uint32_t stage) -> uint32_t {
        return warp * kNumStages + stage;
    };

    const uint32_t warp_idx = threadIdx.x / 32;

    if (threadIdx.x == 0) {
        #pragma unroll
        for (uint32_t w = 0; w < kNumProducerWarps; ++w) {
            #pragma unroll
            for (uint32_t s = 0; s < kNumStages; ++s) {
                mbar_init(&full_bars[bar_idx(w, s)],  1);
                mbar_init(&empty_bars[bar_idx(w, s)], 1);
            }
        }
        fence_mbar_init();
    }
    __syncthreads();

    // -------- Producer warps --------
    // NO-PIPELINE: issue one TMA load, wait for the single buffer to be
    // released by consumer, then issue the next.  Per-warp in-flight = 1.
    if (warp_idx < kNumProducerWarps) {
        if (elect_one_sync()) {
            const uint32_t pw            = warp_idx;
            const uint32_t warp_start    = pw * tiles_per_warp;
            const uint32_t warp_end      = warp_start + tiles_per_warp - 1;
            uint32_t       tile_idx      = warp_start;

            const uint32_t full_b  = bar_idx(pw, 0);
            const uint32_t empty_b = bar_idx(pw, 0);
            uint32_t phase = 0;

            #pragma unroll 1
            for (uint32_t iter = 0; iter < kNumIters; ++iter) {
                const size_t   byte_off  = (size_t)tile_idx * kTileBytes;
                const uint8_t *src_tile  = gmem_src + byte_off;

                mbar_wait(&empty_bars[empty_b], phase ^ 1);
                tma_load_1d(src_tile, smem_data(pw, 0),
                            &full_bars[full_b], kTileBytes);
                mbar_arrive_expect_tx(&full_bars[full_b], kTileBytes);
                phase ^= 1u;

                // Advance tile pointer within this warp's [warp_start, warp_end]
                uint32_t nxt = tile_idx + stride;
                if (nxt > warp_end) nxt = warp_start + (nxt - warp_end - 1) % tiles_per_warp;
                tile_idx = nxt;
            }
        }
    }
    // -------- Consumer warps --------
    // NO-PIPELINE counterpart: single buffer, phase toggles every iter.
    else if (warp_idx < 2 * kNumProducerWarps) {
        if (elect_one_sync()) {
            const uint32_t pw = warp_idx - kNumProducerWarps;
            const uint32_t full_b  = bar_idx(pw, 0);
            const uint32_t empty_b = bar_idx(pw, 0);
            uint32_t phase = 0;
            float    local_sum = 0.0f;

            #pragma unroll 1
            for (uint32_t iter = 0; iter < kNumIters; ++iter) {
                mbar_wait(&full_bars[full_b], phase);
                uint8_t *tile = smem_data(pw, 0);
                local_sum += static_cast<float>(tile[0]);
                mbar_arrive(&empty_bars[empty_b]);
                phase ^= 1u;
            }
            if (d_output != nullptr && pw == 0) {
                d_output[blockIdx.x] = local_sum;
            }
        }
    }
}

// --------------------------------------------------------------------------
//  Host driver
// --------------------------------------------------------------------------
enum class Mode { SAME, DIFF };

struct Args {
    uint32_t iters           = 100000;   // TMA iters PER PRODUCER WARP
    int      warmup          = 10;
    int      gpu             = 0;
    Mode     mode            = Mode::SAME;
    uint32_t tiles_per_warp  = DIFF_NUM_TILES_PER_WARP_DEFAULT;
    bool     hbm_bound       = false;
    uint32_t stride          = 0;        // 0 -> auto
};

static void parse(int argc, char **argv, Args &a) {
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto need = [&](const char *k) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", k);
                std::exit(1);
            }
            return std::string(argv[++i]);
        };
        if      (s == "--iters")  a.iters  = (uint32_t)std::stoul(need(s.c_str()));
        else if (s == "--warmup") a.warmup = std::stoi(need(s.c_str()));
        else if (s == "--gpu")    a.gpu    = std::stoi(need(s.c_str()));
        else if (s == "--tiles" || s == "--tiles-per-warp")
            a.tiles_per_warp = (uint32_t)std::stoul(need(s.c_str()));
        else if (s == "--stride") a.stride = (uint32_t)std::stoul(need(s.c_str()));
        else if (s == "--hbm-bound") a.hbm_bound = true;
        else if (s == "--mode") {
            std::string v = need(s.c_str());
            if      (v == "same" || v == "SAME") a.mode = Mode::SAME;
            else if (v == "diff" || v == "DIFF") a.mode = Mode::DIFF;
            else { std::fprintf(stderr, "Unknown mode: %s\n", v.c_str()); std::exit(1); }
        }
        else if (s == "-h" || s == "--help") {
            std::printf(
                "Usage: %s [options]\n"
                "  --mode same|diff       SAME (L2-hot) or DIFF (HBM-bound)\n"
                "  --tiles-per-warp N     distinct tiles PER producer warp in DIFF mode (default %u)\n"
                "  --iters N              TMA iters per producer warp (default 100000)\n"
                "  --stride N             per-warp tile stride in DIFF mode (0 = auto)\n"
                "  --hbm-bound            use large stride to defeat L2 prefetcher\n"
                "  --warmup N             warmup launches (default 10)\n"
                "  --gpu id               device id (default 0)\n"
                "\n"
                "  Compile-time tunables:\n"
                "    BLOCK_M=%d BLOCK_K=%d STAGES=%d PRODUCER_WARPS=%d\n",
                argv[0], DIFF_NUM_TILES_PER_WARP_DEFAULT,
                BLOCK_M, BLOCK_K, K_NUM_STAGES, NUM_PRODUCER_WARPS);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", s.c_str());
            std::exit(1);
        }
    }
}

int main(int argc, char **argv) {
    Args args; parse(argc, argv, args);

    CUDA_CHECK(cudaSetDevice(args.gpu));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, args.gpu));
    if (prop.major < 9) {
        std::fprintf(stderr,
            "This kernel requires compute capability 9.0+; got %d.%d\n",
            prop.major, prop.minor);
        return 1;
    }

    // ---- Sizing ----
    const size_t bytes_per_tile  = (size_t)BLOCK_M * BLOCK_K;   // FP8 = 1B/elem
    const uint32_t total_tiles   = (args.mode == Mode::DIFF)
                                     ? (args.tiles_per_warp * NUM_PRODUCER_WARPS)
                                     : (uint32_t)NUM_PRODUCER_WARPS;   // SAME: P tiles
    const size_t   gbytes        = bytes_per_tile * total_tiles;

    if (args.mode == Mode::DIFF) {
        const double work_set_MB = (double)gbytes / (1024.0 * 1024.0);
        if (work_set_MB < 64.0) {
            std::fprintf(stderr,
                "[warn] DIFF working set is only %.1f MB (L2 may still absorb it).\n"
                "       Consider --tiles-per-warp 10000 or larger.\n",
                work_set_MB);
        }
    }

    uint8_t *d_src = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, gbytes));
    CUDA_CHECK(cudaMemset(d_src, 0xA5, gbytes));

    float *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));

    // ---- SMEM sizing ----
    // data = P * stages * tile_bytes
    // bars = P * stages * 2 * 8B
    const int smem_size = NUM_PRODUCER_WARPS * K_NUM_STAGES * (int)bytes_per_tile
                        + (int)(sizeof(uint64_t) * 2 * NUM_PRODUCER_WARPS * K_NUM_STAGES);
    if (smem_size > SMEM_CAP_BYTES) {
        std::fprintf(stderr,
            "SMEM %d B exceeds cap %d B  "
            "(BLOCK_M=%d BLOCK_K=%d STAGES=%d PRODUCER_WARPS=%d)\n",
            smem_size, SMEM_CAP_BYTES,
            BLOCK_M, BLOCK_K, K_NUM_STAGES, NUM_PRODUCER_WARPS);
        return 1;
    }

    // ---- Kernel selection ----
    constexpr uint32_t ITERS_PER_LAUNCH = 100000u;
    auto same_kernel = &tma_load_same_kernel_8w<BLOCK_M, BLOCK_K, K_NUM_STAGES,
                                                NUM_PRODUCER_WARPS, ITERS_PER_LAUNCH>;
    auto diff_kernel = &tma_load_diff_kernel_8w<BLOCK_M, BLOCK_K, K_NUM_STAGES,
                                                NUM_PRODUCER_WARPS, ITERS_PER_LAUNCH>;

    CUDA_CHECK(cudaFuncSetAttribute(
        (const void*)same_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_CAP_BYTES));
    CUDA_CHECK(cudaFuncSetAttribute(
        (const void*)diff_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_CAP_BYTES));

    // ---- Stream & events ----
    cudaStream_t stm{};
    CUDA_CHECK(cudaStreamCreate(&stm));
    cudaEvent_t ev_beg{}, ev_end{};
    CUDA_CHECK(cudaEventCreate(&ev_beg));
    CUDA_CHECK(cudaEventCreate(&ev_end));

    uint32_t tiles_per_warp = args.tiles_per_warp;
    uint32_t stride         = args.stride;
    if (stride == 0) {
        if (args.hbm_bound) {
            stride = 64u;  // ~1 MB jump (if tile=16KB), defeats L2 prefetcher
            auto gcd = [](uint32_t a, uint32_t b) {
                while (b) { uint32_t t = a % b; a = b; b = t; }
                return a;
            };
            while (tiles_per_warp > 0 && gcd(stride, tiles_per_warp) != 1) ++stride;
        } else {
            stride = 1u;
        }
    }
    std::printf("[info] DIFF walk stride = %u  (%s)\n", stride,
                args.hbm_bound ? "HBM-bound mode" : "sequential / L2-prefetcher-friendly");

    const dim3 grid(1);
    const dim3 block(TOTAL_THREADS);

    // ---- Warmup ----
    for (int w = 0; w < args.warmup; ++w) {
        if (args.mode == Mode::SAME) {
            void *kargs[] = { (void*)&d_src, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)same_kernel,
                                        grid, block, kargs, smem_size, stm));
        } else {
            void *kargs[] = { (void*)&d_src, (void*)&tiles_per_warp,
                              (void*)&stride, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)diff_kernel,
                                        grid, block, kargs, smem_size, stm));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stm));

    // ---- Timed run ----
    const uint32_t total_iters = args.iters;
    const uint32_t launches    = (total_iters + ITERS_PER_LAUNCH - 1)
                                 / ITERS_PER_LAUNCH;

    CUDA_CHECK(cudaEventRecord(ev_beg, stm));
    for (uint32_t l = 0; l < launches; ++l) {
        if (args.mode == Mode::SAME) {
            void *kargs[] = { (void*)&d_src, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)same_kernel,
                                        grid, block, kargs, smem_size, stm));
        } else {
            void *kargs[] = { (void*)&d_src, (void*)&tiles_per_warp,
                              (void*)&stride, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)diff_kernel,
                                        grid, block, kargs, smem_size, stm));
        }
    }
    CUDA_CHECK(cudaEventRecord(ev_end, stm));
    CUDA_CHECK(cudaStreamSynchronize(stm));

    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_beg, ev_end));

    // ---- Bandwidth math ----
    // Every producer warp issues `iters_actual` TMA loads of `tile_bytes`.
    // Aggregate bytes = NUM_PRODUCER_WARPS * iters_actual * tile_bytes.
    const uint32_t iters_actual    = launches * ITERS_PER_LAUNCH;
    const size_t   bytes_per_iter  = (size_t)BLOCK_M * BLOCK_K;   // per producer, per iter
    const double   total_GB        = (double)bytes_per_iter * iters_actual
                                   * (double)NUM_PRODUCER_WARPS / 1e9;
    const double   gbps            = total_GB / (ms / 1000.0);
    const double   ns_per_copy     = (double)ms * 1e6 / iters_actual; // per-warp iter
    const double   work_set_MB     = (double)gbytes / (1024.0 * 1024.0);

    const char *mode_str = (args.mode == Mode::SAME) ? "SAME_SOURCE  (L2-hot)"
                         : (args.hbm_bound)          ? "DIFFERENT_SOURCE (HBM-bound, large stride)"
                                                     : "DIFFERENT_SOURCE (sequential, L2-prefetcher-friendly)";

    std::printf("================================================================\n");
    std::printf("  TMA-LOAD benchmark  (single SM, %d parallel producer warps)\n",
                NUM_PRODUCER_WARPS);
    std::printf("----------------------------------------------------------------\n");
    std::printf("  GPU              : %s  (SM %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("  Mode             : %s\n", mode_str);
    std::printf("  Producer warps   : %d\n", NUM_PRODUCER_WARPS);
    std::printf("  Consumer warps   : %d  (1:1 paired)\n", NUM_PRODUCER_WARPS);
    std::printf("  Total warps/CTA  : %d  (%d threads)\n", TOTAL_WARPS, TOTAL_THREADS);
    std::printf("  Block tile       : %d x %d  FP8  (%zu B / TMA)\n",
                BLOCK_M, BLOCK_K, bytes_per_iter);
    std::printf("  Stages / warp    : %d\n", K_NUM_STAGES);
    std::printf("  SMEM used        : %d B  (%.2f KB)\n",
                smem_size, smem_size / 1024.0);
    if (args.mode == Mode::DIFF) {
        std::printf("  Tiles / warp     : %u\n", tiles_per_warp);
        std::printf("  Total tiles      : %u   (working set = %.1f MB)\n",
                    total_tiles, work_set_MB);
    } else {
        std::printf("  Tiles (SAME)     : %u   (working set = %.1f KB)\n",
                    total_tiles, (double)gbytes / 1024.0);
    }
    std::printf("  Iterations/warp  : %u  (over %u kernel launches)\n",
                iters_actual, launches);
    std::printf("  Aggregate bytes  : %.2f GB\n", total_GB);
    std::printf("  Total time       : %.3f ms\n", ms);
    std::printf("  Time / TMA copy  : %.3f ns  (per-warp iter)\n", ns_per_copy);
    std::printf("  Bandwidth        : %.3f GB/s  (aggregated over %d producers)\n",
                gbps, NUM_PRODUCER_WARPS);
    std::printf("================================================================\n");

    // ---- Cleanup ----
    CUDA_CHECK(cudaEventDestroy(ev_beg));
    CUDA_CHECK(cudaEventDestroy(ev_end));
    CUDA_CHECK(cudaStreamDestroy(stm));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
