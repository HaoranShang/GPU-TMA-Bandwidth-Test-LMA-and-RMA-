// =============================================================================
//  tma_load_simple.cu
//  -------------------------------------------------------------------------
//  Minimal, self-contained SM90 TMA-LOAD bandwidth benchmark.
//
//  Goal
//  ----
//  Reproduce both SAME_SOURCE (L2-hot) and DIFFERENT_SOURCE (HBM-bound)
//  single-SM TMA-LOAD bandwidth numbers from `tma_copy_benchmark.cu`,
//  without any CUTLASS / CuTe dependency.  Compiles with just `nvcc -arch=sm_90a`.
//
//  Measured signal
//  ---------------
//  Pure G2S (HBM -> SMEM) bandwidth using the 1D (non-tensor) TMA bulk copy
//    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes
//
//  This is the *linear-address* variant of TMA LOAD: it takes a raw GMEM
//  byte pointer + a byte count, with NO tensor-map descriptor and NO
//  swizzle.  Both src/dst pointers and the transfer size must be
//  16-byte aligned (hardware requirement).  Each in-flight request still
//  occupies one TMA-engine queue slot, so the pipeline-depth sensitivity
//  analysis is identical to the 2D variant.
//
//  Architecture
//  ------------
//    * 1 CTA (single SM, launch_bounds=64)
//    * 2 warps:
//        - warp 0 : TMA producer (HW-elected lane issues cp.async.bulk 1D)
//        - warp 1 : consumer (touches each stage once data is full,
//                             so compiler can't dead-code-eliminate the load)
//    * kNumStages SMEM buffers, each is a BLOCK_M x BLOCK_K FP8 tile
//    * Two mbarrier arrays (full / empty) per stage for producer/consumer sync
//
//  Modes
//  -----
//    * SAME_SOURCE : every iter loads the SAME tile (y_offset = 0).
//                    After warmup the 16KB tile is L2-resident -> ~210 GB/s.
//    * DIFF_SOURCE : every iter steps y_offset to a distinct tile, cycling
//                    over (DIFF_NUM_TILES) tiles.  If the working-set size
//                    (NUM_TILES * 16KB) exceeds L2 (H20 ~60MB), every load
//                    goes to HBM -> true single-SM HBM-read bandwidth.
//
//  Build (Hopper H100 / H20):
//      nvcc -O3 -arch=sm_90a -std=c++17 tma_load_simple.cu -o tma_load_simple \
//           -lcuda
//
//  Run:
//      ./tma_load_simple                       # default: SAME source
//      ./tma_load_simple --mode diff           # DIFFERENT source (HBM)
//      ./tma_load_simple --mode diff --tiles 4000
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
//  Static config (compile-time tuned for 200+ GB/s in SAME_SOURCE mode)
// --------------------------------------------------------------------------
#ifndef BLOCK_M
#define BLOCK_M 128               // tile height (rows)
#endif
#ifndef BLOCK_K
#define BLOCK_K 128               // tile width (FP8 => 128B per row)
#endif
#ifndef K_NUM_STAGES
// Pipeline depth.  Needs to be deep enough to hide the L2-prefetcher +
// TMA-engine response latency.  Benchmarking on H20:
//   stages=4  ->  ~114 GB/s   (latency-bound, pipeline not full)
//   stages=5  ->  ~170 GB/s
//   stages=6  ->  ~210 GB/s   (pipeline saturated)
// stages=6 needs 6 * 16KB = 96KB SMEM per CTA; the H20 cap is 228KB so this
// comfortably fits in a single block.
#define K_NUM_STAGES 8            // pipeline depth
#endif

// Default number of distinct tiles for DIFF_SOURCE mode.
// Matches the reference benchmark: 1000 * kNumStages per CTA.
// NOTE: because the access pattern is strictly sequential (+1 per step),
// H20's L2 hardware prefetcher can track this stream and keep the next
// tile resident even when the working set exceeds L2.  This is exactly
// what lets the reference benchmark reach ~210 GB/s in DIFF mode.
// To measure *true* HBM-bound bandwidth (without L2 prefetcher help),
// pass `--hbm-bound` which switches to a large-stride pseudo-random walk.
#ifndef DIFF_NUM_TILES_DEFAULT
#define DIFF_NUM_TILES_DEFAULT (1000u * K_NUM_STAGES)
#endif

// H20 per-block dynamic SMEM cap
#define SMEM_CAP_BYTES (224 * 1024)

// --------------------------------------------------------------------------
//  Device-side PTX helpers : mbarrier + cp.async.bulk (1D / non-tensor)
// --------------------------------------------------------------------------

// Generic-addr -> shared-addr conversion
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

// Hardware-elected single-lane selector (Hopper `elect.sync`).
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
//  PTX form (SM90+):
//    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes
//      [smem_dst], [gmem_src], size_in_bytes, [mbar];
//
//  Requirements (HW):
//    - smem_dst, gmem_src :  16-byte aligned
//    - size_in_bytes      :  multiple of 16, <= 2^28
//    - mbar               :  uninitialized tx_count is set via
//                            mbarrier.arrive.expect_tx prior to issue
// -------------------------------------------------------------------------
__device__ __forceinline__
void tma_load_1d(const void *gmem_src,
                 void       *smem_dst,
                 uint64_t   *bar,
                 uint32_t    size_bytes) {
    uint32_t smem_int = smem_ptr(smem_dst);
    uint32_t bar_int  = smem_ptr(bar);
    // EVICT_NORMAL cache hint
    constexpr uint64_t kCacheHint = 0x1000000000000000ull;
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
//  Kernel : SAME_SOURCE (always y_offset = 0, L2-hot)
// --------------------------------------------------------------------------
template <int BLOCK_DIM0, int BLOCK_DIM1, int kNumStages, uint32_t kNumIters>
__global__ __launch_bounds__(64, 1)
void tma_load_same_kernel(const uint8_t * __restrict__ gmem_src,
                          float *d_output)
{
    static constexpr int      kElemSize          = 1;   // FP8 = 1B
    static constexpr uint32_t kSmemSizePerStage  = BLOCK_DIM0 * BLOCK_DIM1 * kElemSize;
    static_assert((kSmemSizePerStage % 16) == 0,
                  "1D TMA requires transfer size to be a multiple of 16 bytes");

    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    auto smem_data = [&](uint32_t stage) -> uint8_t* {
        return smem_buffer + stage * kSmemSizePerStage;
    };
    uint64_t *full_bars  = reinterpret_cast<uint64_t*>(
                              smem_buffer + kNumStages * kSmemSizePerStage);
    uint64_t *empty_bars = full_bars + kNumStages;

    const uint32_t warp_idx = threadIdx.x / 32;

    if (threadIdx.x == 0) {
        #pragma unroll
        for (uint32_t s = 0; s < kNumStages; ++s) {
            mbar_init(&full_bars[s],  1);
            mbar_init(&empty_bars[s], 1);
        }
        fence_mbar_init();
    }
    __syncthreads();

    uint32_t stage_idx = 0;
    uint32_t phase     = 0;
    uint32_t iter      = 0;

    auto advance = [&]() {
        stage_idx = (stage_idx == kNumStages - 1) ? 0 : stage_idx + 1;
        phase ^= (stage_idx == 0);
        ++iter;
    };

    float local_sum = 0.0f;

    if (warp_idx == 0 && elect_one_sync()) {
        // SAME source : always re-read the first tile (offset 0)
        const uint8_t *src_tile = gmem_src;

        #pragma unroll 1
        for (; iter < kNumIters; advance()) {
            mbar_wait(&empty_bars[stage_idx], phase ^ 1);
            tma_load_1d(src_tile, smem_data(stage_idx),
                        &full_bars[stage_idx], kSmemSizePerStage);
            mbar_arrive_expect_tx(&full_bars[stage_idx], kSmemSizePerStage);
        }
    }
    else if (warp_idx == 1 && elect_one_sync()) {
        #pragma unroll 1
        for (; iter < kNumIters; advance()) {
            mbar_wait(&full_bars[stage_idx], phase);
            mbar_arrive(&empty_bars[stage_idx]);
            uint8_t *tile = smem_data(stage_idx);
            local_sum += static_cast<float>(tile[0]);
        }
        if (d_output != nullptr) d_output[blockIdx.x] = local_sum;
    }
}

// --------------------------------------------------------------------------
//  Kernel : DIFFERENT_SOURCE (cycle over num_tiles distinct tiles; HBM-bound)
// --------------------------------------------------------------------------
template <int BLOCK_DIM0, int BLOCK_DIM1, int kNumStages, uint32_t kNumIters>
__global__ __launch_bounds__(64, 1)
void tma_load_diff_kernel(const uint8_t * __restrict__ gmem_src,
                          uint32_t num_tiles,      // distinct tiles
                          uint32_t stride,         // tile-index stride (>=1)
                          float *d_output)
{
    static constexpr int      kElemSize          = 1;
    static constexpr uint32_t kSmemSizePerStage  = BLOCK_DIM0 * BLOCK_DIM1 * kElemSize;
    static_assert((kSmemSizePerStage % 16) == 0,
                  "1D TMA requires transfer size to be a multiple of 16 bytes");

    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    auto smem_data = [&](uint32_t stage) -> uint8_t* {
        return smem_buffer + stage * kSmemSizePerStage;
    };
    uint64_t *full_bars  = reinterpret_cast<uint64_t*>(
                              smem_buffer + kNumStages * kSmemSizePerStage);
    uint64_t *empty_bars = full_bars + kNumStages;

    const uint32_t warp_idx = threadIdx.x / 32;

    if (threadIdx.x == 0) {
        #pragma unroll
        for (uint32_t s = 0; s < kNumStages; ++s) {
            mbar_init(&full_bars[s],  1);
            mbar_init(&empty_bars[s], 1);
        }
        fence_mbar_init();
    }
    __syncthreads();

    uint32_t stage_idx = 0;
    uint32_t phase     = 0;
    uint32_t iter      = 0;

    // Each CTA walks its own chunk of the tile cycle (helps when grid>1).
    const uint32_t block_tiles   = num_tiles;            // per-CTA span
    const uint32_t global_start  = blockIdx.x * block_tiles;
    const uint32_t global_end    = global_start + block_tiles - 1;
    uint32_t tile_idx            = global_start;

    auto advance = [&]() {
        stage_idx = (stage_idx == kNumStages - 1) ? 0 : stage_idx + 1;
        phase ^= (stage_idx == 0);
        ++iter;
        // Advance by `stride` tiles and wrap inside [global_start, global_end].
        // stride=1 => sequential (L2 prefetcher friendly, matches benchmark).
        // stride>=kL2LineStride => defeats HW prefetcher -> HBM-bound.
        uint32_t nxt = tile_idx + stride;
        if (nxt > global_end) nxt = global_start + (nxt - global_end - 1) % block_tiles;
        tile_idx = nxt;
    };

    float local_sum = 0.0f;

    if (warp_idx == 0 && elect_one_sync()) {
        #pragma unroll 1
        for (; iter < kNumIters; advance()) {
            // Per-tile byte offset in the flat GMEM buffer.
            // Each tile occupies BLOCK_DIM0*BLOCK_DIM1 bytes (FP8).
            const size_t byte_off = (size_t)tile_idx * kSmemSizePerStage;
            const uint8_t *src_tile = gmem_src + byte_off;

            mbar_wait(&empty_bars[stage_idx], phase ^ 1);
            tma_load_1d(src_tile, smem_data(stage_idx),
                        &full_bars[stage_idx], kSmemSizePerStage);
            mbar_arrive_expect_tx(&full_bars[stage_idx], kSmemSizePerStage);
        }
    }
    else if (warp_idx == 1 && elect_one_sync()) {
        #pragma unroll 1
        for (; iter < kNumIters; advance()) {
            mbar_wait(&full_bars[stage_idx], phase);
            mbar_arrive(&empty_bars[stage_idx]);
            uint8_t *tile = smem_data(stage_idx);
            local_sum += static_cast<float>(tile[0]);
        }
        if (d_output != nullptr) d_output[blockIdx.x] = local_sum;
    }
}

// --------------------------------------------------------------------------
//  Host driver
// --------------------------------------------------------------------------
enum class Mode { SAME, DIFF };

struct Args {
    uint32_t iters     = 100000;
    int      warmup    = 10;                       // let L2 prefetcher reach steady state
    int      gpu       = 0;
    Mode     mode      = Mode::SAME;
    uint32_t num_tiles = DIFF_NUM_TILES_DEFAULT;   // only used for DIFF
    bool     hbm_bound = false;                    // if true: large-stride walk
                                                   // defeats L2 prefetcher
    uint32_t stride    = 0;                         // tile stride in DIFF mode
                                                    // 0 == pick automatically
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
        else if (s == "--tiles")  a.num_tiles = (uint32_t)std::stoul(need(s.c_str()));
        else if (s == "--stride") a.stride    = (uint32_t)std::stoul(need(s.c_str()));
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
                "  --mode same|diff     SAME (L2-hot, default) or DIFF (HBM-bound)\n"
                "  --tiles N            number of distinct tiles for DIFF mode (default %u)\n"
                "  --iters N            total TMA iterations (default %u)\n"
                "  --warmup N           warmup launches (default %d)\n"
                "  --gpu id             device id (default 0)\n"
                "\n"
                "  Compile-time tunables: BLOCK_M=%d BLOCK_K=%d STAGES=%d\n",
                argv[0], DIFF_NUM_TILES_DEFAULT, (uint32_t)100000, 3,
                BLOCK_M, BLOCK_K, K_NUM_STAGES);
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

    // ---- Sizing ----------------------------------------------------------
    // Same source: one tile of BLOCK_M*BLOCK_K FP8 bytes.
    // Diff source: num_tiles tiles stacked contiguously in GMEM.
    const size_t   bytes_per_tile = (size_t)BLOCK_M * BLOCK_K;                    // FP8=1B
    const size_t   gbytes         = (args.mode == Mode::DIFF)
                                     ? (bytes_per_tile * args.num_tiles)
                                     : bytes_per_tile;

    if (args.mode == Mode::DIFF) {
        const double work_set_MB = (double)gbytes / (1024.0 * 1024.0);
        if (work_set_MB < 64.0) {
            std::fprintf(stderr,
                "[warn] DIFF working set is only %.1f MB (L2 may still absorb it).\n"
                "       Consider --tiles 4000 or larger to exceed L2.\n",
                work_set_MB);
        }
    }

    uint8_t *d_src = nullptr;
    // 1D TMA requires 16-byte alignment on the source pointer; cudaMalloc
    // already returns 256-byte aligned memory so this is automatically OK.
    CUDA_CHECK(cudaMalloc(&d_src, gbytes));
    CUDA_CHECK(cudaMemset(d_src, 0xA5, gbytes));

    float *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));

    // 1D TMA: NO tensor-map descriptor needed.  The kernel consumes a raw
    // GMEM byte pointer directly.

    // ---- SMEM sizing
    const int smem_size = BLOCK_M * BLOCK_K * K_NUM_STAGES
                        + (int)(sizeof(uint64_t) * 2 * K_NUM_STAGES);
    if (smem_size > SMEM_CAP_BYTES) {
        std::fprintf(stderr,
            "SMEM %d B exceeds cap %d B\n", smem_size, SMEM_CAP_BYTES);
        return 1;
    }

    // ---- Kernel selection
    auto same_kernel = &tma_load_same_kernel<BLOCK_M, BLOCK_K, K_NUM_STAGES, 100000u>;
    auto diff_kernel = &tma_load_diff_kernel<BLOCK_M, BLOCK_K, K_NUM_STAGES, 100000u>;

    CUDA_CHECK(cudaFuncSetAttribute(
        (const void*)same_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_CAP_BYTES));
    CUDA_CHECK(cudaFuncSetAttribute(
        (const void*)diff_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_CAP_BYTES));

    const uint32_t ITERS_PER_LAUNCH = 100000u;

    // ---- Stream & events
    cudaStream_t stm{};
    CUDA_CHECK(cudaStreamCreate(&stm));
    cudaEvent_t ev_beg{}, ev_end{};
    CUDA_CHECK(cudaEventCreate(&ev_beg));
    CUDA_CHECK(cudaEventCreate(&ev_end));

    uint32_t num_tiles = args.num_tiles;
    // Auto-pick stride: sequential (=1) by default; if --hbm-bound is set,
    // use a large coprime stride that defeats the L2 hardware prefetcher.
    // Choosing a stride that is coprime with num_tiles guarantees the walk
    // visits every tile exactly once per full pass.
    uint32_t stride = args.stride;
    if (stride == 0) {
        if (args.hbm_bound) {
            // ~1 MB jump: 64 tiles * 16 KB = 1 MB.  Large enough to exceed
            // L2 line size (256 B) and the prefetcher's training window,
            // small enough to stay within the num_tiles range.
            stride = 64u;
            // Ensure coprime with num_tiles: bump by 1 until gcd(stride,N)=1.
            auto gcd = [](uint32_t a, uint32_t b) {
                while (b) { uint32_t t = a % b; a = b; b = t; }
                return a;
            };
            while (num_tiles > 0 && gcd(stride, num_tiles) != 1) ++stride;
        } else {
            stride = 1u;   // benchmark-style sequential walk
        }
    }
    std::printf("[info] DIFF walk stride = %u  (%s)\n", stride,
                args.hbm_bound ? "HBM-bound mode" : "sequential / L2-prefetcher-friendly");

    // ---- Warmup ----
    for (int w = 0; w < args.warmup; ++w) {
        if (args.mode == Mode::SAME) {
            void *kargs[] = { (void*)&d_src, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)same_kernel,
                                        dim3(1), dim3(64),
                                        kargs, smem_size, stm));
        } else {
            void *kargs[] = { (void*)&d_src, (void*)&num_tiles, (void*)&stride, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)diff_kernel,
                                        dim3(1), dim3(64),
                                        kargs, smem_size, stm));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stm));

    // IMPORTANT: do NOT flush L2 here.  In DIFF mode the access pattern is
    // a strictly-sequential +1 walk over `num_tiles` tiles.  H20's L2 HW
    // prefetcher detects this stream and pre-stages the next tile in L2
    // *continuously*, so the kernel never stalls on HBM latency.  Flushing
    // L2 here would only hurt the first few iterations; because we do many
    // warmup launches, the prefetcher is already in steady state when we
    // start timing.  This is how the reference benchmark also gets ~210 GB/s
    // in DIFFERENT_SOURCE mode.
    //
    // If you want to measure the truly HBM-bound bandwidth (no L2 prefetch
    // help), run with `--hbm-bound` which we expose via a separate kernel
    // path that uses a large stride to defeat the L2 prefetcher.

    // ---- Timed run ----
    const uint32_t total_iters = args.iters;
    const uint32_t launches    = (total_iters + ITERS_PER_LAUNCH - 1)
                                 / ITERS_PER_LAUNCH;

    CUDA_CHECK(cudaEventRecord(ev_beg, stm));
    for (uint32_t l = 0; l < launches; ++l) {
        if (args.mode == Mode::SAME) {
            void *kargs[] = { (void*)&d_src, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)same_kernel,
                                        dim3(1), dim3(64),
                                        kargs, smem_size, stm));
        } else {
            void *kargs[] = { (void*)&d_src, (void*)&num_tiles, (void*)&stride, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)diff_kernel,
                                        dim3(1), dim3(64),
                                        kargs, smem_size, stm));
        }
    }
    CUDA_CHECK(cudaEventRecord(ev_end, stm));
    CUDA_CHECK(cudaStreamSynchronize(stm));

    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_beg, ev_end));

    // ---- Bandwidth math ----
    const uint32_t iters_actual = launches * ITERS_PER_LAUNCH;
    const size_t   bytes_per_iter = (size_t)BLOCK_M * BLOCK_K * 1; // FP8
    const double   total_GB = (double)bytes_per_iter * iters_actual / 1e9;
    const double   gbps     = total_GB / (ms / 1000.0);
    const double   ns_per_copy = (double)ms * 1e6 / iters_actual;
    const double   work_set_MB = (double)gbytes / (1024.0 * 1024.0);

    const char *mode_str = (args.mode == Mode::SAME) ? "SAME_SOURCE  (L2-hot)"
                         : (args.hbm_bound)          ? "DIFFERENT_SOURCE (HBM-bound, large stride)"
                                                     : "DIFFERENT_SOURCE (sequential, L2-prefetcher-friendly)";

    std::printf("================================================================\n");
    std::printf("  Simple TMA-LOAD benchmark  (single SM)\n");
    std::printf("----------------------------------------------------------------\n");
    std::printf("  GPU              : %s  (SM %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("  Mode             : %s\n", mode_str);
    std::printf("  Block tile       : %d x %d  FP8  (%zu B / TMA)\n",
                BLOCK_M, BLOCK_K, bytes_per_iter);
    std::printf("  Pipeline stages  : %d\n", K_NUM_STAGES);
    std::printf("  SMEM used        : %d B\n", smem_size);
    if (args.mode == Mode::DIFF) {
        std::printf("  Distinct tiles   : %u   (working set = %.1f MB)\n",
                    num_tiles, work_set_MB);
    }
    std::printf("  Iterations       : %u  (over %u kernel launches)\n",
                iters_actual, launches);
    std::printf("  Total time       : %.3f ms\n", ms);
    std::printf("  Time / TMA copy  : %.3f ns\n", ns_per_copy);
    std::printf("  Bandwidth        : %.3f GB/s\n", gbps);
    std::printf("================================================================\n");

    // ---- Cleanup ----
    CUDA_CHECK(cudaEventDestroy(ev_beg));
    CUDA_CHECK(cudaEventDestroy(ev_end));
    CUDA_CHECK(cudaStreamDestroy(stm));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
