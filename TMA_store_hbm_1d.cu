// =============================================================================
//  TMA_store_hbm_1d.cu
//  -------------------------------------------------------------------------
//  Minimal, self-contained SM90 TMA-STORE (S2G) bandwidth benchmark.
//
//  Goal
//  ----
//  Measure the single-SM peak bandwidth achievable for TMA STORE
//  (SMEM -> local HBM) using the 1D bulk store:
//      cp.async.bulk.global.shared::cta.bulk_group [gmem], [smem], bytes;
//
//  This is the true dual of `TMA_load_hbm_1d.cu` (which already shows
//  ~200 GB/s one-way G2S on H20).  The goal here is to establish the
//  single-SM S2G ceiling as a clean, standalone baseline BEFORE
//  attempting joint load+store experiments.
//
//  Design (mirrors CUTLASS `PipelineTmaStore` verbatim)
//  ----------------------------------------------------
//  PipelineTmaStore in CUTLASS is *producer-only*: there is NO mbarrier
//  between threads because the consumer is the TMA engine itself.
//  The entire pipeline is controlled by two PTX ops:
//
//      cp.async.bulk.commit_group           (= tma_store_arrive)
//      cp.async.bulk.wait_group.read  <N>   (= tma_store_wait<N>)
//
//  CUTLASS's acquire logic is literally:
//
//      if (count > Stages-1) tma_store_wait<Stages-1>();
//
//  i.e. the first `Stages-1` iterations do NOT wait at all, letting the
//  pipeline naturally fill to `Stages` in-flight store groups.  In steady
//  state, `wait_group.read<Stages-1>` retires exactly one group per
//  iter, matching the rate at which new stores are committed.
//
//  Important: before each TMA store we must publish normal SMEM writes
//  to the async proxy with `fence.proxy.async.shared::cta;`.
//  (We only need to do this ONCE at kernel start if we never mutate
//  SMEM again after init, because 1D bulk store takes a raw SMEM ptr
//  and does not require per-iter fence unless SMEM has been freshly
//  written.)  We keep the fence per-iter to match real pipeline usage;
//  the cost is trivial compared to a round-trip TMA store.
//
//  Architecture
//  ------------
//    * 1 CTA (single SM, launch_bounds=32)
//    * 1 warp; HW-elected lane issues cp.async.bulk for store
//    * kNumStages SMEM buffers, each is a BLOCK_M x BLOCK_K FP8 tile
//    * No mbarriers needed (CUTLASS PipelineTmaStore pattern)
//
//  Modes
//  -----
//    * SAME_DEST : every iter stores to the SAME GMEM tile (offset 0).
//                  HBM-write is true HBM traffic (L2 cannot absorb writes
//                  once they go to HBM).  Useful as a baseline.
//    * DIFF_DEST : every iter steps the tile index, cycling over
//                  `num_tiles` distinct tiles.  Writes go to distinct
//                  HBM addresses.  Closer to real epilogue traffic.
//
//  Build (Hopper H100 / H20):
//      nvcc -O3 -arch=sm_90a -std=c++17 TMA_store_hbm_1d.cu -o tma_store_hbm_1d \
//           -lcuda
//
//  Run:
//      ./tma_store_hbm_1d                       # default: SAME dest
//      ./tma_store_hbm_1d --mode diff           # DIFF dest
//      ./tma_store_hbm_1d --mode diff --tiles 8000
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

// --------------------------------------------------------------------------
//  Static config (matches TMA_load_hbm_1d.cu for direct comparability)
// --------------------------------------------------------------------------
#ifndef BLOCK_M
#define BLOCK_M 128               // tile height (rows)
#endif
#ifndef BLOCK_K
#define BLOCK_K 128               // tile width (FP8 => 128B per row)
#endif
#ifndef K_NUM_STAGES
// Pipeline depth: how many TMA store groups can be in flight at once.
// Store latency to HBM is ~600-800 ns end-to-end; at 16 KB/store and
// 200 GB/s target, one store completes every ~80 ns -> we need
// >=8 in-flight to hide latency.  CUTLASS default uses Stages-1 = 7
// when Stages=8.  We match that.
#define K_NUM_STAGES 8
#endif

// Default number of distinct dest tiles for DIFF mode.
#ifndef DIFF_NUM_TILES_DEFAULT
#define DIFF_NUM_TILES_DEFAULT (1000u * K_NUM_STAGES)
#endif

// H20 per-block dynamic SMEM cap
#define SMEM_CAP_BYTES (224 * 1024)

// --------------------------------------------------------------------------
//  Device-side PTX helpers
// --------------------------------------------------------------------------

// Generic-addr -> shared-addr conversion
__device__ __forceinline__ uint32_t smem_ptr(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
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

// Publish prior SMEM writes so that subsequent TMA stores see them.
__device__ __forceinline__ void fence_proxy_async_shared_cta() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// -------------------------------------------------------------------------
//  1D TMA STORE  (non-tensor, linear bulk copy, SMEM -> GMEM)
// -------------------------------------------------------------------------
//  PTX form (SM90+), copied verbatim from CUTLASS SM90_BULK_COPY_S2G:
//    cp.async.bulk.global.shared::cta.bulk_group [gmem], [smem], size;
//
//  Requirements (HW):
//    - gmem_dst, smem_src :  16-byte aligned
//    - size_in_bytes      :  multiple of 16, <= 2^28
//    - must be preceded by `fence.proxy.async.shared::cta` if SMEM was
//      written by normal (non-TMA) stores before this point.
// -------------------------------------------------------------------------
__device__ __forceinline__
void tma_store_1d(void           *gmem_dst,
                  const void     *smem_src,
                  uint32_t        size_bytes) {
    uint32_t smem_int = smem_ptr(smem_src);
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
        ::
        "l"(gmem_dst),
        "r"(smem_int),
        "r"(size_bytes)
        : "memory");
}

// Seal all TMA stores issued by this thread since the last commit into
// their own "bulk_group".  This is a *per-thread* op: the group boundary
// only captures ops issued by the executing thread.
__device__ __forceinline__ void bulk_commit_group() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

// Block until at most `N` most-recently-committed TMA store groups are
// still pending (equivalently: all older groups have finished reading
// SMEM and writing to HBM).  `.read` variant: wait until SMEM has been
// fully read, which is the weaker (and faster) guarantee that suffices
// when the producer will not mutate SMEM for that stage until the next
// acquire.
template <int N>
__device__ __forceinline__ void bulk_wait_group_read() {
    asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory");
}

// Block until ALL in-flight TMA stores have completed (drain).
__device__ __forceinline__ void bulk_wait_all() {
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

// --------------------------------------------------------------------------
//  Kernel : SAME_DEST (all iters store to tile 0)
// --------------------------------------------------------------------------
template <int BLOCK_DIM0, int BLOCK_DIM1, int kNumStages, uint32_t kNumIters>
__global__ __launch_bounds__(32, 1)
void tma_store_same_kernel(uint8_t * __restrict__ gmem_dst,
                           float *d_output)
{
    static constexpr int      kElemSize          = 1;   // FP8 = 1B
    static constexpr uint32_t kSmemSizePerStage  = BLOCK_DIM0 * BLOCK_DIM1 * kElemSize;
    static_assert((kSmemSizePerStage % 16) == 0,
                  "1D TMA requires transfer size to be a multiple of 16 bytes");
    // kInFlight = kNumStages - 1 exactly like CUTLASS PipelineTmaStore's
    // UnacquiredStages default.  With Stages=8, up to 7 store groups may
    // remain pending upon return from acquire; the 8th commit + next
    // acquire then retires the oldest one.
    static constexpr int kInFlight = kNumStages - 1;

    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    auto smem_data = [&](uint32_t stage) -> uint8_t* {
        return smem_buffer + stage * kSmemSizePerStage;
    };

    // Prime SMEM with a deterministic pattern so the TMA store has real
    // data to write.  Each thread touches a disjoint 4B lane of every
    // stage; for a 32-thread warp with 16 KB tiles per stage, each thread
    // writes 128 4B lanes per stage.  This is a one-shot init that
    // happens OUTSIDE the timed region (dwarfed by the 100k-iter loop).
    {
        uint32_t *smem_u32 = reinterpret_cast<uint32_t*>(smem_buffer);
        const uint32_t n_u32 = (uint32_t)kNumStages * (kSmemSizePerStage / 4);
        #pragma unroll 1
        for (uint32_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
            smem_u32[i] = 0xA5A5A5A5u ^ i;
        }
    }
    __syncwarp();
    // Publish prior SMEM writes to the TMA async proxy.  Only needs to
    // happen once before we start issuing TMA stores because we never
    // mutate SMEM again in the timed loop.
    fence_proxy_async_shared_cta();

    uint32_t stage_idx = 0;
    uint32_t iter      = 0;

    auto advance = [&]() {
        stage_idx = (stage_idx == kNumStages - 1) ? 0 : stage_idx + 1;
        ++iter;
    };

    if (elect_one_sync()) {
        // SAME dest : always write to the first tile of gmem_dst
        uint8_t *dst_tile = gmem_dst;

        #pragma unroll 1
        for (; iter < kNumIters; advance()) {
            // CUTLASS PipelineTmaStore::producer_acquire logic:
            //   if (count > UnacquiredStages) tma_store_wait<UnacquiredStages>();
            // i.e. for the first kInFlight iters we do NOT wait at all,
            // letting kInFlight+1 = kNumStages store groups fill the queue.
            if (iter >= (uint32_t)kInFlight) {
                bulk_wait_group_read<kInFlight>();
            }

            // Issue the TMA store S->G (non-blocking).
            tma_store_1d(dst_tile, smem_data(stage_idx), kSmemSizePerStage);

            // Seal this store into its own bulk_group  (= tma_store_arrive).
            bulk_commit_group();
        }

        // Drain: make sure all stores complete before kernel exit so
        // timing reflects the full work.
        bulk_wait_all();
    }

    // Dummy output so the compiler can't DCE anything.
    if (d_output != nullptr && threadIdx.x == 0) {
        d_output[blockIdx.x] = (float)iter;
    }
}

// --------------------------------------------------------------------------
//  Kernel : DIFF_DEST (cycle over num_tiles distinct dest tiles)
// --------------------------------------------------------------------------
template <int BLOCK_DIM0, int BLOCK_DIM1, int kNumStages, uint32_t kNumIters>
__global__ __launch_bounds__(32, 1)
void tma_store_diff_kernel(uint8_t * __restrict__ gmem_dst,
                           uint32_t num_tiles,
                           uint32_t stride,
                           float *d_output)
{
    static constexpr int      kElemSize          = 1;
    static constexpr uint32_t kSmemSizePerStage  = BLOCK_DIM0 * BLOCK_DIM1 * kElemSize;
    static_assert((kSmemSizePerStage % 16) == 0,
                  "1D TMA requires transfer size to be a multiple of 16 bytes");
    static constexpr int kInFlight = kNumStages - 1;

    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    auto smem_data = [&](uint32_t stage) -> uint8_t* {
        return smem_buffer + stage * kSmemSizePerStage;
    };

    // Prime SMEM (one-shot, outside timed loop - see SAME kernel).
    {
        uint32_t *smem_u32 = reinterpret_cast<uint32_t*>(smem_buffer);
        const uint32_t n_u32 = (uint32_t)kNumStages * (kSmemSizePerStage / 4);
        #pragma unroll 1
        for (uint32_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
            smem_u32[i] = 0xA5A5A5A5u ^ i;
        }
    }
    __syncwarp();
    fence_proxy_async_shared_cta();

    uint32_t stage_idx = 0;
    uint32_t iter      = 0;

    // Each CTA walks its own chunk of the tile cycle (helps when grid>1).
    const uint32_t block_tiles   = num_tiles;
    const uint32_t global_start  = blockIdx.x * block_tiles;
    const uint32_t global_end    = global_start + block_tiles - 1;
    uint32_t tile_idx            = global_start;

    auto advance = [&]() {
        stage_idx = (stage_idx == kNumStages - 1) ? 0 : stage_idx + 1;
        ++iter;
        // Advance by `stride` tiles and wrap inside [global_start, global_end].
        uint32_t nxt = tile_idx + stride;
        if (nxt > global_end) nxt = global_start + (nxt - global_end - 1) % block_tiles;
        tile_idx = nxt;
    };

    if (elect_one_sync()) {
        #pragma unroll 1
        for (; iter < kNumIters; advance()) {
            if (iter >= (uint32_t)kInFlight) {
                bulk_wait_group_read<kInFlight>();
            }

            const size_t byte_off = (size_t)tile_idx * kSmemSizePerStage;
            uint8_t *dst_tile = gmem_dst + byte_off;

            tma_store_1d(dst_tile, smem_data(stage_idx), kSmemSizePerStage);
            bulk_commit_group();
        }

        bulk_wait_all();
    }

    if (d_output != nullptr && threadIdx.x == 0) {
        d_output[blockIdx.x] = (float)iter;
    }
}

// --------------------------------------------------------------------------
//  Host driver
// --------------------------------------------------------------------------
enum class Mode { SAME, DIFF };

struct Args {
    uint32_t iters     = 100000;
    int      warmup    = 3;
    int      gpu       = 0;
    Mode     mode      = Mode::SAME;
    uint32_t num_tiles = DIFF_NUM_TILES_DEFAULT;
    bool     hbm_bound = false;
    uint32_t stride    = 0;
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
                "  --mode same|diff     SAME (single tile) or DIFF (many tiles)\n"
                "  --tiles N            number of distinct tiles for DIFF mode (default %u)\n"
                "  --iters N            total TMA iterations (default %u)\n"
                "  --warmup N           warmup launches (default %d)\n"
                "  --gpu id             device id (default 0)\n"
                "  --hbm-bound          defeat L2 write coalescing with large stride\n"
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
    const size_t bytes_per_tile = (size_t)BLOCK_M * BLOCK_K;                   // FP8=1B
    const size_t gbytes         = (args.mode == Mode::DIFF)
                                     ? (bytes_per_tile * args.num_tiles)
                                     : bytes_per_tile;

    if (args.mode == Mode::DIFF) {
        const double work_set_MB = (double)gbytes / (1024.0 * 1024.0);
        if (work_set_MB < 64.0) {
            std::fprintf(stderr,
                "[warn] DIFF working set is only %.1f MB (still small).\n"
                "       Consider --tiles 4000 or larger.\n",
                work_set_MB);
        }
    }

    uint8_t *d_dst = nullptr;
    // 1D TMA requires 16-byte alignment on the dest pointer; cudaMalloc
    // already returns 256-byte aligned memory so this is automatically OK.
    CUDA_CHECK(cudaMalloc(&d_dst, gbytes));
    CUDA_CHECK(cudaMemset(d_dst, 0, gbytes));

    float *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));

    // ---- SMEM sizing
    // Note: only the stage buffers are needed (no mbarriers for store).
    const int smem_size = BLOCK_M * BLOCK_K * K_NUM_STAGES;
    if (smem_size > SMEM_CAP_BYTES) {
        std::fprintf(stderr,
            "SMEM %d B exceeds cap %d B\n", smem_size, SMEM_CAP_BYTES);
        return 1;
    }

    // ---- Kernel selection
    auto same_kernel = &tma_store_same_kernel<BLOCK_M, BLOCK_K, K_NUM_STAGES, 100000u>;
    auto diff_kernel = &tma_store_diff_kernel<BLOCK_M, BLOCK_K, K_NUM_STAGES, 100000u>;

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
    uint32_t stride = args.stride;
    if (stride == 0) {
        if (args.hbm_bound) {
            // Large jump to avoid any L2 write-coalescing help.
            stride = 64u;
            auto gcd = [](uint32_t a, uint32_t b) {
                while (b) { uint32_t t = a % b; a = b; b = t; }
                return a;
            };
            while (num_tiles > 0 && gcd(stride, num_tiles) != 1) ++stride;
        } else {
            stride = 1u;   // sequential walk
        }
    }
    std::printf("[info] DIFF walk stride = %u  (%s)\n", stride,
                args.hbm_bound ? "HBM-bound mode" : "sequential");

    // ---- Warmup ----
    for (int w = 0; w < args.warmup; ++w) {
        if (args.mode == Mode::SAME) {
            void *kargs[] = { (void*)&d_dst, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)same_kernel,
                                        dim3(1), dim3(32),
                                        kargs, smem_size, stm));
        } else {
            void *kargs[] = { (void*)&d_dst, (void*)&num_tiles, (void*)&stride, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)diff_kernel,
                                        dim3(1), dim3(32),
                                        kargs, smem_size, stm));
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
            void *kargs[] = { (void*)&d_dst, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)same_kernel,
                                        dim3(1), dim3(32),
                                        kargs, smem_size, stm));
        } else {
            void *kargs[] = { (void*)&d_dst, (void*)&num_tiles, (void*)&stride, (void*)&d_out };
            CUDA_CHECK(cudaLaunchKernel((const void*)diff_kernel,
                                        dim3(1), dim3(32),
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

    const char *mode_str = (args.mode == Mode::SAME) ? "SAME_DEST  (single tile)"
                         : (args.hbm_bound)          ? "DIFFERENT_DEST (HBM-bound, large stride)"
                                                     : "DIFFERENT_DEST (sequential)";

    std::printf("================================================================\n");
    std::printf("  Simple TMA-STORE benchmark  (single SM, S -> G)\n");
    std::printf("----------------------------------------------------------------\n");
    std::printf("  GPU              : %s  (SM %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("  Mode             : %s\n", mode_str);
    std::printf("  Block tile       : %d x %d  FP8  (%zu B / TMA)\n",
                BLOCK_M, BLOCK_K, bytes_per_iter);
    std::printf("  Pipeline stages  : %d   (in-flight = %d)\n",
                K_NUM_STAGES, K_NUM_STAGES - 1);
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
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
