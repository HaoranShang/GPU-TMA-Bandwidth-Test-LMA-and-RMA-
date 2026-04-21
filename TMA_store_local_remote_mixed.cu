// =============================================================================
//  TMA_store_local_remote_mixed.cu
//  -------------------------------------------------------------------------
//  Single-SM TMA STORE bandwidth comparison: local HBM vs remote HBM (P2P),
//  with a configurable local/remote ratio interleaved inside warp 0.
//
//  Background
//  ----------
//  This is the companion of `TMA_store_hbm_1d.cu` (single-SM store-to-local
//  baseline). We add:
//     1) store-to-remote via CUDA P2P direct: another GPU's HBM is mapped
//        into this GPU's virtual address space via cudaDeviceEnablePeerAccess.
//        The returned pointer can be used directly as the `gmem` operand
//        of `cp.async.bulk.global.shared::cta.bulk_group`.
//     2) a 'mixed' mode where warp 0 interleaves local-dest and remote-dest
//        stores in the SAME loop, following a Bresenham schedule so the
//        `mix_local : mix_remote` ratio is maintained over long runs with
//        maximally even spacing (not a burst-then-burst pattern).
//
//  Measured signal
//  ---------------
//  Steady-state TMA STORE issue throughput (bytes / time), single SM,
//  single warp, elected lane.  The SMEM stages are initialised once
//  outside the timed region, and are NEVER mutated during the loop; so
//  the fence.proxy.async.shared::cta is issued only once at kernel start.
//
//  Pipeline (unchanged vs TMA_store_hbm_1d.cu)
//  -------------------------------------------
//     kInFlight = kNumStages - 1
//     for iter in [0, kNumIters):
//         if (iter >= kInFlight)  cp.async.bulk.wait_group.read <kInFlight>
//         cp.async.bulk.global.shared::cta.bulk_group [dst], [smem_stage], B
//         cp.async.bulk.commit_group
//     cp.async.bulk.wait_group.read 0     // drain
//
//  Modes
//  -----
//     LOCAL_ONLY    every iter stores to local HBM (baseline)
//     REMOTE_ONLY   every iter stores to remote HBM on peer GPU
//     MIXED         interleaved by Bresenham ratio mix_local:mix_remote
//
//  Build (Hopper H100 / H20, at least 2 GPUs with P2P):
//     nvcc -O3 -arch=sm_90a -std=c++17 TMA_store_local_remote_mixed.cu \
//          -o tma_store_lr -lcuda
//
//  Typical runs:
//     # (1) local-only baseline
//     ./tma_store_lr --mode local  --tiles 8000
//     # (2) remote-only baseline (GPU0 -> GPU1 via NVLink)
//     ./tma_store_lr --mode remote --tiles 8000 --src-gpu 0 --dst-gpu 1
//     # (3) mixed 3:1 local:remote
//     ./tma_store_lr --mode mixed  --tiles 8000 --mix 3:1
//     # (4) sweep of mix ratios at fixed total iters
//     ./tma_store_lr --sweep
// =============================================================================

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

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
//  Static config (keep in sync with TMA_store_hbm_1d.cu for direct compare)
// --------------------------------------------------------------------------
#ifndef BLOCK_M
#define BLOCK_M 128
#endif
#ifndef BLOCK_K
#define BLOCK_K 128                           // FP8 tile = 128*128 = 16 KB
#endif
#ifndef K_NUM_STAGES
#define K_NUM_STAGES 14                       // same depth as store baseline
#endif
#ifndef DIFF_NUM_TILES_DEFAULT
#define DIFF_NUM_TILES_DEFAULT (10000u * K_NUM_STAGES)
#endif
#define SMEM_CAP_BYTES (224 * 1024)

// --------------------------------------------------------------------------
//  Device-side PTX helpers
// --------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_ptr(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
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

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// 1D bulk store: smem -> gmem (either local HBM or peer-mapped remote HBM).
__device__ __forceinline__
void tma_store_1d(void *gmem_dst, const void *smem_src, uint32_t size_bytes) {
    uint32_t smem_int = smem_ptr(smem_src);
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
        ::
        "l"(gmem_dst),
        "r"(smem_int),
        "r"(size_bytes)
        : "memory");
}

__device__ __forceinline__ void bulk_commit_group() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void bulk_wait_group_read() {
    asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void bulk_wait_all() {
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

// --------------------------------------------------------------------------
//  Kernel
// --------------------------------------------------------------------------
//  Modes encoded by (mix_local, mix_remote):
//     LOCAL_ONLY  : mix_remote == 0, mix_local  > 0  => always local
//     REMOTE_ONLY : mix_local  == 0, mix_remote > 0  => always remote
//     MIXED       : both > 0 => Bresenham-interleaved ratio
//
//  Bresenham ratio walker (integer-only, no drift over long loops):
//     acc = 0;
//     for each iter:
//         acc += mix_remote;              // accumulate "remote pressure"
//         if (acc >= mix_local) {
//             go_remote = true; acc -= mix_local;
//         } else {
//             go_remote = false;
//         }
//  This yields long-run ratio exactly mix_local : mix_remote with the
//  most even spacing (e.g. mix=3:1 => L L L R L L L R ...).
// --------------------------------------------------------------------------
template <int BLOCK_DIM0, int BLOCK_DIM1, int kNumStages, uint32_t kNumIters>
__global__ __launch_bounds__(32, 1)
void tma_store_mixed_kernel(uint8_t * __restrict__ local_dst,
                            uint8_t * __restrict__ remote_dst,
                            uint32_t              local_tiles,
                            uint32_t              remote_tiles,
                            uint32_t              mix_local,
                            uint32_t              mix_remote,
                            uint32_t              local_stride,
                            uint32_t              remote_stride,
                            float                *d_output)
{
    static constexpr uint32_t kTileBytes = (uint32_t)BLOCK_DIM0 * BLOCK_DIM1 * 1;  // FP8
    static_assert((kTileBytes % 16) == 0,
                  "1D TMA requires transfer size to be a multiple of 16 bytes");
    static constexpr int kInFlight = kNumStages - 1;

    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    auto smem_data = [&](uint32_t stage) -> uint8_t* {
        return smem_buffer + (size_t)stage * kTileBytes;
    };

    // ---- One-shot SMEM prime (outside the timed loop's per-iter path) ----
    {
        uint32_t *smem_u32 = reinterpret_cast<uint32_t*>(smem_buffer);
        const uint32_t n_u32 = (uint32_t)kNumStages * (kTileBytes / 4);
        #pragma unroll 1
        for (uint32_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
            smem_u32[i] = 0xA5A5A5A5u ^ i;
        }
    }
    __syncwarp();
    fence_proxy_async_shared_cta();

    if (!elect_one_sync()) {
        // Dummy output so compiler doesn't DCE anything.
        if (d_output != nullptr && threadIdx.x == 0) {
            d_output[blockIdx.x] = 0.f;
        }
        return;
    }

    // ---- Walker state for local and remote target streams ----
    // Each stream independently cycles through its own `tiles` tile set
    // with its own `stride`, wrapping on overflow.  This guarantees that
    // the working set per stream exceeds L2 and that the L2 prefetcher
    // cannot absorb the write stream (no writes go through L2 anyway
    // for `cp.async.bulk.global.shared::cta.bulk_group`, but we still
    // walk unique addresses to avoid any HBM row-buffer shortcut).
    uint32_t local_idx  = 0;
    uint32_t remote_idx = 0;

    // Pipeline state.
    uint32_t stage_idx = 0;

    // Bresenham ratio accumulator.
    uint32_t acc = 0;

    #pragma unroll 1
    for (uint32_t iter = 0; iter < kNumIters; ++iter) {
        // Producer-acquire: same logic as TMA_store_hbm_1d.cu
        if (iter >= (uint32_t)kInFlight) {
            bulk_wait_group_read<kInFlight>();
        }

        // Pick destination for THIS iteration.
        bool go_remote;
        if (mix_remote == 0) {
            go_remote = false;                               // LOCAL_ONLY
        } else if (mix_local == 0) {
            go_remote = true;                                // REMOTE_ONLY
        } else {
            acc += mix_remote;
            if (acc >= mix_local) {
                go_remote = true;
                acc     -= mix_local;
            } else {
                go_remote = false;
            }
        }

        uint8_t *dst_tile;
        if (go_remote) {
            const size_t byte_off = (size_t)remote_idx * kTileBytes;
            dst_tile = remote_dst + byte_off;
            uint32_t nxt = remote_idx + remote_stride;
            if (nxt >= remote_tiles) nxt -= remote_tiles;
            remote_idx = nxt;
        } else {
            const size_t byte_off = (size_t)local_idx * kTileBytes;
            dst_tile = local_dst + byte_off;
            uint32_t nxt = local_idx + local_stride;
            if (nxt >= local_tiles) nxt -= local_tiles;
            local_idx = nxt;
        }

        tma_store_1d(dst_tile, smem_data(stage_idx), kTileBytes);
        bulk_commit_group();

        stage_idx = (stage_idx == kNumStages - 1) ? 0 : stage_idx + 1;
    }

    // Drain: make sure every store actually completes so the timing
    // captures end-to-end work, not just "issued".  For peer writes this
    // is critical - wait_group.read<0> only returns after SMEM has been
    // fully read, which implies the NVLink transaction has at least
    // been injected; the trailing host-side cudaDeviceSynchronize then
    // ensures the peer GPU has accepted the writes.
    bulk_wait_all();

    if (d_output != nullptr && threadIdx.x == 0) {
        d_output[blockIdx.x] = (float)kNumIters;
    }
}

// --------------------------------------------------------------------------
//  Host driver
// --------------------------------------------------------------------------
enum class Mode { LOCAL, REMOTE, MIXED };

struct Args {
    int      src_gpu       = 0;
    int      dst_gpu       = 1;
    uint32_t iters         = 100000;          // total TMA iters
    uint32_t local_tiles   = DIFF_NUM_TILES_DEFAULT;
    uint32_t remote_tiles  = DIFF_NUM_TILES_DEFAULT;
    uint32_t local_stride  = 1;
    uint32_t remote_stride = 1;
    uint32_t mix_local     = 1;
    uint32_t mix_remote    = 0;
    int      warmup        = 3;
    Mode     mode          = Mode::LOCAL;
    bool     sweep         = false;           // sweep mix ratios
};

static void parse_mix(const std::string &s, uint32_t &ml, uint32_t &mr) {
    // accepts "L:R", both >=0, at least one >0.
    auto pos = s.find(':');
    if (pos == std::string::npos) {
        std::fprintf(stderr, "--mix expects L:R, got: %s\n", s.c_str());
        std::exit(1);
    }
    ml = (uint32_t)std::stoul(s.substr(0, pos));
    mr = (uint32_t)std::stoul(s.substr(pos + 1));
    if (ml == 0 && mr == 0) {
        std::fprintf(stderr, "--mix L:R cannot both be zero\n");
        std::exit(1);
    }
}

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
        if      (s == "--src-gpu")        a.src_gpu      = std::stoi (need(s.c_str()));
        else if (s == "--dst-gpu")        a.dst_gpu      = std::stoi (need(s.c_str()));
        else if (s == "--iters")          a.iters        = (uint32_t)std::stoul(need(s.c_str()));
        else if (s == "--warmup")         a.warmup       = std::stoi (need(s.c_str()));
        else if (s == "--local-tiles")    a.local_tiles  = (uint32_t)std::stoul(need(s.c_str()));
        else if (s == "--remote-tiles")   a.remote_tiles = (uint32_t)std::stoul(need(s.c_str()));
        else if (s == "--local-stride")   a.local_stride = (uint32_t)std::stoul(need(s.c_str()));
        else if (s == "--remote-stride")  a.remote_stride= (uint32_t)std::stoul(need(s.c_str()));
        else if (s == "--tiles") {
            uint32_t t = (uint32_t)std::stoul(need(s.c_str()));
            a.local_tiles = a.remote_tiles = t;
        }
        else if (s == "--mix")            parse_mix(need(s.c_str()), a.mix_local, a.mix_remote);
        else if (s == "--sweep")          a.sweep = true;
        else if (s == "--mode") {
            std::string v = need(s.c_str());
            if      (v == "local"  || v == "LOCAL")  a.mode = Mode::LOCAL;
            else if (v == "remote" || v == "REMOTE") a.mode = Mode::REMOTE;
            else if (v == "mixed"  || v == "MIXED")  a.mode = Mode::MIXED;
            else { std::fprintf(stderr, "Unknown mode: %s\n", v.c_str()); std::exit(1); }
        }
        else if (s == "-h" || s == "--help") {
            std::printf(
                "Usage: %s [options]\n"
                "  --mode local|remote|mixed    test mode\n"
                "  --src-gpu <id>               sender GPU    (default 0)\n"
                "  --dst-gpu <id>               peer   GPU    (default 1)\n"
                "  --iters N                    total TMA iters (default 100000)\n"
                "  --tiles N                    set both --local-tiles and --remote-tiles\n"
                "  --local-tiles N              distinct local  dest tiles (default %u)\n"
                "  --remote-tiles N             distinct remote dest tiles (default %u)\n"
                "  --local-stride N             tile stride for local walk  (default 1)\n"
                "  --remote-stride N            tile stride for remote walk (default 1)\n"
                "  --mix L:R                    interleave ratio (e.g. 3:1) for --mode mixed\n"
                "  --sweep                      run mix sweep { 0:1, 1:7, 1:3, 1:1, 3:1, 7:1, 1:0 }\n"
                "  --warmup N                   warmup launches (default 3)\n"
                "\n"
                "  Compile-time: BLOCK_M=%d BLOCK_K=%d TILE=%dB STAGES=%d\n",
                argv[0],
                DIFF_NUM_TILES_DEFAULT, DIFF_NUM_TILES_DEFAULT,
                BLOCK_M, BLOCK_K,
                BLOCK_M * BLOCK_K, K_NUM_STAGES);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", s.c_str());
            std::exit(1);
        }
    }
}

// ---- Enable bidirectional P2P between src and dst ----
static void enable_p2p(int a, int b) {
    int can_ab = 0, can_ba = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can_ab, a, b));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can_ba, b, a));
    if (!can_ab || !can_ba) {
        std::fprintf(stderr,
                     "GPU %d <-> GPU %d: P2P is not available.\n", a, b);
        std::exit(1);
    }
    CUDA_CHECK(cudaSetDevice(a));
    cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CUDA_CHECK(e);
    CUDA_CHECK(cudaSetDevice(b));
    e = cudaDeviceEnablePeerAccess(a, 0);
    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CUDA_CHECK(e);
    CUDA_CHECK(cudaSetDevice(a));
}

// ---- One run of the kernel; returns elapsed ms ----
struct RunResult {
    double  ms;
    double  gbps_total;
    double  gbps_local;     // based on local-byte share of total time
    double  gbps_remote;    // based on remote-byte share of total time
    size_t  bytes_local;
    size_t  bytes_remote;
};

static RunResult run_one_config(
    const Args          &args,
    uint32_t             mix_local,
    uint32_t             mix_remote,
    uint8_t             *d_local,
    uint8_t             *d_remote,
    float               *d_out,
    void               (*kernel)(uint8_t*, uint8_t*, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t, float*),
    int                  smem_size,
    cudaEvent_t          ev_beg,
    cudaEvent_t          ev_end,
    cudaStream_t         stm)
{
    // Count how many iters are local vs remote using the exact Bresenham
    // walk we'll use inside the kernel.
    uint64_t cnt_local = 0, cnt_remote = 0;
    if (mix_remote == 0) {
        cnt_local = args.iters;
    } else if (mix_local == 0) {
        cnt_remote = args.iters;
    } else {
        uint32_t acc = 0;
        for (uint32_t i = 0; i < args.iters; ++i) {
            acc += mix_remote;
            if (acc >= mix_local) { cnt_remote++; acc -= mix_local; }
            else                  { cnt_local++; }
        }
    }

    const size_t bytes_per_tile = (size_t)BLOCK_M * BLOCK_K;
    const size_t bytes_local    = cnt_local  * bytes_per_tile;
    const size_t bytes_remote   = cnt_remote * bytes_per_tile;
    const size_t bytes_total    = bytes_local + bytes_remote;

    uint32_t lt = args.local_tiles;
    uint32_t rt = args.remote_tiles;
    uint32_t ls = args.local_stride;
    uint32_t rs = args.remote_stride;
    uint32_t ml = mix_local;
    uint32_t mr = mix_remote;

    void *kargs[] = {
        (void*)&d_local, (void*)&d_remote,
        (void*)&lt, (void*)&rt,
        (void*)&ml, (void*)&mr,
        (void*)&ls, (void*)&rs,
        (void*)&d_out
    };

    // Warmup.
    for (int w = 0; w < args.warmup; ++w) {
        CUDA_CHECK(cudaLaunchKernel((const void*)kernel,
                                    dim3(1), dim3(32),
                                    kargs, smem_size, stm));
    }
    CUDA_CHECK(cudaStreamSynchronize(stm));

    // Timed run.
    CUDA_CHECK(cudaEventRecord(ev_beg, stm));
    CUDA_CHECK(cudaLaunchKernel((const void*)kernel,
                                dim3(1), dim3(32),
                                kargs, smem_size, stm));
    CUDA_CHECK(cudaEventRecord(ev_end, stm));
    CUDA_CHECK(cudaStreamSynchronize(stm));
    CUDA_CHECK(cudaDeviceSynchronize());

    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_beg, ev_end));

    RunResult r{};
    r.ms            = ms;
    r.bytes_local   = bytes_local;
    r.bytes_remote  = bytes_remote;
    r.gbps_total    = (double)bytes_total / (ms * 1e-3) / 1e9;
    // Per-side bandwidth uses the aggregated wall-time of the mixed run
    // with the byte share attributed to that side.  This is the "effective
    // bandwidth observed by that side while sharing the TMA issue path".
    r.gbps_local    = (bytes_local  == 0) ? 0.0
                       : (double)bytes_local  / (ms * 1e-3) / 1e9;
    r.gbps_remote   = (bytes_remote == 0) ? 0.0
                       : (double)bytes_remote / (ms * 1e-3) / 1e9;
    return r;
}

int main(int argc, char **argv) {
    Args args; parse(argc, argv, args);

    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (args.src_gpu >= ndev || args.dst_gpu >= ndev
        || args.src_gpu == args.dst_gpu) {
        std::fprintf(stderr,
            "Need >= 2 distinct GPUs; ndev=%d src=%d dst=%d\n",
            ndev, args.src_gpu, args.dst_gpu);
        return 1;
    }

    enable_p2p(args.src_gpu, args.dst_gpu);

    cudaDeviceProp prop_src{}, prop_dst{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop_src, args.src_gpu));
    CUDA_CHECK(cudaGetDeviceProperties(&prop_dst, args.dst_gpu));
    if (prop_src.major < 9) {
        std::fprintf(stderr,
            "src GPU %d needs SM 9.0+, has %d.%d\n",
            args.src_gpu, prop_src.major, prop_src.minor);
        return 1;
    }

    // ---- Allocate buffers ----
    const size_t bytes_per_tile = (size_t)BLOCK_M * BLOCK_K;
    const size_t local_bytes    = bytes_per_tile * args.local_tiles;
    const size_t remote_bytes   = bytes_per_tile * args.remote_tiles;

    uint8_t *d_local  = nullptr;
    uint8_t *d_remote = nullptr;
    float   *d_out    = nullptr;

    CUDA_CHECK(cudaSetDevice(args.src_gpu));
    CUDA_CHECK(cudaMalloc(&d_local, local_bytes));
    CUDA_CHECK(cudaMemset(d_local, 0, local_bytes));
    CUDA_CHECK(cudaMalloc(&d_out,   sizeof(float)));
    CUDA_CHECK(cudaMemset(d_out,   0, sizeof(float)));

    CUDA_CHECK(cudaSetDevice(args.dst_gpu));
    CUDA_CHECK(cudaMalloc(&d_remote, remote_bytes));
    CUDA_CHECK(cudaMemset(d_remote, 0, remote_bytes));

    // Switch back to src for kernel launches.
    CUDA_CHECK(cudaSetDevice(args.src_gpu));

    // ---- Kernel selection ----
    constexpr uint32_t ITERS_PER_LAUNCH = 100000u;
    // We fix kernel's template kNumIters to ITERS_PER_LAUNCH; if args.iters
    // exceeds that, we loop-launch.  But for this test 100k is the natural
    // per-launch granularity.
    using Kernel = void(*)(uint8_t*, uint8_t*, uint32_t, uint32_t,
                           uint32_t, uint32_t, uint32_t, uint32_t, float*);
    auto kernel = (Kernel)&tma_store_mixed_kernel<BLOCK_M, BLOCK_K,
                                                  K_NUM_STAGES,
                                                  ITERS_PER_LAUNCH>;
    const int smem_size = BLOCK_M * BLOCK_K * K_NUM_STAGES;
    if (smem_size > SMEM_CAP_BYTES) {
        std::fprintf(stderr, "SMEM %d B exceeds cap %d B\n",
                     smem_size, SMEM_CAP_BYTES);
        return 1;
    }
    CUDA_CHECK(cudaFuncSetAttribute(
        (const void*)kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_CAP_BYTES));

    // If the user asks for iters != ITERS_PER_LAUNCH, warn & clamp; for
    // consistency we only expose the fixed-iter kernel.  (Launching multiple
    // times would repeat the walker-state reset, which confounds the test.)
    if (args.iters != ITERS_PER_LAUNCH) {
        std::printf("[info] kernel kNumIters is fixed at %u; ignoring "
                    "--iters %u (use -DITERS_PER_LAUNCH=N if you really need a "
                    "different value)\n",
                    ITERS_PER_LAUNCH, args.iters);
        args.iters = ITERS_PER_LAUNCH;
    }

    cudaStream_t stm{};
    CUDA_CHECK(cudaStreamCreate(&stm));
    cudaEvent_t ev_beg{}, ev_end{};
    CUDA_CHECK(cudaEventCreate(&ev_beg));
    CUDA_CHECK(cudaEventCreate(&ev_end));

    // ---- Build list of (mix_local, mix_remote) configs to run ----
    std::vector<std::pair<uint32_t,uint32_t>> cfgs;
    if (args.sweep) {
        // mix sweep at a fixed total iter count
        cfgs = {
            {1, 0},     // 100% local
            {7, 1},     //  87.5% / 12.5%
            {3, 1},     //  75% / 25%
            {1, 1},     //  50% / 50%
            {1, 3},     //  25% / 75%
            {1, 7},     //  12.5% / 87.5%
            {0, 1},     // 100% remote
        };
    } else {
        uint32_t ml, mr;
        switch (args.mode) {
            case Mode::LOCAL:  ml = 1; mr = 0; break;
            case Mode::REMOTE: ml = 0; mr = 1; break;
            case Mode::MIXED:
                ml = args.mix_local;
                mr = args.mix_remote;
                if (ml == 0 && mr == 0) { ml = 1; mr = 1; }
                break;
        }
        cfgs.push_back({ml, mr});
    }

    // ---- Banner ----
    std::printf("=================================================================\n");
    std::printf("  TMA STORE : single-SM local vs remote HBM (P2P direct)\n");
    std::printf("-----------------------------------------------------------------\n");
    std::printf("  src GPU            : %d  %s (SM %d.%d, %d SMs)\n",
                args.src_gpu, prop_src.name, prop_src.major, prop_src.minor,
                prop_src.multiProcessorCount);
    std::printf("  dst (peer) GPU     : %d  %s (SM %d.%d)\n",
                args.dst_gpu, prop_dst.name, prop_dst.major, prop_dst.minor);
    std::printf("  Tile               : %d x %d FP8 = %zu B\n",
                BLOCK_M, BLOCK_K, bytes_per_tile);
    std::printf("  Pipeline stages    : %d  (in-flight = %d)\n",
                K_NUM_STAGES, K_NUM_STAGES - 1);
    std::printf("  SMEM used          : %d B\n", smem_size);
    std::printf("  Iters / launch     : %u\n", args.iters);
    std::printf("  Local  tiles/strd  : %u / %u  (working set = %.1f MB)\n",
                args.local_tiles, args.local_stride,
                (double)local_bytes / (1024.0 * 1024.0));
    std::printf("  Remote tiles/strd  : %u / %u  (working set = %.1f MB)\n",
                args.remote_tiles, args.remote_stride,
                (double)remote_bytes / (1024.0 * 1024.0));
    std::printf("-----------------------------------------------------------------\n");
    std::printf("%-10s %-10s %-10s %-12s %-12s %-12s %-12s\n",
                "mix_L:R", "local%", "remote%",
                "time_ms", "GB/s_tot", "GB/s_L", "GB/s_R");
    std::printf("-----------------------------------------------------------------\n");

    // ---- Run all configs ----
    for (auto [ml, mr] : cfgs) {
        RunResult r = run_one_config(args, ml, mr,
                                     d_local, d_remote, d_out,
                                     kernel, smem_size,
                                     ev_beg, ev_end, stm);
        double frac_l = (double)r.bytes_local  /
                        (double)(r.bytes_local + r.bytes_remote);
        double frac_r = 1.0 - frac_l;
        char mix_str[16];
        std::snprintf(mix_str, sizeof(mix_str), "%u:%u", ml, mr);
        std::printf("%-10s %-10.2f %-10.2f %-12.3f %-12.2f %-12.2f %-12.2f\n",
                    mix_str,
                    frac_l * 100.0, frac_r * 100.0,
                    r.ms, r.gbps_total, r.gbps_local, r.gbps_remote);
        std::fflush(stdout);
    }
    std::printf("=================================================================\n");
    std::printf("  GB/s_L / GB/s_R are the local-share / remote-share portion of\n"
                "  the aggregate throughput (bytes_side / total_wall_time).  In the\n"
                "  100%%-one-side rows they equal the stand-alone bandwidth.\n");
    std::printf("=================================================================\n");

    // ---- Cleanup ----
    CUDA_CHECK(cudaEventDestroy(ev_beg));
    CUDA_CHECK(cudaEventDestroy(ev_end));
    CUDA_CHECK(cudaStreamDestroy(stm));
    CUDA_CHECK(cudaFree(d_local));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaSetDevice(args.dst_gpu));
    CUDA_CHECK(cudaFree(d_remote));
    return 0;
}
