
// spr.v13.cuda -- shared-memory pipelined SPR for large batches.
//
// v9 gives every (weight block, 128-row tile of X) pair its own CTA, which walks the
// block's slots and gathers X[row, m] straight from global memory: every block rereads
// about half of the K rows of its X tile through L2/L1, which makes v8/v9 L2-bound at
// large M.
//
// v13: a CTA owns TM = 128 consecutive batch rows and CONS consecutive weight blocks
// (one per consumer warp). It walks K in chunks of KT rows. A producer warp copies each
// chunk of X (KT x 128 floats) *and the packed metadata of that chunk* into a ring of
// shared-memory stages with bulk asynchronous copies tracked by mbarriers; the consumer
// warps reduce their block's slots of the chunk from shared memory and release the
// stage. Slots are therefore built per (block, chunk) in prepare(). Each lane owns 4
// consecutive batch rows (float4 shared loads), so all warp-uniform bookkeeping serves
// four outputs, and each slot applies its sum with one FFMA per column and batch row,
// using bf16 coefficients {+1, -1, 0} stored in the 16-byte slot record.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "spr/cuda_launch.cuh"

namespace spr {
namespace {

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

constexpr int kTM = 128;                 // batch rows per CTA: 32 lanes x 4
constexpr int kMaxSmem = 99 * 1024;      // dynamic shared memory per CTA on sm_120
constexpr int kBarrierBytes = 128;       // full[] and empty[] mbarriers, padded

// Consumer warps per CTA: as many as the register budget at 1024 threads allows.
template<int KW> __host__ __device__ constexpr int consumers() { return KW <= 6 ? 31 : 15; }
// Slot record: u16 len, u16 opp, bf16 coefficient per column, padded to 16 bytes.
__host__ __device__ constexpr int record_bytes(int k) { return (4 + 2 * k + 15) / 16 * 16; }
// Metadata blob header: one u32 per consumer warp (segment offset | slot count << 16).
__host__ __device__ constexpr int header_bytes(int cons) { return (4 * cons + 15) / 16 * 16; }

// ---- mbarrier and bulk-copy wrappers (sm_90+) --------------------------------------------
// The GPU build compiles every kernel for one -arch. For older targets the wrappers compile
// to a trap, and supports() rejects devices below compute capability 9.0, so the kernel is
// skipped there instead of breaking the build.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define SPR_V13_ASM(...) __trap()
#else
#define SPR_V13_ASM(...) asm volatile(__VA_ARGS__)
#endif
__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, unsigned count) {
    SPR_V13_ASM("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_addr(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    SPR_V13_ASM("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_addr(bar)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, unsigned bytes) {
    SPR_V13_ASM("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_addr(bar)), "r"(bytes) : "memory");
}
// Waiting warps suspend in hardware until the phase completes (or the hint expires)
// instead of re-polling: polling warps take issue slots from working warps.
constexpr unsigned kSuspendHintNs = 1000000;
__device__ __forceinline__ void mbar_wait(uint64_t* bar, unsigned parity) {
    SPR_V13_ASM("{\n"
                 ".reg .pred p;\n"
                 "WAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
                 "@!p bra WAIT_%=;\n"
                 "}\n" :: "r"(smem_addr(bar)), "r"(parity), "r"(kSuspendHintNs) : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
    SPR_V13_ASM("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(bytes), "r"(smem_addr(bar)) : "memory");
}

// Xp: K x Mp (Mp = M rounded up to kTM, zero-padded by bind()). Y: N x M, column-major.
template<int KW, int KT>
__global__ void __launch_bounds__((consumers<KW>() + 1) * 32, 1)
spr_v13_kernel(const float* __restrict__ Xp, float* __restrict__ Y, int M, int Mp, int K, int N,
               int num_blocks, int num_chunks, int stages, int meta_cap,
               const uint8_t* __restrict__ meta, const uint64_t* __restrict__ blob_offset) {
    constexpr int CONS = consumers<KW>();
    constexpr int REC = record_bytes(KW);
    constexpr int XBYTES = KT * kTM * 4;
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem);
    uint64_t* empty = full + stages;
    float* xs = reinterpret_cast<float*>(smem + kBarrierBytes);
    uint8_t* ms = smem + kBarrierBytes + size_t(stages) * XBYTES;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tile = blockIdx.x;
    const int m0 = blockIdx.y * kTM;

    if (threadIdx.x == 0) {
        for (int s = 0; s < stages; ++s) {
            mbar_init(full + s, 1);
            mbar_init(empty + s, CONS);
        }
        SPR_V13_ASM("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (warp == CONS) {
        // Producer: one stage per chunk, reused once every consumer warp released it.
        const uint64_t* offsets = blob_offset + size_t(tile) * num_chunks;
        int s = 0;
        unsigned phase = 0;  // parity of the current pass over the ring
        for (int c = 0; c < num_chunks; ++c) {
            if (c >= stages)
                mbar_wait(empty + s, phase ^ 1);
            const int rows = min(KT, K - c * KT);
            const uint64_t lo = offsets[c];
            const unsigned blob = unsigned(offsets[c + 1] - lo);
            if (lane == 0)
                mbar_arrive_expect_tx(full + s, unsigned(rows) * kTM * 4 + blob);
            __syncwarp();
            float* dst = xs + size_t(s) * KT * kTM;
            for (int r = lane; r < rows; r += 32)
                bulk_copy(dst + r * kTM, Xp + size_t(c * KT + r) * Mp + m0, kTM * 4, full + s);
            if (lane == 0 && blob)
                bulk_copy(ms + size_t(s) * meta_cap, meta + lo, blob, full + s);
            if (++s == stages) { s = 0; phase ^= 1; }
        }
        return;
    }

    float y[KW][4] = {};
    int s = 0;
    unsigned phase = 0;
    for (int c = 0; c < num_chunks; ++c) {
        mbar_wait(full + s, phase);
        const uint8_t* blob = ms + size_t(s) * meta_cap;
        const uint32_t header = reinterpret_cast<const uint32_t*>(blob)[warp];
        const int n = header >> 16;
        const uint8_t* rec = blob + (header & 0xffff);
        const uint16_t* rowp = reinterpret_cast<const uint16_t*>(rec + n * REC);
        const uint8_t* xl = reinterpret_cast<const uint8_t*>(xs + size_t(s) * KT * kTM + lane * 4);

        for (int d = 0; d < n; ++d, rec += REC) {
            uint32_t w[REC / 4];
#pragma unroll
            for (int q = 0; q < REC / 16; ++q) {
                const uint4 v = reinterpret_cast<const uint4*>(rec)[q];
                w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
            }
            const int len = w[0] & 0xffff, opp = w[0] >> 16;
            // Row entries are byte offsets (row * 512) into the stage's X buffer. Slots are
            // short (~3 rows), so plain loops beat nvcc's x8 unroll with remainder ladders.
            float sum[4] = {};
            const uint16_t* end = rowp + len;
#pragma unroll 1
            for (; rowp != end; ++rowp) {
                const float4 v = *reinterpret_cast<const float4*>(xl + *rowp);
                sum[0] += v.x; sum[1] += v.y; sum[2] += v.z; sum[3] += v.w;
            }
            if (opp) {
                float o[4] = {};
                end = rowp + opp;
#pragma unroll 1
                for (; rowp != end; ++rowp) {
                    const float4 v = *reinterpret_cast<const float4*>(xl + *rowp);
                    o[0] += v.x; o[1] += v.y; o[2] += v.z; o[3] += v.w;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[i] -= o[i];
            }
            // y[j] += c_j * sum, c_j in {+1, -1, 0} as bf16 (upper half of the float).
#pragma unroll
            for (int j = 0; j < KW; ++j) {
                const uint32_t word = w[1 + j / 2];
                const float cj = __uint_as_float((j & 1) ? (word & 0xffff0000u) : (word << 16));
#pragma unroll
                for (int i = 0; i < 4; ++i) y[j][i] = fmaf(cj, sum[i], y[j][i]);
            }
        }
        __syncwarp();
        if (lane == 0)
            mbar_arrive(empty + s);
        if (++s == stages) { s = 0; phase ^= 1; }
    }

    const int b = tile * CONS + warp;
    if (b >= num_blocks)
        return;
#pragma unroll
    for (int j = 0; j < KW; ++j) {
        const int col = b * KW + j;
        if (col >= N)
            continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + lane * 4 + i;
            if (m < M)
                Y[size_t(col) * M + m] = y[j][i];
        }
    }
}

template<class T>
void upload(T*& device, const std::vector<T>& host, const char* name) {
    if (host.empty())
        return;
    const size_t bytes = host.size() * sizeof(T);
    cuda_check(cudaMalloc(&device, bytes), name);
    cuda_check(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice), name);
}

class SPRV13CUDA final : public CudaLaunch {
    int K_ = 0, N_ = 0, k_ = 0, num_blocks_ = 0, num_tiles_ = 0, num_chunks_ = 0;
    int chunk_ = 64, meta_cap_ = 0, cons_ = 31;
    static constexpr int stages_ = 2;   // ring depth: deeper rings need shorter chunks (slower)
    size_t output_adds_ = 0, total_rows_ = 0;

    std::vector<uint8_t> meta_;
    std::vector<uint64_t> blob_offset_;
    uint8_t* d_meta_ = nullptr;
    uint64_t* d_blob_offset_ = nullptr;

    struct Binding {
        const float* host_x;
        float* host_y;
        int M, Mp;
        float* d_x;
        float* d_y;
    };
    std::vector<Binding> bindings_;

    static constexpr int kMaxM = 65535 * kTM;

    void check_io(const IO& io) const {
        if (io.M < 0 || io.M > kMaxM || io.K != K_ || io.N != N_)
            throw std::invalid_argument("spr.v13.cuda: IO shape differs from prepared weights");
    }

    void free_metadata() noexcept {
        cudaFree(d_meta_);
        cudaFree(d_blob_offset_);
        d_meta_ = nullptr;
        d_blob_offset_ = nullptr;
    }

    void free_bindings() noexcept {
        for (const Binding& binding : bindings_) {
            cudaFree(binding.d_x);
            cudaFree(binding.d_y);
        }
        bindings_.clear();
    }

    const Binding& binding_for(const IO& io) const {
        for (const Binding& binding : bindings_)
            if (binding.host_x == io.X && binding.host_y == io.Y && binding.M == io.M)
                return binding;
        throw std::logic_error("spr.v13.cuda: call bind() before run() or finish()");
    }

    int smem_bytes() const {
        return kBarrierBytes + stages_ * (chunk_ * kTM * 4 + meta_cap_);
    }

    template<int KW, int KT>
    void launch_kt(const Binding& binding) {
        const dim3 grid(num_tiles_, (binding.M + kTM - 1) / kTM);
        const int smem = smem_bytes();
        cuda_check(cudaFuncSetAttribute(spr_v13_kernel<KW, KT>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem),
                   "set v13 shared memory");
        spr_v13_kernel<KW, KT><<<grid, (consumers<KW>() + 1) * 32, smem>>>(
            binding.d_x, binding.d_y, binding.M, binding.Mp, K_, N_, num_blocks_, num_chunks_,
            stages_, meta_cap_, d_meta_, d_blob_offset_);
    }

    template<int KW>
    void launch(const Binding& binding) {
        switch (chunk_) {
            case 16: launch_kt<KW, 16>(binding); break;
            case 32: launch_kt<KW, 32>(binding); break;
            default: launch_kt<KW, 64>(binding); break;
        }
    }

    // Sign-normalized grouping of the nonzero rows of one (block, chunk), as v9 does for a
    // whole block: the highest nonzero column of each row is normalized to +1, rows of P
    // come first, then rows of -P. Appends the warp segment (records, then row offsets).
    void pack_segment(const int8_t* W, int c0, int width, int r0, int r1,
                      std::vector<uint8_t>& out, int& slots) {
        struct KeyedRow {
            uint64_t key;    // (pattern << 1) | opposite
            uint16_t offset; // byte offset of the row in a stage: (r - r0) * kTM * 4
        };
        thread_local std::vector<KeyedRow> keyed;
        thread_local std::vector<uint16_t> rows;
        keyed.clear();
        rows.clear();
        for (int r = r0; r < r1; ++r) {
            uint64_t key = 0;
            bool opposite = false;
            for (int j = width - 1; j >= 0; --j) {
                const int8_t w = W[size_t(r) * N_ + c0 + j];
                if (key == 0 && w != 0) opposite = w < 0;
                const int digit = opposite ? -w : w;
                key = 3 * key + (digit == 1 ? 1u : digit == -1 ? 2u : 0u);
            }
            if (key)
                keyed.push_back({(key << 1) | uint64_t(opposite), uint16_t((r - r0) * kTM * 4)});
        }
        std::sort(keyed.begin(), keyed.end(), [](const KeyedRow& a, const KeyedRow& b) {
            return a.key < b.key;
        });
        const int rec = record_bytes(k_);
        slots = 0;
        for (size_t i = 0; i < keyed.size();) {
            const size_t start = i;
            const uint64_t group = keyed[i].key >> 1;
            while (i < keyed.size() && keyed[i].key == (group << 1))
                rows.push_back(keyed[i++].offset);
            const size_t split = i;
            while (i < keyed.size() && keyed[i].key == ((group << 1) | 1))
                rows.push_back(keyed[i++].offset);
            uint16_t len = uint16_t(split - start), opp = uint16_t(i - split);
            // A lone -P uses its actual signs and needs no extra subtraction.
            const bool flip = len == 0;
            if (flip)
                std::swap(len, opp);
            uint16_t record[24] = {};
            record[0] = len;
            record[1] = opp;
            uint64_t key = group;
            int nonzero = 0;
            for (int j = 0; j < width; ++j, key /= 3) {
                const unsigned digit = key % 3;
                if (!digit) continue;
                ++nonzero;
                record[2 + j] = (digit == 1) != flip ? 0x3f80 : 0xbf80;  // bf16 +1 / -1
            }
            output_adds_ += (opp != 0) + nonzero;
            const size_t at = out.size();
            out.resize(at + rec);
            std::memcpy(out.data() + at, record, rec);
            ++slots;
        }
        const size_t at = out.size();
        out.resize(at + rows.size() * sizeof(uint16_t));
        if (!rows.empty())
            std::memcpy(out.data() + at, rows.data(), rows.size() * sizeof(uint16_t));
        total_rows_ += rows.size();
        out.resize((out.size() + 15) / 16 * 16, 0);
    }

    void pack(const int8_t* W) {
        meta_.clear();
        blob_offset_.assign(1, 0);
        output_adds_ = total_rows_ = 0;
        meta_cap_ = 0;
        const int header = header_bytes(cons_);
        for (int t = 0; t < num_tiles_; ++t) {
            for (int c = 0; c < num_chunks_; ++c) {
                const size_t base = meta_.size();
                meta_.resize(base + header, 0);
                const int r0 = c * chunk_, r1 = std::min(K_, r0 + chunk_);
                for (int w = 0; w < cons_; ++w) {
                    const int b = t * cons_ + w;
                    const uint32_t offset = uint32_t(meta_.size() - base);
                    int slots = 0;
                    if (b < num_blocks_)
                        pack_segment(W, b * k_, std::min(k_, N_ - b * k_), r0, r1, meta_, slots);
                    if (offset > 0xffff || slots > 0xffff)
                        throw std::runtime_error("spr.v13.cuda: metadata blob too large");
                    const uint32_t h = offset | uint32_t(slots) << 16;
                    std::memcpy(meta_.data() + base + 4 * w, &h, 4);
                }
                meta_cap_ = std::max<int>(meta_cap_, int(meta_.size() - base));
                blob_offset_.push_back(meta_.size());
            }
        }
    }

public:
    SPRV13CUDA() = default;
    SPRV13CUDA(const SPRV13CUDA&) = delete;
    SPRV13CUDA& operator=(const SPRV13CUDA&) = delete;

    ~SPRV13CUDA() override {
        free_metadata();
        free_bindings();
    }

    std::string name() const override { return "spr.v13.cuda"; }
    bool uses_k() const override { return true; }
    Layout layout() const override { return Layout::ColMajor; }

    // Bulk asynchronous copies with mbarrier transaction counts need sm_90 or newer.
    static bool device_supported() {
        static const bool ok = [] {
            int device = 0, major = 0;
            return cudaGetDevice(&device) == cudaSuccess &&
                   cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                   major >= 9;
        }();
        return ok;
    }

    bool supports(int M, int K, int N, const Params& p) const override {
        return device_supported() && M >= 0 && M <= kMaxM && K >= 0 && K <= 65535 && p.k >= 1 && p.k <= 16 &&
               N >= 0 && N <= 65535 * p.k;
    }

    void prepare(const int8_t* W, int K, int N, const Params& p) override {
        if (!supports(0, K, N, p))
            throw std::invalid_argument("spr.v13.cuda: unsupported weight shape or k");
        K_ = K;
        N_ = N;
        k_ = p.k;
        cons_ = k_ <= 6 ? 31 : 15;
        num_blocks_ = (N + k_ - 1) / k_;
        num_tiles_ = (num_blocks_ + cons_ - 1) / cons_;
        free_bindings();
        free_metadata();

        // Largest chunk (64 rows, 2 stages) whose stages fit in shared memory together with
        // this W's metadata; denser W needs more metadata per chunk and falls back to 32 or 16.
        for (chunk_ = 64; ; chunk_ /= 2) {
            num_chunks_ = (K + chunk_ - 1) / chunk_;
            pack(W);
            if (smem_bytes() <= kMaxSmem) break;
            if (chunk_ == 16)
                throw std::runtime_error("spr.v13.cuda: metadata does not fit in shared memory");
        }
        upload(d_meta_, meta_, "upload metadata");
        upload(d_blob_offset_, blob_offset_, "upload blob offsets");
    }

    // Copy X into a K x Mp layout, Mp = M rounded up to a CTA tile, zero-padded, so every
    // row of a tile is one aligned 512-byte bulk copy. Layout only, no arithmetic on X.
    void bind(const IO& io) override {
        check_io(io);
        const size_t M = io.M, K = K_, N = N_;
        const size_t Mp = (M + kTM - 1) / kTM * kTM;
        const size_t max_floats = std::numeric_limits<size_t>::max() / sizeof(float);
        if (Mp && (K > max_floats / Mp || N > max_floats / Mp))
            throw std::overflow_error("SPR CUDA allocation size overflow");
        const size_t x_bytes = Mp * K * sizeof(float);
        const size_t y_bytes = M * N * sizeof(float);

        for (auto it = bindings_.begin(); it != bindings_.end(); ++it) {
            if (it->host_x == io.X && it->host_y == io.Y && it->M == io.M) {
                cuda_check(cudaFree(it->d_x), "cudaFree old X");
                cuda_check(cudaFree(it->d_y), "cudaFree old Y");
                bindings_.erase(it);
                break;
            }
        }

        Binding binding{io.X, io.Y, io.M, int(Mp), nullptr, nullptr};
        try {
            if (y_bytes > 0)
                cuda_check(cudaMalloc(&binding.d_y, y_bytes), "cudaMalloc Y");
            if (x_bytes > 0) {
                cuda_check(cudaMalloc(&binding.d_x, x_bytes), "cudaMalloc X");
                cuda_check(cudaMemset(binding.d_x, 0, x_bytes), "cudaMemset X");
                if (M)
                    cuda_check(cudaMemcpy2D(binding.d_x, Mp * sizeof(float), io.X, M * sizeof(float),
                                            M * sizeof(float), K, cudaMemcpyHostToDevice),
                               "cudaMemcpy2D X");
            }
            bindings_.push_back(binding);
        } catch (...) {
            cudaFree(binding.d_x);
            cudaFree(binding.d_y);
            throw;
        }
    }

    void enqueue(IO& io) override {
        check_io(io);
        if (!io.M || !N_)
            return;
        const Binding& binding = binding_for(io);
        switch (k_) {
            case 1: launch<1>(binding); break;
            case 2: launch<2>(binding); break;
            case 3: launch<3>(binding); break;
            case 4: launch<4>(binding); break;
            case 5: launch<5>(binding); break;
            case 6: launch<6>(binding); break;
            case 7: launch<7>(binding); break;
            case 8: launch<8>(binding); break;
            case 9: launch<9>(binding); break;
            case 10: launch<10>(binding); break;
            case 11: launch<11>(binding); break;
            case 12: launch<12>(binding); break;
            case 13: launch<13>(binding); break;
            case 14: launch<14>(binding); break;
            case 15: launch<15>(binding); break;
            case 16: launch<16>(binding); break;
            default: throw std::logic_error("spr.v13.cuda: invalid prepared k");
        }
        cuda_check(cudaGetLastError(), "launch spr_v13_kernel");
    }

    void finish(IO& io) override {
        check_io(io);
        if (!io.M || !N_)
            return;
        const Binding& binding = binding_for(io);
        cuda_check(cudaMemcpy(io.Y, binding.d_y, size_t(io.M) * N_ * sizeof(float),
                              cudaMemcpyDeviceToHost), "download Y");
    }

    size_t bytes() const override {
        return meta_.size() + blob_offset_.size() * sizeof(uint64_t);
    }

    double adds_per_row() const override {
        return static_cast<double>(total_rows_) + output_adds_;
    }
};

SPR_REGISTER_KERNEL("spr.v13.cuda", SPRV13CUDA);
} // namespace
} // namespace spr
