#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "spr/kernel.hpp"

namespace spr {
namespace {

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template<class Mask>
struct Slot {
    uint16_t len;
    uint16_t first;
    Mask pos_mask, neg_mask;
};
static_assert(sizeof(Slot<uint32_t>) == 12 && sizeof(Slot<uint64_t>) == 24,
              "first must live in the former padding");

struct BlockMetadata {
    size_t row, slot;
    int num_slots, width;
};

template<int KW, class Mask>
__global__ void spr_v12_kernel(const float* X, float* Y, int M,
                              const BlockMetadata* blocks, const Slot<Mask>* slots,
                              const uint16_t* rows) {
    const size_t m = size_t(blockIdx.y) * blockDim.x + threadIdx.x;
    if (m >= size_t(M))
        return;

    const size_t b = blockIdx.x;
    const BlockMetadata block = blocks[b];
    float y[KW] = {};
    size_t row = block.row;

    for (int d = 0; d < block.num_slots; d += 2) {
        const auto slot = slots[block.slot + d];
        // A missing partner has zero length and empty scatter masks.
        const auto next = d + 1 < block.num_slots ? slots[block.slot + d + 1] : Slot<Mask>{};
        const size_t next_row = row + slot.len;
        const int common_len = slot.len < next.len ? slot.len : next.len;
        float sum_A = 0.0f;
        float sum_B = 0.0f;
        for (int t = 0; t < common_len; ++t) {
            const float value_A = X[size_t(rows[row + t]) * M + m];
            const float value_B = X[size_t(rows[next_row + t]) * M + m];
            sum_A += value_A;
            sum_B += value_B;
        }
        for (int t = common_len; t < slot.len; ++t)
            sum_A += X[size_t(rows[row + t]) * M + m];
        for (int t = common_len; t < next.len; ++t)
            sum_B += X[size_t(rows[next_row + t]) * M + m];
        row = next_row + next.len;

#pragma unroll
        for (int j = 0; j < KW; ++j) {
            if (slot.pos_mask & (Mask{1} << j)) y[j] += sum_A;
            if (slot.neg_mask & (Mask{1} << j)) y[j] -= sum_A;
            if (next.pos_mask & (Mask{1} << j)) y[j] += sum_B;
            if (next.neg_mask & (Mask{1} << j)) y[j] -= sum_B;
        }
    }

#pragma unroll
    for (int j = 0; j < KW; ++j)
        if (j < block.width)
            Y[(b * KW + j) * size_t(M) + m] = y[j];
}

// The v10 kernel gives one thread per batch row, so at M=1 a CTA has one working
// lane that walks every slot alone. Here the 128 threads of a CTA are spread over
// (batch row m, slot partition).

//  Small batches (M <= 32) with blocks of width KW >= 4.
constexpr int kWideMin = 4; // minimum SPR block width (min value of KW) for the split kernel
constexpr int kSplitMaxM = 32; // maximum batch size for this kernel (Max value of M)

constexpr int threadsPerBlock = 128; // number of threads per CUDA block

template<int KW, class Mask>
__global__ void spr_v12_split_kernel(const float* X, float* Y, int M,
                                     const BlockMetadata* blocks, const Slot<Mask>* slots,
                                     const uint16_t* rows) {

    // rounds it to the nearest multiple of 4
    constexpr int KWP = (KW + 3) & ~3;
    // stride is distance in memory between two consecutive slots in coef table
    constexpr int STRIDE = KWP | 4; // this always makes it an odd multiple of 4
    // with padding we have always a mapping
    // 0 4 8 12 16 20 24 28
    // this sacrifices small amount of shared memory for better parallel access

    __shared__ float coef[threadsPerBlock * STRIDE];  // coef[slot * STRIDE + j] in {+1, -1, 0}
    // span[s] = first row of slot s (low 16 bits, relative to the block) | len << 16.
    // Both come straight from the slot: no prefix scan on the GPU any more.
    __shared__ uint32_t span[threadsPerBlock];

    const int t = threadIdx.x;
    const int warp = t >> 5; // warp index
    const int lane = t & 31; // lane index within the warp

    // smallest power of 2^k >= M --> k = ceil(log(k))
    const int mp = M <= 1 ? 1 : 1 << (32 - __clz(M - 1)); // ensures later that we can use bitwise indexing
    // thread groups will thus fit neatly inside warps

    // this is essentially taking threadIdx % M
    const int m = t & (mp - 1);

    // total number of slot partitions
    const int parts = threadsPerBlock / mp;
    // the particular partition the thread belongs to
    const int part = threadIdx.x / mp;

    const bool active = m < M;

    const size_t b = blockIdx.x;
    const BlockMetadata block = blocks[b];
    const uint16_t* block_rows = rows + block.row;

    float y[KW] = {};

    for (int base = 0; base < block.num_slots; base += threadsPerBlock) {
        // determinaning the num of valid slots
        const int n = min(threadsPerBlock, block.num_slots - base);

        __syncthreads();  // the previous tile is fully consumed

        // Thread t decodes slot t of the tile.
        Slot<Mask> slot{};
        if (t < n)
            slot = slots[block.slot + base + t]; // each thread loads one slot

#pragma unroll
        // here i decode the slot compressed bitmasks
        for (int j = 0; j < KW; ++j)
            coef[t * STRIDE + j] = ((slot.pos_mask >> j) & 1) ? 1.0f : ((slot.neg_mask >> j) & 1) ? -1.0f : 0.0f;

        span[t] = slot.first | uint32_t(slot.len) << 16; // bit pack offset and length into one 32 bit value

        __syncthreads(); // the tile's table and spans are complete

        if (active) {
            // part is the partition of this particular thread belongs to
            // parts is total number of partitions
            for (int s = part; s < n; s += parts) {
                const uint32_t sp = span[s]; 
                const int len = sp >> 16; // lenght from above
                const uint16_t* r = block_rows + (sp & 0xffffu); // row + offset
                // accumulate slot's segmented sum
                float sum = 0.0f;
                for (int i = 0; i < len; ++i)
                    sum += X[size_t(r[i]) * M + m]; 
                
                // fused multiply add the read coef into output y
#pragma unroll
                for (int j = 0; j < KW; ++j)
                    y[j] = fmaf(coef[s * STRIDE + j], sum, y[j]);
            }
        }
    }

    // this kernel performs a warp BUTTERFLY level reduction -- a bit like in the recitation on reductions 
    // to obtain the complete contribution of the warp we need to accumulate
    // all of the different slots the threads have reduced
    for (int off = 16; off >= mp; off >>= 1) {
#pragma unroll
        for (int j = 0; j < KW; ++j)
            y[j] += __shfl_xor_sync(0xffffffffu, y[j], off); // CUDA intrinsic allows a thread to read a register from another lane
    }
    __syncthreads();  // the coefficient table is free: reuse it as [warp][m][KW]

    // previously coef was used to store decoded ternary coefficients
    // now that we have processed every slot we no longer need those coefficients
    // instead of allocating another shared mem array we reuse the existing one 
    float* partial = coef; 
    const int wm = mp < 32 ? mp : 32; // min(M, 32) --> if M = 4 only lanes 0, 1, 2 and 3 write their results into shared memory
    if (lane < wm) {
#pragma unroll
        for (int j = 0; j < KW; ++j)
            partial[(warp * wm + lane) * KW + j] = y[j]; // partial[warp][batch_row][output_column]
    }
    __syncthreads();

    // distribute output elements across threads
    for (int e = threadIdx.x; e < mp * KW; e += threadsPerBlock) { // block strided loop 
        const int j = e / mp;
        const int row = e % mp;

        if (row < M && j < block.width) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < threadsPerBlock / 32; ++w)
                v += partial[(w * wm + row) * KW + j]; // partial[batch_row][output_column] accumulation across warps
            Y[(b * KW + j) * size_t(M) + row] = v; // write to the y vector output 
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

class SPRV12CUDA final : public Kernel {
    int K_ = 0, N_ = 0, k_ = 0;
    size_t output_adds_ = 0;

    size_t slot_bytes_ = 0;
    std::vector<uint16_t> rows_;
    std::vector<BlockMetadata> blocks_;

    // gpu copies
    void* d_slots_ = nullptr;
    uint16_t* d_rows_ = nullptr;
    BlockMetadata* d_blocks_ = nullptr;

    struct Binding {
        const float* host_x;
        float* host_y;
        int M;
        float* d_x;
        float* d_y;
    };
    std::vector<Binding> bindings_;

    void check_io(const IO& io) const {
        if (io.M < 0 || io.M > 65535 * 128 || io.K != K_ || io.N != N_)
            throw std::invalid_argument("spr.v12.cuda: IO shape differs from prepared weights");
    }

    void free_metadata() noexcept {
        cudaFree(d_slots_);
        cudaFree(d_rows_);
        cudaFree(d_blocks_);
        d_slots_ = nullptr;
        d_rows_ = nullptr;
        d_blocks_ = nullptr;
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
        throw std::logic_error("spr.v12.cuda: call bind() before run() or finish()");
    }

    template<int KW>
    void launch(const Binding& binding) {
        // E4 only: small batches with wide blocks use the split kernel; every
        // other shape runs the original v10 kernel with its original launch.
        const bool split = KW >= kWideMin && binding.M <= kSplitMaxM;
        const int threads = split ? threadsPerBlock : 128;
        const dim3 grid(blocks_.size(), split ? 1 : (size_t(binding.M) + threads - 1) / threads);
        using Mask = std::conditional_t<(KW <= 32), uint32_t, uint64_t>;
        auto* kernel = split ? spr_v12_split_kernel<KW, Mask> : spr_v12_kernel<KW, Mask>;
        kernel<<<grid, threads>>>(binding.d_x, binding.d_y, binding.M,
                                  d_blocks_, static_cast<const Slot<Mask>*>(d_slots_), d_rows_);
    }

public:
    SPRV12CUDA() = default;
    SPRV12CUDA(const SPRV12CUDA&) = delete;
    SPRV12CUDA& operator=(const SPRV12CUDA&) = delete;

    ~SPRV12CUDA() override {
        free_metadata();
        free_bindings();
    }

    std::string name() const override { return "spr.v12.cuda"; }
    bool uses_k() const override { return true; }
    Layout layout() const override { return Layout::ColMajor; }

    bool supports(int M, int K, int N, const Params& p) const override {
        return M >= 0 && M <= 65535 * 128 && K >= 0 && K <= 65535 &&
               ((p.k >= 1 && p.k <= 16) || p.k == 24 || p.k == 32 || p.k == 48 || p.k == 64) &&
               N >= 0 && N <= 65535 * p.k;
    }

    void prepare(const int8_t* W, int K, int N, const Params& p) override {
        if (!supports(0, K, N, p))
            throw std::invalid_argument("spr.v12.cuda: unsupported weight shape or k");

        K_ = K;
        N_ = N;
        k_ = p.k;
        output_adds_ = 0;
        free_bindings();
        free_metadata();
        slot_bytes_ = 0;
        rows_.clear();
        blocks_.clear();

        if (k_ <= 32)
            prepare_slots<uint64_t, uint32_t>(W, K, N);
        else
            prepare_slots<unsigned __int128, uint64_t>(W, K, N);

        upload(d_blocks_, blocks_, "upload blocks");
        upload(d_rows_, rows_, "upload rows");
    }

private:
    // Base-3 needs 102 bits at width 64. Keys live only on the host.
    template<class Key, class Mask>
    void prepare_slots(const int8_t* W, int K, int N) {
        std::vector<Slot<Mask>> slots;
        struct KeyedRow {
            Key key;
            uint16_t row;
        };
        std::vector<KeyedRow> keyed;
        keyed.reserve(K);
        for (int c0 = 0; c0 < N; c0 += k_) {
            const int width = std::min(k_, N - c0);
            BlockMetadata block{rows_.size(), slots.size(), 0, width};
            keyed.clear();
            for (int r = 0; r < K; ++r) {
                Key key = 0;
                for (int j = width - 1; j >= 0; --j) {
                    const int8_t w = W[size_t(r) * N + c0 + j];
                    key = 3 * key + (w == 1 ? 1u : w == -1 ? 2u : 0u);
                }
                if (key)
                    keyed.push_back({key, static_cast<uint16_t>(r)});
            }
            std::sort(keyed.begin(), keyed.end(), [](const KeyedRow& a, const KeyedRow& b) {
                return a.key < b.key;
            });

            for (size_t i = 0; i < keyed.size();) {
                const size_t start = i;
                Key key = keyed[i].key;
                do {
                    rows_.push_back(keyed[i++].row);
                } while (i < keyed.size() && keyed[i].key == key);

                // first row of this slot, relative to the block's first row
                Slot<Mask> slot{static_cast<uint16_t>(i - start),
                                static_cast<uint16_t>(start), 0, 0};
                for (int j = 0; j < width; ++j, key /= 3) {
                    const unsigned digit = key % 3;
                    if (digit == 1) slot.pos_mask |= Mask{1} << j;
                    if (digit == 2) slot.neg_mask |= Mask{1} << j;
                }
                output_adds_ += __builtin_popcountll(slot.pos_mask | slot.neg_mask);
                slots.push_back(slot);
            }
            block.num_slots = static_cast<int>(slots.size() - block.slot);
            blocks_.push_back(block);
        }

        slot_bytes_ = slots.size() * sizeof(Slot<Mask>);
        if (slot_bytes_) {
            cuda_check(cudaMalloc(&d_slots_, slot_bytes_), "allocate slots");
            cuda_check(cudaMemcpy(d_slots_, slots.data(), slot_bytes_, cudaMemcpyHostToDevice),
                       "upload slots");
        }
    }

public:
    void bind(const IO& io) override {
        check_io(io);
        const size_t M = io.M, K = K_, N = N_;
        const size_t max_floats = std::numeric_limits<size_t>::max() / sizeof(float);
        if (M && (K > max_floats / M || N > max_floats / M))
            throw std::overflow_error("SPR CUDA allocation size overflow");

        const size_t x_bytes = M * K * sizeof(float);
        const size_t y_bytes = M * N * sizeof(float);

        // The shared correctness suite interleaves several live Bound objects for
        // one prepared kernel. Keep each binding's device buffers until rebind or
        // the next prepare(), rather than retaining only the most recent shape.
        for (auto it = bindings_.begin(); it != bindings_.end(); ++it) {
            if (it->host_x == io.X && it->host_y == io.Y && it->M == io.M) {
                cuda_check(cudaFree(it->d_x), "cudaFree old X");
                cuda_check(cudaFree(it->d_y), "cudaFree old Y");
                bindings_.erase(it);
                break;
            }
        }

        Binding binding{io.X, io.Y, io.M, nullptr, nullptr};
        try {
            if (y_bytes > 0)
                cuda_check(cudaMalloc(&binding.d_y, y_bytes), "cudaMalloc Y");
            if (x_bytes > 0) {
                cuda_check(cudaMalloc(&binding.d_x, x_bytes), "cudaMalloc X");
                cuda_check(cudaMemcpy(binding.d_x, io.X, x_bytes, cudaMemcpyHostToDevice),
                           "cudaMemcpy X");
            }
            bindings_.push_back(binding);
        } catch (...) {
            cudaFree(binding.d_x);
            cudaFree(binding.d_y);
            throw;
        }
    }

    void run(IO& io) override {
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
            case 24: launch<24>(binding); break;
            case 32: launch<32>(binding); break;
            case 48: launch<48>(binding); break;
            case 64: launch<64>(binding); break;
            default: throw std::logic_error("spr.v12.cuda: invalid prepared k");
        }
        cuda_check(cudaGetLastError(), "launch spr_v12_kernel");
        cuda_check(cudaDeviceSynchronize(), "execute spr_v12_kernel");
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
        return slot_bytes_ + rows_.size() * sizeof(uint16_t) +
               blocks_.size() * sizeof(BlockMetadata);
    }

    double adds_per_row() const override {
        return static_cast<double>(rows_.size()) + output_adds_;
    }
};

SPR_REGISTER_KERNEL("spr.v12.cuda", SPRV12CUDA);
} // namespace
} // namespace spr
