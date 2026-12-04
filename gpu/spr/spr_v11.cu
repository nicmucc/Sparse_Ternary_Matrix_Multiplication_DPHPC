#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "spr/cuda_launch.cuh"

namespace spr {
namespace {

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

// slot with lenght and masks for patterns
// bits in the masks refer to columns of this weight block left to right.
struct Slot {
    uint16_t len, pos_mask, neg_mask;
};


struct BlockMetadata {
    size_t row, slot;
    int num_slots, width;
};

// FP32 adaptation of spr_decode in llm/spr_linear.cu, using v8's host packing.
template<int KW>
__global__ void spr_v11_kernel(const float* X, float* Y, size_t num_blocks,
                                  const BlockMetadata* blocks, const Slot* slots,
                                  const uint16_t* rows) {
    const int lane = threadIdx.x % 32;
    const size_t b = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= num_blocks)
        return;

    const BlockMetadata block = blocks[b];
    size_t row = block.row;
    float y[KW] = {};
    for (int d = 0; d < block.num_slots; ++d) {
        const Slot slot = slots[block.slot + d];
        float partial = 0.f;
        for (int t = lane; t < slot.len; t += 32)
            partial += X[rows[row + t]];
        row += slot.len;
#pragma unroll
        for (int j = 0; j < KW; ++j) {
            if (slot.pos_mask & (1u << j)) y[j] += partial;
            if (slot.neg_mask & (1u << j)) y[j] -= partial;
        }
    }

#pragma unroll
    for (int j = 0; j < KW; ++j) {
        for (int offset = 16; offset; offset /= 2)
            y[j] += __shfl_down_sync(0xffffffff, y[j], offset);
        if (lane == 0 && j < block.width)
            Y[b * KW + j] = y[j];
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

class SPRV11CUDA final : public CudaLaunch {
    int K_ = 0, N_ = 0, k_ = 0;

    std::vector<Slot> slots_;
    std::vector<uint16_t> rows_;
    std::vector<BlockMetadata> blocks_;

    // gpu copies
    Slot* d_slots_ = nullptr;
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
        if (io.M < 0 || io.M > 1 || io.K != K_ || io.N != N_)
            throw std::invalid_argument("spr.v11.cuda: unsupported IO shape");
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
        throw std::logic_error("spr.v11.cuda: call bind() before run() or finish()");
    }

    template<int KW>
    void launch(const Binding& binding) {
        constexpr int threads = 128;
        constexpr int warps = threads / 32;
        spr_v11_kernel<KW><<<(blocks_.size() + warps - 1) / warps, threads>>>(
            binding.d_x, binding.d_y, blocks_.size(), d_blocks_, d_slots_, d_rows_);
    }

public:
    SPRV11CUDA() = default;
    SPRV11CUDA(const SPRV11CUDA&) = delete;
    SPRV11CUDA& operator=(const SPRV11CUDA&) = delete;

    ~SPRV11CUDA() override {
        free_metadata();
        free_bindings();
    }

    std::string name() const override { return "spr.v11.cuda"; }
    bool uses_k() const override { return true; }
    Layout layout() const override { return Layout::ColMajor; }

    bool supports(int M, int K, int N, const Params& p) const override {
        return M >= 0 && M <= 1 && K >= 0 && K <= 65535 && p.k >= 1 && p.k <= 16 &&
               N >= 0 && N <= 65535 * p.k;
    }

    void prepare(const int8_t* W, int K, int N, const Params& p) override {
        if (!supports(0, K, N, p))
            throw std::invalid_argument("spr.v11.cuda: unsupported weight shape or k");

        K_ = K;
        N_ = N;
        k_ = p.k;
        free_bindings();
        free_metadata();
        slots_.clear();
        rows_.clear();
        blocks_.clear();

        struct KeyedRow {
            uint32_t key;
            uint16_t row;
        };
        std::vector<KeyedRow> keyed;
        keyed.reserve(K);
        for (int c0 = 0; c0 < N; c0 += k_) {
            const int width = std::min(k_, N - c0);
            BlockMetadata block{rows_.size(), slots_.size(), 0, width};
            keyed.clear();
            for (int r = 0; r < K; ++r) {
                uint32_t key = 0;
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
                uint32_t key = keyed[i].key;
                do {
                    rows_.push_back(keyed[i++].row);
                } while (i < keyed.size() && keyed[i].key == key);

                Slot slot{static_cast<uint16_t>(i - start), 0, 0};
                for (int j = 0; j < width; ++j, key /= 3) {
                    const unsigned digit = key % 3;
                    if (digit == 1) slot.pos_mask |= uint16_t(1u << j);
                    if (digit == 2) slot.neg_mask |= uint16_t(1u << j);
                }
                slots_.push_back(slot);
            }
            block.num_slots = static_cast<int>(slots_.size() - block.slot);
            blocks_.push_back(block);
        }

        upload(d_blocks_, blocks_, "upload blocks");
        upload(d_rows_, rows_, "upload rows");
        upload(d_slots_, slots_, "upload slots");
    }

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
            default: throw std::logic_error("spr.v11.cuda: invalid prepared k");
        }
        cuda_check(cudaGetLastError(), "launch spr_v11_kernel");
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
        return slots_.size() * sizeof(Slot) + rows_.size() * sizeof(uint16_t) +
               blocks_.size() * sizeof(BlockMetadata);
    }
};

SPR_REGISTER_KERNEL("spr.v11.cuda", SPRV11CUDA);
} // namespace
} // namespace spr
