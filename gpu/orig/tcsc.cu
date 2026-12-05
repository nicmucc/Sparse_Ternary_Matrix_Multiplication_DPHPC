// FP32, general-sparsity Merged TCSC (Zhu et al.). The GPU kernels and tile
// selection come from the pinned release; see patched/tcsc_tails.patch.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <thrust/device_vector.h>

#include "spr/cuda_launch.cuh"
#define SPR_TCSC_DEVICE_KERNELS_ONLY
#include "tcsc_kernel.cuh"

namespace spr {
namespace {

int tile_width(int K) {
    DISPATCH_K(K, tile, fragment, (void)fragment; return tile;);
}

int64_t round_up(int n, int tile) {
    return (int64_t(n) + tile - 1) / tile * tile;
}

class MergedTCSC final : public CudaLaunch {
    int padded_k_ = 0, padded_n_ = 0;
    thrust::device_vector<int16_t> indices_;
    thrust::device_vector<int32_t> offsets_;
    thrust::device_vector<float> x_, y_;

public:
    std::string name() const override { return "tcsc.merged.cuda"; }

    bool supports(int M, int K, int N, const Params&) const override {
        if (M < 0 || K < 0 || N < 0) return false;
        const int tile = tile_width(K);
        const int64_t kp = round_up(K, tile), np = round_up(N, tile);
        constexpr int limit = std::numeric_limits<int32_t>::max();
        // Native kernels use 32-bit addressing and grid.y holds the M tiles.
        const int tile_m = M % 8 == 0 ? 8 : M % 4 == 0 ? 4 : M % 2 == 0 ? 2 : 1;
        return kp <= limit - tile && np <= limit - tile && kp * M <= limit &&
               np * M <= limit && (kp / tile) * np <= limit / 4 &&
               (M != 1 || int64_t(N) * 32 <= UINT32_MAX) && M / tile_m <= 65535;
    }

    void prepare(const int8_t* W, int K, int N, const Params& p) override {
        if (!supports(0, K, N, p)) throw std::invalid_argument("unsupported TCSC weight shape");
        const int tile = tile_width(K);
        padded_k_ = static_cast<int>(round_up(K, tile));
        padded_n_ = static_cast<int>(round_up(N, tile));
        const int tiles = padded_k_ / tile;
        std::vector<int16_t> indices, pos, neg;
        std::vector<int32_t> offsets(size_t(padded_n_) * tiles * 4, 0);
        pos.reserve(tile);
        neg.reserve(tile);
        for (int c = 0; c < N; ++c) {
            for (int t = 0; t < tiles; ++t) {
                pos.clear();
                neg.clear();
                const int base = t * tile;
                for (int j = 0; j < std::min(tile, K - base); ++j) {
                    const int w = W[size_t(base + j) * N + c];
                    if (w > 0) pos.push_back(static_cast<int16_t>(j));
                    if (w < 0) neg.push_back(static_cast<int16_t>(j));
                }
                // GEMV advances signed index cursors by up to 64 per iteration.
                if (indices.size() + pos.size() + neg.size() + 3 > INT32_MAX - 64)
                    throw std::overflow_error("TCSC index offsets exceed int32");
                auto* meta = offsets.data() + (size_t(c) * tiles + t) * 4;
                meta[0] = static_cast<int32_t>(indices.size());
                const size_t pairs = std::min(pos.size(), neg.size());
                for (size_t i = 0; i < pairs; ++i) {
                    indices.push_back(pos[i]);
                    indices.push_back(neg[i]);
                }
                meta[1] = static_cast<int32_t>(indices.size());
                const auto& tail = pos.size() >= neg.size() ? pos : neg;
                indices.insert(indices.end(), tail.begin() + pairs, tail.end());
                meta[2] = static_cast<int32_t>(indices.size());
                meta[3] = pos.size() >= neg.size() ? 1 : -1;
                // Align the next short4 load. Padding is outside the logical range.
                indices.resize((indices.size() + 3) / 4 * 4);
            }
        }
        // Give empty ranges a valid base so all-zero weights take the same kernel path.
        if (K && N && indices.empty()) indices.resize(4);
        indices_ = indices;
        offsets_ = offsets;
    }

    void bind(const IO& io) override {
        if (!io.M || !io.N) return;
        const int stride = io.M == 1 ? io.N : padded_n_;
        y_.resize(size_t(io.M) * stride);
        if (!io.K) return;
        if (io.M == 1) {
            x_.assign(io.X, io.X + io.K);
        } else {
            // The upstream SpMM reads column-major X and writes row-major Y.
            std::vector<float> x(size_t(io.M) * padded_k_, 0.f);
            for (int m = 0; m < io.M; ++m)
                for (int j = 0; j < io.K; ++j)
                    x[size_t(j) * io.M + m] = io.X[size_t(m) * io.K + j];
            x_ = x;
        }
    }

    void enqueue(IO& io) override {
        if (!io.M || !io.N) return;
        if (!io.K) {
            check_cuda(cudaMemset(y_.data().get(), 0, y_.size() * sizeof(float)), "zero TCSC output");
            return;
        }
        // Single-matrix launch geometry and template selection from the upstream
        // callers. The released SpMM visits K tiles in order and needs no swizzle table.
        DISPATCH_K(io.K, tk, fragment,
            if (io.M == 1) {
                ter_tiled_mcsc_spmv<tk, false, float, int16_t><<<(io.N + 7) / 8, 256>>>(
                    x_.data().get(), indices_.data().get(), offsets_.data().get(),
                    y_.data().get(), 1, io.N, io.K);
            } else {
                DISPATCH_M(io.M, vec, tm,
                    const dim3 grid(padded_n_ / tk, io.M / tm);
                    ter_tiled_mcsc_spmm<tm, tk, tk, fragment, false, false, vec, float, int16_t>
                        <<<grid, tk>>>(x_.data().get(), indices_.data().get(), offsets_.data().get(),
                                      nullptr, y_.data().get(), io.M, padded_n_, padded_k_);
                );
            }
        );
        check_cuda(cudaGetLastError(), "launch Merged TCSC");
    }

    void finish(IO& io) override {
        if (!io.M || !io.N) return;
        const size_t width = size_t(io.N) * sizeof(float);
        const size_t pitch = size_t(io.M == 1 ? io.N : padded_n_) * sizeof(float);
        check_cuda(cudaMemcpy2D(io.Y, width, y_.data().get(), pitch, width, io.M,
                                cudaMemcpyDeviceToHost), "download TCSC output");
    }

    size_t bytes() const override {
        return indices_.size() * sizeof(int16_t) + offsets_.size() * sizeof(int32_t);
    }
};

SPR_REGISTER_KERNEL("tcsc.merged.cuda", MergedTCSC);

} // namespace
} // namespace spr
