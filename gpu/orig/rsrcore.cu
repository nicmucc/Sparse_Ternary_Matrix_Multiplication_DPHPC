// Native adapter for RSR-core's FP32 ternary GEMV v2.0.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <thrust/device_vector.h>

#include "spr/cuda_launch.cuh"
#include "rsr_ternary_v2_0.cuh"

extern "C" void rsr_ternary_prep_nonsquare(
    const int8_t* matrix, int rows, int cols, int k, int32_t* perms, int32_t* ends,
    int32_t* offsets, int8_t* scatter_rows, int8_t* signs, int32_t* block_meta, int32_t* sizes);

namespace spr {
namespace {

class RSRCoreV2 final : public CudaLaunch {
    int k_ = 0, blocks_ = 0;
    size_t pitch_ = 0;
    thrust::device_vector<uint16_t> perms_;
    thrust::device_vector<uint64_t> groups_;
    thrust::device_vector<int32_t> meta_;
    thrust::device_vector<float> x_, y_;

public:
    std::string name() const override { return "rsrcore.ternary_v2_0.cuda"; }
    bool uses_k() const override { return true; }
    bool supports(int M, int K, int N, const Params& p) const override {
        // Same counting-sort bound as the CPU adapter. Permutation indices are 16-bit.
        return M >= 0 && K >= 0 && K <= 65535 && N >= 0 && p.k >= 1 && p.k <= 12 &&
               (int64_t(N) + p.k - 1) / p.k <= std::numeric_limits<int>::max() / 2;
    }

    void prepare(const int8_t* W, int K, int N, const Params& p) override {
        if (!supports(0, K, N, p)) throw std::invalid_argument("unsupported RSR-core v2 shape or k");
        k_ = p.k;
        blocks_ = N / k_ + (N % k_ != 0);
        pitch_ = size_t(blocks_) * k_;
        std::vector<uint16_t> perms(size_t(blocks_) * K);
        std::vector<uint64_t> groups;
        std::vector<int32_t> meta(size_t(blocks_) * 2);

        // Feed the original C preprocessor one zero-padded block of W^T at a time.
        std::vector<int8_t> block(size_t(k_) * K);
        const int max_groups = std::min(K, 1 << (2 * k_));
        std::vector<int32_t> perm(K), ends(max_groups), offsets(max_groups + 1);
        std::vector<int8_t> rows(size_t(max_groups) * k_), signs(rows.size());
        for (int b = 0; K && b < blocks_; ++b) {
            const int first = b * k_;
            const int width = std::min(k_, N - first);
            for (int r = 0; r < K; ++r)
                for (int c = 0; c < width; ++c)
                    block[size_t(c) * K + r] = W[size_t(r) * N + first + c];
            std::fill(block.begin() + size_t(width) * K, block.end(), 0);
            int32_t raw_meta[2], sizes[2];
            rsr_ternary_prep_nonsquare(block.data(), k_, K, k_, perm.data(), ends.data(),
                offsets.data(), rows.data(), signs.data(), raw_meta, sizes);
            // Upstream counting sort already emits ascending input indices within each group.
            std::copy(perm.begin(), perm.end(), perms.begin() + size_t(b) * K);
            const size_t base = groups.size();
            int start = 0;
            for (int g = 0; g < sizes[0]; ++g) {
                uint64_t pos = 0, neg = 0;
                for (int i = offsets[g]; i < offsets[g + 1]; ++i)
                    (signs[i] > 0 ? pos : neg) |= uint64_t{1} << rows[i];
                const int end = ends[g];
                if (pos || neg)
                    groups.push_back(uint64_t(start) | (uint64_t(end - start) << 16) |
                                     (pos << 32) | (neg << 48));
                start = end;
            }
            if (groups.size() > std::numeric_limits<int32_t>::max())
                throw std::overflow_error("RSR-core group offset exceeds int32");
            meta[2 * b] = static_cast<int32_t>(base);
            meta[2 * b + 1] = static_cast<int32_t>(groups.size() - base);
        }
        perms_ = perms;
        groups_ = groups;
        meta_ = meta;
    }

    void bind(const IO& io) override {
        const size_t inputs = size_t(io.M) * io.K;
        if (inputs) x_.assign(io.X, io.X + inputs);
        y_.resize(size_t(io.M) * pitch_);
    }

    void enqueue(IO& io) override {
        if (!io.M || !io.N) return;
        if (!io.K) {
            check_cuda(cudaMemset(y_.data().get(), 0, y_.size() * sizeof(float)), "zero RSR-core output");
            return;
        }
        // Upstream v2.0 processes one vector per launch and switches at k=4.
        const auto launch = k_ <= 4 ? launch_for_k<256> : launch_for_k<512>;
        for (int m = 0; m < io.M; ++m)
            launch(perms_.data().get(), groups_.data().get(), meta_.data().get(),
                   x_.data().get() + size_t(m) * io.K, y_.data().get() + size_t(m) * pitch_,
                   io.K, k_, blocks_);
        check_cuda(cudaGetLastError(), "launch RSR-core v2");
    }

    void finish(IO& io) override {
        if (!io.M || !io.N) return;
        const size_t width = size_t(io.N) * sizeof(float);
        check_cuda(cudaMemcpy2D(io.Y, width, y_.data().get(), pitch_ * sizeof(float),
                                width, io.M, cudaMemcpyDeviceToHost), "download RSR-core output");
    }

    size_t bytes() const override {
        return perms_.size() * sizeof(uint16_t) + groups_.size() * sizeof(uint64_t) +
               meta_.size() * sizeof(int32_t);
    }
};

SPR_REGISTER_KERNEL("rsrcore.ternary_v2_0.cuda", RSRCoreV2);

} // namespace
} // namespace spr
