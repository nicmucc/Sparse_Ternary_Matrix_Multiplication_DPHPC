#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

#ifndef SPR_WIDTH
#define SPR_WIDTH 4
#endif

#ifndef SPR_FLIPPED
#define SPR_FLIPPED 0
#endif

constexpr int width = SPR_WIDTH;
constexpr bool flipped = SPR_FLIPPED;
static_assert(width >= 1 && width <= 16);

struct Slot {
    uint16_t len, positive, negative;
};

struct Block {
    size_t row, slot;
    int count, columns;
};

template <typename T> at::Tensor as_bytes(const std::vector<T>& data) {
    const int64_t bytes = data.size() * sizeof(T);
    auto tensor = at::empty({bytes}, at::TensorOptions().device(at::kCPU).dtype(at::kByte));
    if (bytes)
        std::memcpy(tensor.data_ptr(), data.data(), bytes);
    return tensor;
}

std::vector<at::Tensor> pack(const at::Tensor& weights) {
    TORCH_CHECK(weights.device().is_cpu() && weights.scalar_type() == at::kChar &&
                    weights.dim() == 2 && weights.is_contiguous(),
                "expected contiguous CPU int8[K,N]");

    const int64_t K = weights.size(0), N = weights.size(1);
    TORCH_CHECK(K > 0 && K <= 65535 && N > 0 && N <= 65535 * width, "unsupported weight shape");

    const int8_t* w = weights.data_ptr<int8_t>();

    struct KeyedRow {
        unsigned key;
        uint16_t row;
    };

    std::vector<KeyedRow> keyed;
    std::vector<Block> blocks;
    std::vector<Slot> slots;
    std::vector<uint16_t> rows;
    keyed.reserve(K);

    for (int col = 0; col < N; col += width) {
        Block block{rows.size(), slots.size(), 0, int(std::min<int64_t>(width, N - col))};
        keyed.clear();

        for (int r = 0; r < K; ++r) {
            unsigned key = 0;
            for (int j = block.columns - 1; j >= 0; --j) {
                const int v = w[r * N + col + j];
                TORCH_CHECK(v >= -1 && v <= 1, "non-ternary input to pack");
                key = key * 3 + (v == -1 ? 2 : v);
            }
            if (key)
                keyed.push_back({key, static_cast<uint16_t>(r)});
        }

        std::sort(keyed.begin(), keyed.end(),
                  [](const KeyedRow& a, const KeyedRow& b) { return a.key < b.key; });

        for (size_t i = 0; i < keyed.size();) {
            const size_t start = i;
            unsigned key = keyed[i].key;
            do {
                rows.push_back(keyed[i++].row);
            } while (i < keyed.size() && keyed[i].key == key);

            Slot slot{static_cast<uint16_t>(i - start), 0, 0};
            for (int j = 0; j < block.columns; ++j, key /= 3) {
                if (key % 3 == 1)
                    slot.positive |= 1u << j;
                if (key % 3 == 2)
                    slot.negative |= 1u << j;
            }
            slots.push_back(slot);
        }

        block.count = static_cast<int>(slots.size() - block.slot);
        blocks.push_back(block);
    }

    return {as_bytes(blocks), as_bytes(slots), as_bytes(rows)};
}

__global__ void spr_v8(const __half* x, __half* y, int M, float gamma, const Block* blocks,
                       const Slot* slots, const uint16_t* rows) {
    const size_t tile = flipped ? blockIdx.y : blockIdx.x;
    const size_t b = flipped ? blockIdx.x : blockIdx.y;
    const size_t m = tile * blockDim.x + threadIdx.x;
    if (m >= M)
        return;

    const Block block = blocks[b];
    float out[width] = {};
    size_t row = block.row;

    for (int d = 0; d < block.count; ++d) {
        const Slot slot = slots[block.slot + d];
        float sum = 0;
        for (int t = 0; t < slot.len; ++t)
            sum += __half2float(x[size_t(rows[row++]) * M + m]);

#pragma unroll
        for (int j = 0; j < width; ++j) {
            if (slot.positive & (1u << j))
                out[j] += sum;
            if (slot.negative & (1u << j))
                out[j] -= sum;
        }
    }

#pragma unroll
    for (int j = 0; j < width; ++j)
        if (j < block.columns)
            y[(b * width + j) * M + m] = __float2half_rn(gamma * out[j]);
}

__global__ void spr_decode(const __half* x, __half* y, const Block* blocks,
                           const Slot* slots, const uint16_t* rows, int n,
                           int end0, int end1, float g0, float g1, float g2) {
    const int lane = threadIdx.x % 32;
    const int b = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (b * width >= n)
        return;

    const Block block = blocks[b];
    size_t row = block.row;
    float out[width] = {};
    for (int d = 0; d < block.count; ++d) {
        const Slot slot = slots[block.slot + d];
        float partial = 0;
        for (int t = lane; t < slot.len; t += 32)
            partial += __half2float(x[rows[row + t]]);
        row += slot.len;
#pragma unroll
        for (int j = 0; j < width; ++j) {
            if (slot.positive & (1u << j))
                out[j] += partial;
            if (slot.negative & (1u << j))
                out[j] -= partial;
        }
    }
#pragma unroll
    for (int j = 0; j < width; ++j) {
        for (int offset = 16; offset; offset /= 2)
            out[j] += __shfl_down_sync(0xffffffff, out[j], offset);
        const int col = b * width + j;
        if (lane == 0 && col < n) {
            const float scale = col < end0 ? g0 : (col < end1 ? g1 : g2);
            y[col] = __float2half_rn(out[j] * scale);
        }
    }
}

at::Tensor decode(const at::Tensor& x, const at::Tensor& blocks, const at::Tensor& slots,
                  const at::Tensor& rows, int64_t n, int end0, int end1,
                  double g0, double g1, double g2) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() >= 1 &&
                    x.numel() == x.size(-1) && x.is_contiguous(),
                "expected one contiguous FP16 activation row");
    TORCH_CHECK(n > 0 && n <= 65535 * width && end0 > 0 && end0 <= end1 && end1 <= n,
                "invalid projection boundaries");
    for (const auto* buf : {&blocks, &slots, &rows})
        TORCH_CHECK(buf->device() == x.device() && buf->is_contiguous() &&
                        buf->scalar_type() == at::kByte, "invalid packed buffer");
    const int groups = (n + width - 1) / width;
    TORCH_CHECK(blocks.numel() == groups * sizeof(Block), "packed block count differs from N");
    c10::cuda::CUDAGuard guard(x.device());
    auto shape = x.sizes().vec();
    shape.back() = n;
    auto y = at::empty(shape, x.options());
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    spr_decode<<<(groups + 3) / 4, 128, 0, stream.stream()>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
        static_cast<const Block*>(blocks.data_ptr()), static_cast<const Slot*>(slots.data_ptr()),
        static_cast<const uint16_t*>(rows.data_ptr()), n, end0, end1, g0, g1, g2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

at::Tensor linear(const at::Tensor& x, const at::Tensor& blocks, const at::Tensor& slots,
                  const at::Tensor& rows, int64_t N, double gamma) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2,
                "expected CUDA half[M,K]");
    TORCH_CHECK(x.size(0) <= std::numeric_limits<int>::max() && N > 0 && N <= 65535 * width,
                "unsupported launch shape");
    for (const auto* buf : {&blocks, &slots, &rows})
        TORCH_CHECK(buf->device() == x.device() && buf->is_contiguous() &&
                        buf->scalar_type() == at::kByte,
                    "invalid packed buffer");
    TORCH_CHECK(blocks.numel() == ((N + width - 1) / width) * sizeof(Block),
                "packed block count differs from N");

    c10::cuda::CUDAGuard guard(x.device());
    const auto M = x.size(0);
    auto xt = x.t().contiguous();
    auto yt = at::empty({N, M}, x.options());

    if (M) {
        constexpr int threads = 128;
        const unsigned tiles = (M + threads - 1) / threads;
        const unsigned blocks_n = (N + width - 1) / width;
        TORCH_CHECK(!flipped || tiles <= 65535, "too many row tiles for flipped grid");
        const dim3 grid = flipped ? dim3(blocks_n, tiles) : dim3(tiles, blocks_n);
        auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

        spr_v8<<<grid, threads, 0, stream.stream()>>>(
            reinterpret_cast<const __half*>(xt.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(yt.data_ptr<at::Half>()), static_cast<int>(M), gamma,
            static_cast<const Block*>(blocks.data_ptr()),
            static_cast<const Slot*>(slots.data_ptr()),
            static_cast<const uint16_t*>(rows.data_ptr()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return yt.t().contiguous();
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack", &pack);
    m.def("linear", &linear);
    m.def("decode", &decode);
}
