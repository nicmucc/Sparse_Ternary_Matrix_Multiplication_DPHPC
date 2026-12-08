// PyTorch tensor adapter for the same paired-pattern v9 used by the CUDA harness.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cstring>

#include "spr/v9.cuh"
#include "spr/v11.cuh"

namespace {
constexpr int width = 4;
// The GPU dispatcher selects v11 with k=1 for every one-row BitNet projection.
constexpr int gemv_width = 1;
using Block = spr::v9::BlockMetadata;
using Slot = spr::v9::Slot<uint32_t>;

template<class T>
at::Tensor to_bytes(const std::vector<T>& v) {
    auto bytes = at::empty({int64_t(v.size() * sizeof(T))}, at::kByte);
    if (bytes.numel()) std::memcpy(bytes.data_ptr(), v.data(), bytes.numel());
    return bytes;
}

std::vector<at::Tensor> pack(const at::Tensor& w, bool hybrid) {
    TORCH_CHECK(w.device().is_cpu() && w.scalar_type() == at::kChar &&
                w.dim() == 2 && w.is_contiguous(), "expected CPU contiguous int8[K,N]");
    const int64_t K = w.size(0), N = w.size(1);
    TORCH_CHECK(K > 0 && K <= 65535 && N > 0 && N <= 65535 * width, "unsupported v9 shape");
    std::vector<Block> blocks;
    std::vector<Slot> slots;
    std::vector<uint16_t> rows;
    spr::v9::pack<uint64_t>(w.data_ptr<int8_t>(), K, N, width, blocks, slots, rows);
    std::vector<at::Tensor> buffers{to_bytes(blocks), to_bytes(slots), to_bytes(rows)};
    if (hybrid) {
        blocks.clear();
        slots.clear();
        rows.clear();
        spr::v9::pack<uint64_t>(w.data_ptr<int8_t>(), K, N, gemv_width, blocks, slots, rows);
        // v9 stores P's rows immediately before -P's. v11 reads the two
        // orientations as separate signed slots over the same row array.
        std::vector<spr::v11::BlockMetadata> vm_blocks;
        std::vector<spr::v11::Slot> vm_slots;
        for (const auto& b : blocks) {
            const size_t start = vm_slots.size();
            for (int d = 0; d < b.num_slots; ++d) {
                const auto& s = slots[b.slot + d];
                const auto pos = static_cast<uint16_t>(s.pos_mask);
                const auto neg = static_cast<uint16_t>(s.neg_mask);
                vm_slots.push_back({s.len, pos, neg});
                if (s.opposite_len) vm_slots.push_back({s.opposite_len, neg, pos});
            }
            vm_blocks.push_back({b.row, start, static_cast<int>(vm_slots.size() - start), b.width});
        }
        buffers.push_back(to_bytes(vm_blocks));
        buffers.push_back(to_bytes(vm_slots));
        buffers.push_back(to_bytes(rows));
    }
    return buffers;
}

template<class Input, class Accum>
void launch(const at::Tensor& x, at::Tensor& y, const at::Tensor& blocks,
            const at::Tensor& slots, const at::Tensor& rows) {
    const int M = x.size(1);
    const dim3 grid(blocks.numel() / sizeof(Block), (M + 127) / 128);
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    spr::v9::spr_v9_kernel<width><<<grid, 128, 0, stream.stream()>>>(
        x.data_ptr<Input>(), y.data_ptr<Accum>(), M,
        static_cast<const Block*>(blocks.const_data_ptr()),
        static_cast<const Slot*>(slots.const_data_ptr()),
        static_cast<const uint16_t*>(rows.const_data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor linear(const at::Tensor& x, const at::Tensor& blocks, const at::Tensor& slots,
                  const at::Tensor& rows, int64_t K, int64_t N) {
    TORCH_CHECK(x.is_cuda() && x.dim() >= 1 && x.size(-1) == K && K > 0 && K <= 65535 &&
                N > 0 && N <= 65535 * width, "invalid v9 input or projection shape");
    for (const auto* metadata : {&blocks, &slots, &rows})
        TORCH_CHECK(metadata->device() == x.device() && metadata->scalar_type() == at::kByte &&
                    metadata->is_contiguous(), "invalid packed v9 metadata");
    TORCH_CHECK(blocks.numel() == ((N + width - 1) / width) * sizeof(Block),
                "invalid v9 block count");
    const auto M = x.numel() / K;
    TORCH_CHECK(M <= 65535 * 128, "too many token rows for v9");
    const bool integer = x.scalar_type() == at::kChar;
    TORCH_CHECK(integer || x.scalar_type() == at::kFloat, "expected int8 or float32 activations");
    c10::cuda::CUDAGuard guard(x.device());
    auto xt = x.reshape({M, K}).t().contiguous();
    auto yt = at::empty({N, M}, x.options().dtype(integer ? at::kInt : at::kFloat));
    if (M) {
        if (integer) launch<int8_t, int32_t>(xt, yt, blocks, slots, rows);
        else launch<float, float>(xt, yt, blocks, slots, rows);
    }
    auto shape = x.sizes().vec();
    shape.back() = N;
    return yt.t().contiguous().view(shape);
}
at::Tensor gemv(const at::Tensor& x, const at::Tensor& blocks, const at::Tensor& slots,
                const at::Tensor& rows, int64_t K, int64_t N) {
    TORCH_CHECK(x.is_cuda() && x.dim() >= 1 && K > 0 && K <= 65535 &&
                x.size(-1) == K && x.numel() == K && N > 0 && N <= 65535 * gemv_width,
                "v11 requires one token row");
    for (const auto* buf : {&blocks, &slots, &rows})
        TORCH_CHECK(buf->device() == x.device() && buf->scalar_type() == at::kByte &&
                    buf->is_contiguous(), "invalid packed v11 metadata");
    const int groups = (N + gemv_width - 1) / gemv_width;
    TORCH_CHECK(blocks.numel() == groups * sizeof(spr::v11::BlockMetadata),
                "invalid v11 block count");
    const bool integer = x.scalar_type() == at::kChar;
    TORCH_CHECK(integer || x.scalar_type() == at::kFloat, "expected int8 or float32 activations");
    c10::cuda::CUDAGuard guard(x.device());
    auto input = x.contiguous();
    auto shape = x.sizes().vec();
    shape.back() = N;
    auto out = at::empty(shape, x.options().dtype(integer ? at::kInt : at::kFloat));
    const auto* b = static_cast<const spr::v11::BlockMetadata*>(blocks.const_data_ptr());
    const auto* s = static_cast<const spr::v11::Slot*>(slots.const_data_ptr());
    const auto* r = static_cast<const uint16_t*>(rows.const_data_ptr());
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
    constexpr int threads = 128;
    const int grid = (groups + threads / 32 - 1) / (threads / 32);
    if (integer)
        spr::v11::spr_v11_kernel<gemv_width><<<grid, threads, 0, stream>>>(
            input.data_ptr<int8_t>(), out.data_ptr<int32_t>(), groups, b, s, r);
    else
        spr::v11::spr_v11_kernel<gemv_width><<<grid, threads, 0, stream>>>(
            input.data_ptr<float>(), out.data_ptr<float>(), groups, b, s, r);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack", &pack, pybind11::arg("w"), pybind11::arg("hybrid") = false);
    m.def("gemv", &gemv);
    m.def("linear", &linear);
}
