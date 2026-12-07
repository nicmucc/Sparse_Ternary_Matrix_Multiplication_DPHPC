#pragma once

#include <optional>

namespace spr {

enum class GpuSprVariant { v9, v11, v12 };

struct GpuSprChoice {
    GpuSprVariant kernel;
    int k;
};

// X[M,K] * W[K,N]. p is the fraction of zero entries in W.
constexpr std::optional<GpuSprChoice> select_gpu_spr(int M, int N, int K, double p) {
    if (M < 0 || M > 65535 * 128 || N < 0 || N > 65535 * 64 ||
        K < 0 || K > 65535 || !(p >= 0.0 && p <= 1.0))
        return std::nullopt;

    // Kernels support at most 65535 output blocks.
    const int min_k = (N + 65534) / 65535;
    if (M == 1 && min_k <= 16)
        return GpuSprChoice{GpuSprVariant::v11, min_k > 0 ? min_k : 1};

    const bool prefer_split = M > 0 && M <= 32 && !(M == 32 && p >= 0.95);
    const auto kernel = prefer_split ? GpuSprVariant::v12 : GpuSprVariant::v9;
    const int preferred_k = prefer_split ? 4 : (p >= 0.95 ? 1 : 6);
    const int k = min_k > preferred_k ? min_k : preferred_k;
    if (k <= 16) return GpuSprChoice{kernel, k};
    if (k <= 24) return GpuSprChoice{kernel, 24};
    if (k <= 32) return GpuSprChoice{kernel, 32};
    if (k <= 48) return GpuSprChoice{kernel, 48};
    return GpuSprChoice{kernel, 64};
}

} // namespace spr
