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

    const bool prefer_split = M > 0 && M <= 32 &&
                              !(M > 8 && p >= 0.89) && !(M > 16 && p >= 0.78);
    const auto kernel = prefer_split ? GpuSprVariant::v12 : GpuSprVariant::v9;
    int preferred_k = 1;
    if (prefer_split) {
        preferred_k = 4;
        if (M <= 4 && p < 0.85 &&
            (N >= 3072 || (M == 2 && N >= 2304 && K >= 1536))) {
            preferred_k = N % 32 == 0 ? 32 : 24;
        } else if (K >= 1536 && N >= 768 && (N >= 1536 || (M <= 4 && p < 0.75))) {
            preferred_k = N >= 1536 && N < 3072 ? 6 : 5;
        }
    } else if (M > 32 && p < 0.92) {
        if (K < 1536)
            preferred_k = M <= 96 || N < 1536 ? 3 : 4;
        else if (N < 1536)
            preferred_k = N < 768 || M <= 96 || p >= 0.75 ? 3 : 5;
        else
            preferred_k = 6;
    }
    const int k = min_k > preferred_k ? min_k : preferred_k;
    if (k <= 16) return GpuSprChoice{kernel, k};
    if (k <= 24) return GpuSprChoice{kernel, 24};
    if (k <= 32) return GpuSprChoice{kernel, 32};
    if (k <= 48) return GpuSprChoice{kernel, 48};
    return GpuSprChoice{kernel, 64};
}

} // namespace spr
