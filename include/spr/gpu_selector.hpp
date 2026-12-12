#pragma once

#include <cstdint>
#include <optional>

namespace spr {

enum class GpuSprVariant { v9, v11, v12, v13 };

constexpr const char* gpu_spr_kernel_name(GpuSprVariant kernel) {
    switch (kernel) {
        case GpuSprVariant::v9:  return "spr.v9.cuda";
        case GpuSprVariant::v11: return "spr.v11.cuda";
        case GpuSprVariant::v12: return "spr.v12.cuda";
        case GpuSprVariant::v13: return "spr.v13.cuda";
    }
    return nullptr;
}

struct GpuSprChoice {
    GpuSprVariant kernel;
    int k;
};

// X[M,K] * W[K,N]. p is the fraction of zero entries in W.
constexpr std::optional<GpuSprChoice> select_gpu_spr_incumbent(int M, int N, int K, double p) {
    if (M < 0 || M > 65535 * 128 || N < 0 || N > 65535 * 64 ||
        K < 0 || K > 65535 || !(p >= 0.0 && p <= 1.0))
        return std::nullopt;

    if (M > 0 && M <= 256 && K >= 512 && K <= 4096 && N >= 512 && N <= 6144) {
        if (p == 1.0)
            return GpuSprChoice{GpuSprVariant::v9, 16};
        if (M >= 17 && M <= 32 && p >= 0.765 && p < 0.78)
            return GpuSprChoice{GpuSprVariant::v9, 1};
        if (M >= 2 && M <= 8) {
            if (N * (1.0 - p) >= 4096)
                return GpuSprChoice{GpuSprVariant::v12, 32};
        }
        if (M >= 9 && M <= 32) {
            if (K * (1.0 - p) >= 2048) {
                if (p < 0.3)
                    return GpuSprChoice{GpuSprVariant::v12, 5};
            }
        }
        if (M >= 33 && M <= 96) {
            if (N * (1.0 - p) < 1024) {
                if (p < 0.75) {
                    if (N < 1536)
                        return GpuSprChoice{GpuSprVariant::v9, 4};
                } else {
                    if (N * (1.0 - p) < 512) {
                        return GpuSprChoice{GpuSprVariant::v9, 1};
                    } else {
                        return GpuSprChoice{GpuSprVariant::v9, 3};
                    }
                }
            } else {
                if (K * (1.0 - p) < 512) {
                    return GpuSprChoice{GpuSprVariant::v9, 3};
                } else {
                    return GpuSprChoice{GpuSprVariant::v9, 4};
                }
            }
        }
        if (M >= 97) {
            if (K < 2560) {
                if (K * (1.0 - p) < 768) {
                    if (K >= 1536)
                        return GpuSprChoice{GpuSprVariant::v9, 4};
                } else {
                    return GpuSprChoice{GpuSprVariant::v9, 5};
                }
            } else {
                if (M >= 225) {
                    if (N < 1536)
                        return GpuSprChoice{GpuSprVariant::v9, 6};
                }
            }
        }
    }

    // Kernels support at most 65535 output blocks.
    const int min_k = (N + 65534) / 65535;
    // M = 1: v11. Wider blocks store fewer row ids but leave lanes idle on small slots, so the
    // width grows with the number of nonzero weights; dense weights (few, large slots) take one more.
    // Cold-L2 sweep on the RTX 5060 Ti: 9 shapes x 12 sparsities, checked on 3 held-out shapes.
    if (M == 1 && min_k <= 16) {
        const double nnz = double(K) * N * (1.0 - p);
        int k = 1;
        if (nnz > 2.6e6 && p < 0.75)
            k = (nnz > 9.4e6 ? 3 : 2) + (p <= 0.05 ? 1 : 0);
        return GpuSprChoice{GpuSprVariant::v11, k > min_k ? k : min_k};
    }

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
        if (M <= 96 && K >= 1280 && K <= 2048 && N >= 1536 && N <= 4096) {
            if (p >= 0.80 || (M <= 64 && N <= 2304 && p >= 0.68))
                preferred_k = 1;
            else if (N <= 1856)
                preferred_k = 5;
            else if (N <= 2304)
                preferred_k = M <= 64 ? 2 : 3;
            else
                preferred_k = M <= 64 ? 3 : 4;
        } else if (K < 1536)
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

// Width sweep on resident FP32 inputs: each v13 tile covers 128 rows of X.
// N times the tile count measures available output work before grouping columns by k.
constexpr int select_v13_width(int M, int N, double p) {
    const auto tile_columns = ((std::int64_t{M} + 127) / 128) * N;
    if (p == 0.0) return tile_columns <= 3072 ? 3 : 4;
    if (p < 0.75) {
        if (tile_columns <= 1536) return 1;
        if (tile_columns <= 3072) return 3;
        return tile_columns <= 24576 ? 2 : 3;
    }
    if (tile_columns <= 1536) return 2;
    if (p < 0.925) return tile_columns <= 3072 ? 3 : 4;
    return tile_columns <= 12288 ? 4 : 6;
}

// The sweep favored v13 above 32 batch rows and up to 96% zero weights.
constexpr std::optional<GpuSprChoice> select_gpu_spr(int M, int N, int K, double p) {
    const auto incumbent = select_gpu_spr_incumbent(M, N, K, p);
    if (incumbent && M > 32 && p <= 0.96 && K > 0 && N > 0) {
        const int k = select_v13_width(M, N, p);
        if (N <= 65535 * k)  // v13 supports at most 65535 weight blocks.
            return GpuSprChoice{GpuSprVariant::v13, k};
    }
    return incumbent;
}

} // namespace spr
