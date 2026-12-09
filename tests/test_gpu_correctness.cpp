// Additional CUDA edge cases for every registered GPU kernel.
// Built alongside the common correctness suite by make build-gpu.
// Run both suites with make test-gpu; TEST_ARGS supplies kernel-name substrings.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

#include "spr/gpu_selector.hpp"
#include "spr/kernel.hpp"

namespace {

void check_gpu_selector() {
    using spr::GpuSprVariant;
    using spr::select_gpu_spr;

    constexpr auto wide = select_gpu_spr(2, 65536, 17, 0.99);
    static_assert(wide.has_value() && wide->k >= 2);
    static_assert(!select_gpu_spr(2, 17, 65536, 0.99));
    static_assert(!select_gpu_spr(1, 65535 * 64 + 1, 1, 0.5));
    static_assert(!select_gpu_spr(65535 * 128 + 1, 1, 1, 0.5));
    static_assert(!select_gpu_spr(1, 1, 1, -0.01));
    static_assert(!select_gpu_spr(1, 1, 1, 1.01));

    static_assert(select_gpu_spr(32, 4096, 1024, 0.5)->kernel != GpuSprVariant::v13);
    constexpr auto moderate = select_gpu_spr(33, 713, 127, 0.5);
    static_assert(moderate->kernel == GpuSprVariant::v13 && moderate->k == 1);
    constexpr auto sparse = select_gpu_spr(4096, 14336, 4096, 0.96);
    static_assert(sparse->kernel == GpuSprVariant::v13 && sparse->k == 6);
    static_assert(select_gpu_spr(4096, 14336, 4096, 0.96001)->kernel == GpuSprVariant::v9);
    static_assert(select_gpu_spr(33, 713, 127, 0.0)->k == 3);
    static_assert(select_gpu_spr(33, 713, 127, 0.75)->k == 2);
    static_assert(select_gpu_spr(33, 65535 * 3 + 1, 127, 0.5)->kernel != GpuSprVariant::v13);
    static_assert(select_gpu_spr(128, 2560, 1024, 0.50)->k == 3);
    static_assert(select_gpu_spr(129, 2560, 1024, 0.50)->k == 2);
    static_assert(select_gpu_spr(4096, 14336, 4096, 0.50)->k == 3);
    static_assert(select_gpu_spr(512, 4096, 4096, 0.9249)->k == 4);
    static_assert(select_gpu_spr(512, 4096, 4096, 0.925)->k == 6);
    struct Case { int M, N, K; double p; };
    const Case cases[] = {
        {1, 4096, 1024, 0.53}, {2, 1024, 4096, 0.99},
        {31, 713, 127, 0.0}, {32, 713, 127, 0.99}, {33, 127, 713, 1.0},
        {2, 65536, 17, 0.99}, {1, 65535 * 16 + 1, 17, 0.5},
        {65535 * 128, 65535 * 64, 65535, 0.5}, {0, 0, 0, 0.0}
    };
    for (const auto& c : cases) {
        const auto choice = select_gpu_spr(c.M, c.N, c.K, c.p);
        if (!choice || (choice->kernel == GpuSprVariant::v11 && c.M != 1))
            throw std::runtime_error("selector failed batch eligibility for M=" +
                                     std::to_string(c.M));
        auto kernel = spr::make_kernel(spr::gpu_spr_kernel_name(choice->kernel));
        spr::Params params;
        params.k = choice->k;
        if (!kernel->supports(c.M, c.K, c.N, params))
            throw std::runtime_error(kernel->name() + " rejected selected width " +
                                     std::to_string(choice->k));
        if (c.N == 65536 && (choice->kernel != wide->kernel || choice->k != wide->k))
            throw std::runtime_error("runtime and constexpr selector results differ");
    }
}

// Nonzeros only in a later K tile expose tile-relative gather errors. Odd pair
// counts and short signed tails exercise the boundaries of the short4 loads.
void check_tcsc_tails(spr::Kernel& kernel) {
    constexpr int N = 9;
    const int positives[N] = {1, 0, 3, 1, 5, 2, 35, 1, 0};
    const int negatives[N] = {0, 1, 1, 3, 2, 5, 32, 70, 0};
    for (int K : {1024, 3072}) {
        const int base = K == 1024 ? 256 : 512;
        std::vector<int8_t> W(K * N, 0);
        for (int c = 0; c < N; ++c) {
            for (int i = 0; i < positives[c]; ++i) W[(base + i) * N + c] = 1;
            for (int i = 0; i < negatives[c]; ++i) W[(base + 80 + i) * N + c] = -1;
        }
        kernel.prepare(W.data(), K, N, {});
        for (int M : {1, 2, 3, 4, 8}) {
            std::vector<float> X(M * K), Y(M * N), expected(M * N);
            for (int m = 0; m < M; ++m)
                for (int j = 0; j < K; ++j) X[m * K + j] = float((m + 1) * (j + 1));
            spr::reference_gemm(X.data(), W.data(), expected.data(), M, K, N);
            spr::IO io{M, K, N, X.data(), Y.data()};
            kernel.bind(io);
            kernel.run(io);
            kernel.finish(io);
            if (Y != expected) throw std::runtime_error("TCSC signed tail mismatch for M=" +
                std::to_string(M) + ", K=" + std::to_string(K));
        }
    }
}

void check_v9_pairs(spr::Kernel& kernel) {
    constexpr int M = 129, K = 6;
    for (int k : {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64}) {
        const int N = 2 * k + 1;
        std::vector<int8_t> W(K * N, 0);
        // First block: two P rows, one -P, and two rows of a lone negative pattern.
        for (int r = 0; r < 3; ++r) {
            W[r * N] = r < 2 ? 1 : -1;
            W[r * N + k - 1] = -W[r * N];
        }
        W[3 * N + 1] = W[4 * N + 1] = -1;
        // Empty middle block. The one-column tail has both orientations.
        W[N - 1] = W[5 * N + N - 1] = -1;
        W[2 * N + N - 1] = 1;
        spr::Params params;
        params.k = k;
        kernel.prepare(W.data(), K, N, params);
        // Eight participating rows across blocks, four scatter adds and two pair differences.
        if (kernel.adds_per_row() != 14)
            throw std::runtime_error("v9 opposite-pair operation count mismatch");

        std::vector<float> X(K * M), Y(N * M, 123.f);
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < K; ++r)
                X[r * M + m] = m < K ? float(r == m) : float((m + 3 * r) % 11 - 5);
        spr::IO io{M, K, N, X.data(), Y.data()};
        kernel.bind(io);
        kernel.run(io);
        kernel.finish(io);
        for (int n = 0; n < N; ++n) {
            for (int m = 0; m < M; ++m) {
                int expected = 0;
                for (int r = 0; r < K; ++r)
                    expected += int(X[r * M + m]) * W[r * N + n];
                if (Y[n * M + m] != expected)
                    throw std::runtime_error("v9 opposite-pair output mismatch at width " +
                                             std::to_string(k));
            }
        }
    }

    // At the 16-bit length limit, first test a lone -P, then an asymmetric pair.
    constexpr int max_k_rows = 65535;
    std::vector<int8_t> W(max_k_rows, -1);
    std::vector<float> X(max_k_rows, 1.f);
    float y;
    spr::IO io{1, max_k_rows, 1, X.data(), &y};
    spr::Params params;
    params.k = 1;
    for (int positives : {0, 1}) {
        if (positives) W.back() = 1;
        kernel.prepare(W.data(), max_k_rows, 1, params);
        kernel.bind(io);
        kernel.run(io);
        kernel.finish(io);
        if (y != 2 * positives - max_k_rows ||
            kernel.adds_per_row() != max_k_rows + 1 + positives)
            throw std::runtime_error("v9 maximum-length pair mismatch");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        int selected = 0;
        if (argc == 1 || std::find(argv + 1, argv + argc, std::string("auto")) != argv + argc) {
            check_gpu_selector();
            ++selected;
            std::puts("PASS auto: GPU SPR selector eligibility and constexpr agreement");
        }
        for (const auto& name : spr::kernel_names()) {
            bool matches = argc == 1;
            for (int arg = 1; arg < argc; ++arg)
                matches = matches || name.find(argv[arg]) != std::string::npos;
            if (!matches) continue;
            ++selected;
            auto kernel = spr::make_kernel(name);
            if (name == "tcsc.merged.cuda") {
                check_tcsc_tails(*kernel);
                std::puts("PASS tcsc.merged.cuda: later-tile gathers and signed tails for GEMV and SpMM");
            }
            if (name == "spr.v9.cuda") {
                check_v9_pairs(*kernel);
                std::puts("PASS spr.v9.cuda: opposite-pattern output and operation counts");
            }
            std::mt19937 rng(42);
            struct Shape { int M, K, N; };
            const Shape shapes[] = {
                {1, 7, 3}, {2, 3, 7}, {35, 129, 65}, {4, 1024, 257},
                {129, 17, 19}, {2, 0, 7}, {0, 7, 5}, {2, 7, 0}, {1, 65535, 3}
            };
            int cases = 0;
            for (const auto shape : shapes) {
                const int M = shape.M, K = shape.K, N = shape.N;
                for (int k : {1, 2, 3, 8, 16}) {
                    for (int pattern = 0; pattern < 3; ++pattern) {
                        spr::Params params;
                        params.k = k;
                        if (!kernel->supports(M, K, N, params)) continue;
                        std::vector<int8_t> W(static_cast<size_t>(K) * N);
                        for (auto& w : W)
                            w = pattern == 0 ? 0 : static_cast<int>(rng() % 3) - 1;
                        // Empty first block followed by nonempty blocks.
                        if (pattern == 2)
                            for (int r = 0; r < K; ++r)
                                for (int c = 0; c < std::min(k, N); ++c)
                                    W[static_cast<size_t>(r) * N + c] = 0;

                        kernel->prepare(W.data(), K, N, params);
                        std::vector<float> X(static_cast<size_t>(M) * K);
                        std::vector<float> Y(static_cast<size_t>(M) * N);
                        std::vector<double> reference(Y.size());

                        for (int binding = 0; binding < 2; ++binding) {
                            for (auto& x : X)
                                x = (static_cast<int>(rng() % 2001) - 1000) / 1000.f;
                            std::fill(reference.begin(), reference.end(), 0.0);
                            for (int m = 0; m < M; ++m)
                                for (int r = 0; r < K; ++r)
                                    for (int n = 0; n < N; ++n)
                                        reference[static_cast<size_t>(m) * N + n] +=
                                            static_cast<double>(X[static_cast<size_t>(m) * K + r]) *
                                            W[static_cast<size_t>(r) * N + n];

                            // Hand X to the kernel in its layout(), like spr::Bound does.
                            const bool col_major = kernel->layout() == spr::Layout::ColMajor;
                            std::vector<float> X_kernel(X);
                            if (col_major)
                                for (int m = 0; m < M; ++m)
                                    for (int r = 0; r < K; ++r)
                                        X_kernel[static_cast<size_t>(r) * M + m] =
                                            X[static_cast<size_t>(m) * K + r];
                            spr::IO io{M, K, N, X_kernel.data(), Y.data()};
                            kernel->bind(io);
                            for (int repeat = 0; repeat < 3; ++repeat) {
                                std::fill(Y.begin(), Y.end(), 123.f);
                                kernel->run(io);
                                kernel->finish(io);
                                const double tolerance = 2e-3 * std::sqrt(std::max(1, K));
                                for (size_t i = 0; i < Y.size(); ++i) {
                                    // reference is row-major: i = m * N + n
                                    const size_t m = N ? i / N : 0, n = N ? i % N : 0;
                                    const size_t y_index = col_major ? n * M + m : i;
                                    if (!std::isfinite(Y[y_index]) ||
                                        std::abs(Y[y_index] - reference[i]) > tolerance) {
                                        std::fprintf(stderr,
                                            "FAIL %s M=%d K=%d N=%d k=%d pattern=%d "
                                            "binding=%d repeat=%d index=%zu: got %.9g expected %.9g\n",
                                            name.c_str(), M, K, N, k, pattern, binding, repeat,
                                            i, static_cast<double>(Y[y_index]), reference[i]);
                                        return 1;
                                    }
                                }
                            }
                        }
                        ++cases;
                    }
                }
            }
            std::printf("PASS %s: %d cases against double-precision reference, "
                        "each with two bindings and three runs per binding.\n", name.c_str(), cases);
        }
        if (!selected) {
            std::fprintf(stderr, "ERROR: no GPU kernels matched the filters\n");
            return 1;
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
}
