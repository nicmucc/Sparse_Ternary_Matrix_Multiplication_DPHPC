// Focused, exact-output coverage for every supported SPR CUDA v8 width.
// Integer inputs keep every reference result exactly representable as float.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "spr/kernel.hpp"

namespace {

enum class Pattern { zero, positive, negative, alternating, random, empty_first };

const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::zero: return "zero";
        case Pattern::positive: return "positive";
        case Pattern::negative: return "negative";
        case Pattern::alternating: return "alternating";
        case Pattern::random: return "random";
        case Pattern::empty_first: return "empty_first";
    }
    return "unknown";
}

int cases = 0;

void check_case(spr::Kernel& kernel, int M, int K, int N, int k, Pattern pattern,
                unsigned seed) {
    spr::Params params;
    params.k = k;
    if (!kernel.supports(M, K, N, params))
        throw std::logic_error("test shape unexpectedly unsupported");

    std::mt19937 rng(seed);
    std::vector<int8_t> W(size_t(K) * N);
    for (int r = 0; r < K; ++r) {
        for (int n = 0; n < N; ++n) {
            int value = 0;
            switch (pattern) {
                case Pattern::zero: break;
                case Pattern::positive: value = 1; break;
                case Pattern::negative: value = -1; break;
                case Pattern::alternating: value = ((r + n) % 3) - 1; break;
                case Pattern::random:
                case Pattern::empty_first: value = int(rng() % 3) - 1; break;
            }
            if (pattern == Pattern::empty_first && n < k) value = 0;
            W[size_t(r) * N + n] = static_cast<int8_t>(value);
        }
    }
    kernel.prepare(W.data(), K, N, params);

    // Test two independent bindings and a repeated run for each binding.
    for (int binding = 0; binding < 2; ++binding) {
        std::vector<float> X(size_t(M) * K), Xcol(size_t(M) * K);
        std::vector<float> Y(size_t(M) * N, 987654.f);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < K; ++r) {
                const float value = float(int(rng() % 7) - 3);
                X[size_t(m) * K + r] = value;
                Xcol[size_t(r) * M + m] = value;
            }
        }
        spr::IO io{M, K, N, Xcol.data(), Y.data()};
        kernel.bind(io);
        for (int repeat = 0; repeat < 2; ++repeat) {
            std::fill(Y.begin(), Y.end(), 987654.f);
            kernel.run(io);
            kernel.finish(io);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    int64_t expected = 0;
                    for (int r = 0; r < K; ++r)
                        expected += int(X[size_t(m) * K + r]) *
                                    int(W[size_t(r) * N + n]);
                    const float got = Y[size_t(n) * M + m];
                    if (got != float(expected)) {
                        std::fprintf(stderr,
                            "FAIL M=%d K=%d N=%d k=%d pattern=%s seed=%u "
                            "binding=%d repeat=%d m=%d n=%d got=%g expected=%lld\n",
                            M, K, N, k, pattern_name(pattern), seed, binding, repeat,
                            m, n, double(got), static_cast<long long>(expected));
                        throw std::runtime_error("v8 output mismatch");
                    }
                }
            }
        }
    }
    ++cases;
}

void check_empty(spr::Kernel& kernel, int k) {
    spr::Params p;
    p.k = k;
    for (auto shape : {std::array<int, 3>{0, 7, k + 1},
                       std::array<int, 3>{7, 0, k + 1},
                       std::array<int, 3>{7, 7, 0}}) {
        const int M = shape[0], K = shape[1], N = shape[2];
        std::vector<int8_t> W(size_t(K) * N, 1);
        std::vector<float> X(size_t(M) * K, 2.f), Y(size_t(M) * N, 123.f);
        kernel.prepare(W.data(), K, N, p);
        spr::IO io{M, K, N, X.data(), Y.data()};
        kernel.bind(io);
        kernel.run(io);
        kernel.finish(io);
        if (K == 0 && std::any_of(Y.begin(), Y.end(), [](float v) { return v != 0.f; }))
            throw std::runtime_error("K=0 did not produce zero output");
        ++cases;
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool sanitizer_mode = false, wide = false;
        for (int arg = 1; arg < argc; ++arg) {
            const std::string flag = argv[arg];
            if (flag == "--sanitizer") sanitizer_mode = true;
            else if (flag == "--wide") wide = true;
            else throw std::invalid_argument(
                "usage: test_gpu_v8_correctness [--wide] [--sanitizer]");
        }
        const char* kernel_name = wide ? "spr.v8.wide.cuda" : "spr.v8.cuda";
        auto kernel = spr::make_kernel(kernel_name);
        if (kernel->layout() != spr::Layout::ColMajor)
            throw std::runtime_error("unexpected v8 layout");
        if (sanitizer_mode) {
            const std::vector<int> widths = wide ? std::vector<int>{16, 24, 32, 48, 64}
                                                 : std::vector<int>{1, 4, 8, 16};
            for (int k : widths) {
                for (Pattern pattern : {Pattern::zero, Pattern::random,
                                        Pattern::empty_first})
                    check_case(*kernel, 129, 73, 2 * k + 1, k, pattern,
                               40000u + unsigned(k * 10 + int(pattern)));
                check_case(*kernel, 1, 65535, k + 1, k, Pattern::negative,
                           41000u + unsigned(k));
            }
            std::printf("PASS %s sanitizer subset: %d exact-reference cases\n",
                        kernel_name, cases);
            return 0;
        }
        std::vector<int> widths;
        for (int k = 1; k <= 16; ++k) widths.push_back(k);
        if (wide) widths.insert(widths.end(), {24, 32, 48, 64});
        for (int k : widths) {
            spr::Params p;
            p.k = k;
            if (kernel->supports(1, 1, 1, spr::Params{0}) ||
                kernel->supports(1, 1, 1, spr::Params{17}) ||
                kernel->supports(1, 1, 1, spr::Params{33}) ||
                kernel->supports(1, 65536, 1, p) ||
                kernel->supports(1, 1, 65535 * k + 1, p))
                throw std::runtime_error("invalid shape accepted");

            for (int N : {1, std::max(1, k - 1), k, k + 1, 2 * k + 3}) {
                for (Pattern pattern : {Pattern::zero, Pattern::positive,
                                        Pattern::negative, Pattern::alternating,
                                        Pattern::random, Pattern::empty_first}) {
                    check_case(*kernel, 33, 47, N, k, pattern,
                               10000u + unsigned(k * 100 + N * 7 + int(pattern)));
                }
            }
            for (int M : {1, 31, 32, 33, 127, 128, 129, 257})
                check_case(*kernel, M, 29, k + 3, k, Pattern::random,
                           20000u + unsigned(k * 300 + M));
            check_empty(*kernel, k);
        }

        // One huge same-pattern slot checks uint16_t length and row IDs at their limit.
        std::vector<int> longest = {1, 3, 8, 16};
        if (wide) longest.insert(longest.end(), {24, 32, 48, 64});
        for (int k : longest) {
            for (Pattern pattern : {Pattern::positive, Pattern::negative,
                                    Pattern::empty_first})
                check_case(*kernel, 1, 65535, k + 1, k, pattern,
                           30000u + unsigned(k * 10 + int(pattern)));
        }
        // Full-output checks at production-scale M and the maximum grid.y.
        check_case(*kernel, 100000, 17, 5, 4, Pattern::random, 50004);
        check_case(*kernel, 100000, 17, 17, 16, Pattern::random, 50016);
        if (wide) {
            check_case(*kernel, 100000, 17, 33, 32, Pattern::random, 50032);
            check_case(*kernel, 1, 1, 65535 * 32, 32, Pattern::alternating, 50655);
        } else {
            check_case(*kernel, 1, 1, 65535 * 16, 16, Pattern::alternating, 50655);
        }

        std::printf("PASS %s: %d exact-reference cases, k=1..16%s, "
                    "two bindings and two runs per case\n",
                    kernel_name, cases, wide ? ",24,32,48,64" : "");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL v8 exact-output test: %s\n", e.what());
        return 1;
    }
}
