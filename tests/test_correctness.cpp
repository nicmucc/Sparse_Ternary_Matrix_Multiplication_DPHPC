// Correctness test for EVERY registered kernel against the double-precision reference.
//
//   make test   (= build/release/test_correctness)   # all kernels
//   build/release/test_correctness ssr. rsr.        # only kernels whose name contains one of the arguments
//
// Each kernel is run on every (shape, sparsity, k) it supports(); shapes it does not support
// (unrolling / grouping / GEMV restrictions) are skipped. Shapes include ragged sizes and
// edge sparsities (0 % and 100 %) -- that's where bugs hide.
#include <cstdio>
#include <map>
#include <utility>

#include "spr/harness.hpp"

using namespace spr;

// Small exact examples exercise the sparse tree (shifting / merging) and scratch reset, for every spr.* kernel.
static std::pair<int, int> check_spr_examples(Kernel& kern) {
    struct Example { const char* name; Problem problem; };
    std::vector<Example> examples = {
        {"binary example", {1, 6, 3,
            {2, 4, 6, 8, 10, 12},
            {0,0,0, 0,0,1, 1,0,0, 1,0,1, 1,0,1, 1,1,0},
            {36, 12, 22}, 1}},
        {"ternary siblings", {2, 7, 3,
            {2,4,6,8,10,12,14, -1,2,-3,4,-5,6,-7},
            {0,0,0, 1,0,0, 1,0,1, 1,0,-1, 1,-1,0, 1,-1,0, -1,0,0},
            {26,-22,-2, 11,-1,-7}, 2}},
        {"empty block and ragged tail", {2, 3, 7,
            {2,-3,5, -1,4,7},
            {1,0,-1,0,0,0,-1, 0,1,1,0,0,0,1, -1,0,0,0,0,0,1},
            {-3,-3,-5,0,0,0,0, -8,4,5,0,0,0,12}, 2}},
        {"all zero", {2, 2, 3,
            {2,-3,4,5}, {0,0,0,0,0,0}, {0,0,0,0,0,0}, 2}},
    };

    // Exercise all 16 digits of the largest supported block, plus a short tail.
    const Problem& ternary = examples[1].problem;
    Problem wide = ternary;
    wide.N = 17;
    wide.W.resize((size_t)wide.K * wide.N);
    wide.Yref.resize((size_t)wide.M * wide.N);
    for (int r = 0; r < wide.K; ++r)
        for (int c = 0; c < wide.N; ++c)
            wide.W[(size_t)r * wide.N + c] = ternary.W[r * 3 + c % 3];
    for (int m = 0; m < wide.M; ++m)
        for (int c = 0; c < wide.N; ++c)
            wide.Yref[(size_t)m * wide.N + c] = ternary.Yref[m * 3 + c % 3];
    examples.push_back({"wide patterns", std::move(wide)});

    int pass = 0, fail = 0;
    for (const auto& example : examples) {
        const Problem& P = example.problem;
        for (int k : {1, 2, 3, 16}) {
            Params p; p.k = k;
            if (!kern.supports(P.M, P.K, P.N, p)) continue;
            kern.prepare(P.W.data(), P.K, P.N, p);
            Bound b(&kern, P);
            bool ok = true;
            for (int repeat = 0; repeat < 2; ++repeat) {
                std::fill(b.Y.p, b.Y.p + b.Y.n, 123.f);
                b.run();
                kern.finish(b.io);
                // Y is in the kernel's layout(); Yref is row-major
                const bool row = kern.layout() == Layout::RowMajor;
                for (int m = 0; m < P.M; ++m)
                    for (int n = 0; n < P.N; ++n)
                        if (b.Y.p[row ? (size_t)m * P.N + n : (size_t)n * P.M + m] != P.Yref[(size_t)m * P.N + n]) ok = false;
            }
            // For the user's example: 4 patterns, 5 offsets, 5 rowids,
            // and 11 additions (5 segment + 4 output + 2 merge). Format-specific: spr.naive only.
            if (kern.name() == "spr.naive" && std::string(example.name) == "binary example" && k == 3) {
                ok = ok && kern.bytes() == 4 * sizeof(uint32_t) + 12 * sizeof(int);
                ok = ok && kern.adds_per_row() == 11;
            }
            if (ok) ++pass;
            else {
                ++fail;
                std::printf("    wrong: %s k=%d\n", example.name, k);
            }
        }
    }
    return {pass, fail};
}

// Parallel groups must start their cursors independently, even after empty groups.
// Fixed kc/g variants force multiple chunks and groups on these ragged shapes.
static std::pair<int, int> check_spr_parallel_groups(Kernel& kern) {
    std::vector<Problem> problems;
    for (int kind = 0; kind < 3; ++kind) {
        Problem P = make_problem(35, 1100, 65, kind == 2 ? 1.0 : 0.5, 8123);
        if (kind == 1) {
            // At k=3, this empties the first group of both fixed G=4 and G=8
            // variants. Later groups must still start at the correct cursors.
            for (int r = 0; r < P.K; ++r)
                std::fill_n(P.W.data() + (size_t)r * P.N, 24, int8_t{0});
            reference_gemm(P.X.data(), P.W.data(), P.Yref.data(), P.M, P.K, P.N);
        }
        problems.push_back(std::move(P));
    }
    if (kern.name().rfind("spr.v6.", 0) == 0 || kern.name().rfind("spr.v7.", 0) == 0 ||
        kern.name().rfind("spr.v8.", 0) == 0) {
        // Several full tiles, a partial tile, and a single group: parallel work
        // must also be available along M. The final case exercises both axes.
        for (auto [M, N] : {std::pair{67, 3}, std::pair{96, 3}, std::pair{67, 65}})
            problems.push_back(make_problem(M, 529, N, 0.5, 9123));
    }
    if (kern.name().rfind("spr.v7.", 0) == 0 || kern.name().rfind("spr.v8.", 0) == 0) {
        // Enough full tiles for all 14 workers plus a partial final tile.
        problems.push_back(make_problem(515, 129, 17, 0.5, 9124));
    }
    int pass = 0, fail = 0;
    const int saved_threads = omp_get_max_threads();
    for (int threads : {1, 2, 4, 10, 14}) {
        set_threads(threads);
        for (const auto& P : problems) {
            for (int k : {2, 3, 8}) {
                Params p; p.k = k; p.threads = threads;
                if (!kern.supports(P.M, P.K, P.N, p)) continue;
                kern.prepare(P.W.data(), P.K, P.N, p);
                Bound b(&kern, P);
                bool ok = true;
                // Repeated inference must reset scratch and all seven cursors.
                for (int repeat = 0; repeat < 3; ++repeat)
                    ok = b.verify(P) <= tolerance(P.K) && ok;
                if (ok) ++pass;
                else {
                    ++fail;
                    std::printf("    wrong %s groups: threads=%d k=%d\n", kern.name().c_str(), threads, k);
                }
            }
        }
    }
    set_threads(saved_threads);
    return {pass, fail};
}

// Interleaved bindings and thread changes must refresh the rectangle plan.
// Sentinel outputs also catch unwritten all-zero groups and tails.
static std::pair<int, int> check_spr_rectangles(Kernel& kern) {
    const int saved_threads = omp_get_max_threads();
    int pass = 0, fail = 0;
    for (const char* pattern : {"iid", "column_clustered", "all_zero"}) {
        const bool zeros = std::string(pattern) == "all_zero";
        std::vector<Problem> problems;
        for (int M : {1, 35, 99, 515})
            problems.push_back(make_problem(M, 129, 193, zeros ? 1.0 : 0.75, 10124,
                                            -1, zeros ? "iid" : pattern));

        Params p; p.k = 3;
        kern.prepare(problems.front().W.data(), 129, 193, p);
        IO empty{0, 129, 193, nullptr, nullptr};
        kern.run(empty); // Empty inference must also work without bind().
        set_threads(1);
        std::vector<std::unique_ptr<Bound>> bindings;
        for (const auto& P : problems) bindings.push_back(std::make_unique<Bound>(&kern, P));
        for (size_t i = 0; i < problems.size(); ++i) {
            const auto& P = problems[i];
            auto& b = *bindings[i];
            for (int threads : {1, 2, 4, 6, 8, 10, 12, 14}) {
                set_threads(threads);
                bool ok = true;
                for (int repeat = 0; repeat < 2; ++repeat) {
                    std::fill_n(b.Y.p, b.Y.n, 123.f);
                    b.run();
                    kern.finish(b.io);
                    for (int m = 0; m < P.M; ++m)
                        for (int n = 0; n < P.N; ++n)
                            if (!(std::fabs(b.Y.p[(size_t)n * P.M + m] -
                                            P.Yref[(size_t)m * P.N + n]) <= tolerance(P.K))) ok = false;
                }
                if (ok) ++pass;
                else {
                    ++fail;
                    std::printf("    wrong rectangles: %s M=%d threads=%d\n", pattern, P.M, threads);
                }
            }
        }
    }
    set_threads(saved_threads);
    return {pass, fail};
}

int main(int argc, char** argv) {
    std::vector<std::string> filters(argv + 1, argv + argc);
    auto selected = [&](const std::string& name) {
        if (filters.empty()) return true;
        for (auto& f : filters) if (name.find(f) != std::string::npos) return true;
        return false;
    };

    const int SEED = 1234;
    const int THREADS = 4;
    struct Shape { int M, K, N; };
    const Shape shapes[] = {{1, 256, 128}, {5, 100, 37}, {16, 256, 128}, {64, 1024, 512}, {64, 2050, 264}, {128, 512, 256}};
    const double sparsities[] = {0.0, 0.3, 0.5, 0.8, 0.95, 1.0};
    const int ks[] = {2, 3, 4, 6, 8};

    std::vector<Problem> problems;   // built once, shared by all kernels
    for (const auto& sh : shapes)
        for (double s : sparsities) problems.push_back(make_problem(sh.M, sh.K, sh.N, s, SEED));

    // Upstream kernels that are wrong in the authors' code (cpu/orig/README.md). They are still run and
    // reported (XFAIL), but do not fail the test; if one starts passing, it is reported as XPASS.
    const std::map<std::string, const char*> known_broken = {
        {"ssr.ssr_inference", "upstream indexing bug (row * L instead of row * K); use ssr.ssr_inference_patched"},
    };

    set_threads(THREADS);
    int n_pass = 0, n_fail = 0, n_kernels_failed = 0, n_xfail = 0;
    for (const auto& name : kernel_names()) {
        if (!selected(name)) continue;
        auto kern = make_kernel(name);
        int pass = 0, fail = 0;
        if (name.rfind("spr.", 0) == 0) {   // exact sparse-tree examples: every SPR kernel
            const auto examples = check_spr_examples(*kern);
            pass += examples.first;
            fail += examples.second;
        }
        if (name.rfind("spr.v5.", 0) == 0 || name.rfind("spr.v6.", 0) == 0 ||
            name.rfind("spr.v7.", 0) == 0 || name.rfind("spr.v8.", 0) == 0) {
            const auto groups = check_spr_parallel_groups(*kern);
            pass += groups.first;
            fail += groups.second;
        }
        if (name.rfind("spr.v8.", 0) == 0) {
            const auto rectangles = check_spr_rectangles(*kern);
            pass += rectangles.first;
            fail += rectangles.second;
        }
        bool not_impl = false;
        for (const auto& P : problems) {
            for (int k : ks) {
                if (!kern->uses_k() && k != ks[0]) continue;
                Params p; p.k = k; p.threads = THREADS;
                if (!kern->supports(P.M, P.K, P.N, p)) continue;
                try {
                    kern->prepare(P.W.data(), P.K, P.N, p);
                    Bound b(kern.get(), P);
                    double e = b.verify(P);
                    if (e <= tolerance(P.K)) ++pass;
                    else if (++fail <= 3)
                        std::printf("    wrong: M=%d K=%d N=%d %s  max_err=%.3g\n", P.M, P.K, P.N, p.str().c_str(), e);
                } catch (const NotImplemented&) {
                    not_impl = true;
                    break;
                }
            }
            if (not_impl) break;
        }
        const auto broken = known_broken.find(name);
        const bool xfail = broken != known_broken.end();
        const char* status = not_impl ? "TODO" : fail ? (xfail ? "XFAIL" : "FAIL") : pass ? (xfail ? "XPASS" : "PASS") : "SKIP";
        std::printf("%s %-62s %4d passed %4d failed", status, name.c_str(), pass, fail);
        if (xfail) std::printf("   (%s)", broken->second);
        std::printf("\n");
        n_pass += pass;
        if (xfail) { n_xfail += fail > 0; continue; }
        n_fail += fail; n_kernels_failed += fail > 0;
    }
    std::printf("\n%d cases passed, %d failed (%d kernels with failures, %d known-broken upstream kernels)\n",
                n_pass, n_fail, n_kernels_failed, n_xfail);
    return n_fail ? 1 : 0;
}
