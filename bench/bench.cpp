// Shared CPU/GPU benchmark driver. One process = one shape, a list of sparsities, a list of kernels and
// a list of k values. All (kernel, k) configurations are timed INTERLEAVED (round-robin with a
// rotating start) so machine drift hits every kernel equally; the median is reported.
//
//   build/release/bench_cpu --M 256 --K 1024 --N 4096 --s 0.5,0.7,0.9 --k 4,6 --threads 6 \
//       --kernels ssr.ssr_inference_float_vec_L,tcsc.GEMM_CPU_FP32_colMajor_TCSC_Merged_GroupMin_32xG8_AVX2_OpenMP \
//       --rounds 21 --tag S1 --out build/results/s1.csv
//
//   --kernels takes substrings ("tcsc.", "GroupMin_32x", ...) or exact names prefixed with '='
//   ("=tcsc.GEMM_CPU_FP32_colMajor_TCSC_Naive_oneFor"). Default: all.
//   On GPU, --kernels auto selects one SPR kernel and width per problem. Omit --k.
//   A pattern can carry its own k list, which then replaces --k for it: "=rsr.rsr_pp_inference@6",
//   "spr.@4/6/8".
//   --verify PATTERNS   which kernels to check against the reference before timing (same pattern
//                       syntax, default: all; "none" = no check). Only the first --ref-rows rows of Y
//                       (default 16) are checked, to keep the reference cheap. Wrong results are
//                       written with ok=0 and not timed; unchecked configs have max_err = -1.
//   --budget-ms B       cap the timed runs per config at ~B ms (never fewer than 3 rounds), so slow
//                       configurations do not dominate the wall time. 0 = always --rounds.
//   --samples FILE    also append individual timing rounds to FILE (optional).
//   --prep-rounds R     report median preparation time over R freshly constructed kernels.
//                       R > 1 also performs one untimed preparation to warm the runtime.
//   --sparsity-pattern  iid (default), or column_clustered: floor(s*N) leading
//                       output columns are zero and the remaining columns are dense +/-1.
//   --dataset D1,D2     load saved datasets from comma-separated directories.
//                       Dimensions and sparsity are read from each metadata.json.
//
// Unsupported shapes are skipped silently.
#include <cstdio>
#include <fstream>
#include <filesystem>

#include <memory>
#include <sstream>

#include "spr/gpu_selector.hpp"
#include "spr/harness.hpp"

#ifdef SPR_BENCH_CPU
namespace spr {
std::unique_ptr<Kernel> make_fixed_v8(int b, int kc, int g);
}
#endif
using namespace spr;

// On the GCC cluster build, observe the team inside the untimed verification
// region. Normal timed calls pass straight through to the OpenMP runtime.
#ifdef SPR_OBSERVE_GOMP
using OmpBody = void (*)(void*);
extern "C" void __real_GOMP_parallel(OmpBody, void*, unsigned, unsigned);
static thread_local int* observed_team = nullptr;
extern "C" void __wrap_GOMP_parallel(OmpBody body, void* data, unsigned threads, unsigned flags) {
    if (!observed_team) {
        __real_GOMP_parallel(body, data, threads, flags);
        return;
    }
    struct Call { OmpBody body; void* data; int* team; } call{body, data, observed_team};
    __real_GOMP_parallel([](void* ptr) {
        auto& c = *static_cast<Call*>(ptr);
        if (omp_get_thread_num() == 0) *c.team = omp_get_num_threads();
        c.body(c.data);
    }, &call, threads, flags);
}
#endif

namespace {

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, ',');) if (!x.empty()) v.push_back(x);
    return v;
}
std::string clean(std::string s) {
    for (auto& c : s) if (c == ',' || c == '\n') c = ' ';
    return s;
}

// Does kernel `n` match pattern `p` ("=exact" or substring, optional "@k1/k2" suffix ignored here)?
bool matches(const std::string& n, std::string p) {
    p = p.substr(0, p.find('@'));
    return p[0] == '=' ? n == p.substr(1) : n.find(p) != std::string::npos;
}

struct Entry {
    std::unique_ptr<Kernel> kern;
    std::unique_ptr<Bound> bound;
    Params p;
    double prep_ms = 0, verify_ms = 0, err = 0;
    int team = 0;
    bool ok = false;
    std::vector<double> times;
};

// v8's published adds_per_row excludes the first partial-sum add for each
// distinct nonzero pattern. Its chunked loop performs that add even for the
// first piece. Count these patterns outside timing for the final peak plot.
static size_t first_piece_adds(const Problem& p, int k) {
    size_t count = 0;
    std::vector<uint32_t> keys(p.K);
    for (int col = 0; col < p.N; col += k) {
        for (int row = 0; row < p.K; ++row) {
            uint32_t key = 0;
            for (int j = col; j < std::min(p.N, col + k); ++j)
                key = 3 * key + (p.W[(size_t)row * p.N + j] + 3) % 3;
            keys[row] = key;
        }
        std::sort(keys.begin(), keys.end());
        count += std::unique(keys.begin(), keys.end()) - keys.begin() - (keys.front() == 0);
    }
    return count;
}

// Private to one campaign. Keep the matrix and full FP64-derived reference together
// so bounded candidate batches and different thread counts compare identical data.
Problem campaign_problem(const std::string& dir, int m, int k, int n, double s, uint64_t seed) {
    namespace fs = std::filesystem;
    std::ostringstream zero_fraction;
    zero_fraction << std::hexfloat << s;
    const auto path = fs::path(dir) / (std::to_string(m) + "_" + std::to_string(k) + "_" +
        std::to_string(n) + "_" + zero_fraction.str() + "_" + std::to_string(seed) + ".bin");
    if (fs::exists(path)) {
        Problem p{m,k,n,std::vector<float>((size_t)m*k),std::vector<int8_t>((size_t)k*n),
                  std::vector<float>((size_t)m*n),m};
        std::ifstream in(path, std::ios::binary);
        auto read = [&](auto& v) { in.read(reinterpret_cast<char*>(v.data()), v.size()*sizeof(v[0])); };
        read(p.X); read(p.W); read(p.Yref);
        if (!in) throw std::runtime_error("incomplete campaign matrix");
        return p;
    }
    Problem p = make_problem(m,k,n,s,seed);
    auto tmp = path.string() + ".tmp";
    std::ofstream out(tmp, std::ios::binary);
    auto write = [&](const auto& v) { out.write(reinterpret_cast<const char*>(v.data()), v.size()*sizeof(v[0])); };
    write(p.X); write(p.W); write(p.Yref);
    out.close();
    if (!out) throw std::runtime_error("cannot save campaign matrix");
    fs::rename(tmp, path);
    return p;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--list") {
        for (const auto& n : kernel_names()) std::puts(n.c_str());
        return 0;
    }
    std::string case_dir;
    int M = 256, K = 1024, N = 4096, threads = 1, rounds = 21, warmup = 3, prep_rounds = 1;
    std::string kernels, s_list = "0.5", k_list = "4", tag = "run", out = "bench_cpu.csv", verify = "";
    std::string sparsity_pattern = "iid", datasets, samples_path;
    bool supplied_k = false;
    int ref_rows = 16;
    double budget_ms = 0;
    uint64_t seed = 42;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--M") M = std::stoi(v);
        else if (a == "--K") K = std::stoi(v);
        else if (a == "--N") N = std::stoi(v);
        else if (a == "--s") s_list = v;
        else if (a == "--case-dir") case_dir = v;
        else if (a == "--sparsity-pattern") sparsity_pattern = v;
        else if (a == "--dataset") datasets = v;
        else if (a == "--k") { k_list = v; supplied_k = true; }
        else if (a == "--kernels") kernels = v;
        else if (a == "--threads") threads = std::stoi(v);
        else if (a == "--rounds") rounds = std::stoi(v);
        else if (a == "--warmup") warmup = std::stoi(v);
        else if (a == "--prep-rounds") prep_rounds = std::stoi(v);
        else if (a == "--tag") tag = v;
        else if (a == "--out") out = v;
        else if (a == "--samples") samples_path = v;
        else if (a == "--seed") seed = std::stoull(v);
        else if (a == "--verify") verify = v;
        else if (a == "--ref-rows") ref_rows = std::stoi(v);
        else if (a == "--budget-ms") budget_ms = std::stod(v);
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }

    if (!case_dir.empty() && (!datasets.empty() || sparsity_pattern != "iid" || ref_rows != -1)) {
        std::fprintf(stderr, "--case-dir requires generated iid inputs and --ref-rows -1\n");
        return 2;
    }
    if (threads < 1 || rounds < 1 || prep_rounds < 1) {
        std::fprintf(stderr, "threads, rounds and prep-rounds must be positive\n");
        return 2;
    }

    // (kernel name, its k list): the first matching pattern decides the k list
    const bool automatic = kernels == "auto";
    if (automatic && supplied_k) {
        std::fprintf(stderr, "--kernels auto selects its own width; omit --k\n");
        return 2;
    }
    std::vector<int> ks_default;
    for (auto& x : split(k_list)) ks_default.push_back(std::stoi(x));
    std::vector<std::pair<std::string, std::vector<int>>> configs;
    auto pats = split(kernels);
#ifdef SPR_BENCH_CPU
    for (const auto& pattern : pats) {
        int b, kc, g, end = 0;
        auto exact = pattern.substr(0, pattern.find('@'));
        if (std::sscanf(exact.c_str(), "=spr.v8.b%d.kc%d.g%d%n", &b,&kc,&g,&end) == 3 &&
            end == (int)exact.size()) {
            registry()[exact.substr(1)] = [=] { return make_fixed_v8(b,kc,g); };
        }
    }
#endif
    for (auto& n : kernel_names()) {
        if (pats.empty()) { configs.push_back({n, ks_default}); continue; }
        for (auto& p : pats) {
            if (!matches(n, p)) continue;
            std::vector<int> ks = ks_default;
            if (p.find('@') != std::string::npos) {
                ks.clear();
                std::stringstream ss(p.substr(p.find('@') + 1));
                for (std::string x; std::getline(ss, x, '/');) ks.push_back(std::stoi(x));
            }
            configs.push_back({n, ks});
            break;
        }
    }
    auto pats_v = split(verify);
    auto check = [&](const std::string& n) {
        if (pats_v.empty()) return true;
        if (verify == "none") return false;
        for (auto& p : pats_v)
            if (matches(n, p) || (automatic && (p == "auto" || p == "=auto"))) return true;
        return false;
    };
    bool any_check = false;
    if (automatic)
        for (auto kernel : {GpuSprVariant::v9, GpuSprVariant::v11, GpuSprVariant::v12, GpuSprVariant::v13})
            any_check = any_check || check(gpu_spr_kernel_name(kernel));
    for (auto& c : configs) any_check = any_check || check(c.first);
    set_threads(threads);

    std::ifstream probe(out);
    const bool new_file = !probe.good();
    probe.close();
    std::ofstream csv(out, std::ios::app);
    if (!csv) { std::fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; }
    if (new_file)
        csv << "tag,machine,compiler,threads,M,K,N,sparsity,kernel,param,median_ms,min_ms,rounds,prep_ms,bytes,bits_per_weight,max_err,ok,adds_per_row" << (case_dir.empty() ? "" : ",effective_threads,verify_ms") << '\n';

    // Optional raw samples; preserve the original summary CSV schema.
    std::ofstream samples;
    if (!samples_path.empty()) {
        std::ifstream prior(samples_path);
        const bool header = prior.peek() == std::ifstream::traits_type::eof();
        samples.open(samples_path, std::ios::app);
        if (!samples) { std::fprintf(stderr, "cannot write timing samples\n"); return 1; }
        if (header) samples << "tag,threads,M,K,N,sparsity,kernel,param,seed,round,ms\n";
    }

    // one case per sparsity (random matrices), or one case per saved dataset
    for (auto& c : split(datasets.empty() ? s_list : datasets)) {
        double s = 0;
        Problem P = !case_dir.empty() ? campaign_problem(case_dir, M, K, N, s = std::stod(c), seed)
                  : datasets.empty() ? make_problem(M, K, N, s = std::stod(c), seed, any_check ? ref_rows : 0, sparsity_pattern)
                                     : load_dataset(c, any_check ? ref_rows : 0, &s);
        M = P.M; K = P.K; N = P.N;
        if (automatic) {
            s = P.W.empty() ? 0.0 : double(std::count(P.W.begin(), P.W.end(), 0)) / P.W.size();
            auto choice = select_gpu_spr(M, N, K, s);
            if (!choice) {
                std::fprintf(stderr, "no GPU SPR choice for M=%d N=%d K=%d p=%.8g\n", M, N, K, s);
                return 2;
            }
            if (choice->kernel == GpuSprVariant::v13) {
                const auto entry = registry().find(gpu_spr_kernel_name(choice->kernel));
                Params params;
                params.k = choice->k;
                if (entry == registry().end() || !entry->second()->supports(M, K, N, params))
                    choice = select_gpu_spr_incumbent(M, N, K, s);
            }
            const std::string name = gpu_spr_kernel_name(choice->kernel);
            if (!registry().count(name)) {
                std::fprintf(stderr, "--kernels auto selected %s, which is absent from this build\n",
                             name.c_str());
                return 2;
            }
            configs = {{name, {choice->k}}};
        }

        // ---- build + verify every configuration
        std::vector<Entry> E;
        for (auto& [name, ks] : configs) {
            for (int k : ks) {
                Entry e;
                e.kern = make_kernel(name);
                if (!e.kern->uses_k() && k != ks[0]) break;
                e.p.k = k; e.p.threads = threads;
                if (!e.kern->supports(M, K, N, e.p)) continue;
                try {
                    if (prep_rounds > 1) {
                        auto warm = make_kernel(name);
                        warm->prepare(P.W.data(), K, N, e.p);
                    }
                    std::vector<double> prep_times;
                    for (int r = 0; r < prep_rounds; ++r) {
                        // Construction and destruction are outside the preparation timer.
                        auto prepared = make_kernel(name);
                        double t0 = now_ms();
                        prepared->prepare(P.W.data(), K, N, e.p);
                        prep_times.push_back(now_ms() - t0);
                        e.kern = std::move(prepared);
                    }
                    std::sort(prep_times.begin(), prep_times.end());
                    e.prep_ms = prep_times[prep_times.size() / 2];
                } catch (const NotImplemented&) {
                    break;
                }
                e.bound = std::make_unique<Bound>(e.kern.get(), P);
                double verify_start = now_ms();
#ifdef SPR_OBSERVE_GOMP
                if (!case_dir.empty() && name.rfind("spr.v8.", 0) == 0) {
                    e.team = 1;
                    observed_team = &e.team;
                }
#endif
                e.err = check(name) ? e.bound->verify(P) : -1;
#ifdef SPR_OBSERVE_GOMP
                observed_team = nullptr;
#endif
                e.verify_ms = now_ms() - verify_start;
                e.ok = e.err <= tolerance(K);
                if (!e.ok) std::fprintf(stderr, "WRONG RESULT %s %s err=%.3g (not timed)\n", name.c_str(), e.p.str().c_str(), e.err);
                E.push_back(std::move(e));
            }
        }

        // ---- interleaved timing
        // warm-up; the last warm-up run sets how many timed rounds this config gets under the budget
        std::vector<int> target(E.size(), rounds);
        for (size_t i = 0; i < E.size(); ++i) {
            if (!E[i].ok) continue;
            double t = 0;
            for (int w = 0; w < warmup; ++w) { double t0 = now_ms(); E[i].bound->run(); t = now_ms() - t0; }
            if (budget_ms > 0 && warmup > 0) target[i] = std::max(3, std::min(rounds, (int)std::ceil(budget_ms / std::max(t, 1e-3))));
        }
        for (int r = 0; r < rounds; ++r)
            for (size_t j = 0; j < E.size(); ++j) {
                const size_t i = (j + r) % E.size();
                auto& e = E[i];
                if (!e.ok || (int)e.times.size() >= target[i]) continue;
                double t0 = now_ms();
                e.bound->run();
                e.times.push_back(now_ms() - t0);
            }

        std::map<int, size_t> first_pieces;
        // ---- report
        for (auto& e : E) {
            if (samples.is_open())
                for (size_t r = 0; r < e.times.size(); ++r)
                    samples << tag << ',' << threads << ',' << M << ',' << K << ',' << N << ',' << s << ','
                            << e.kern->name() << ',' << (e.kern->uses_k() ? e.p.str() : "-") << ','
                            << (datasets.empty() ? std::to_string(seed) : "dataset") << ',' << r << ',' << e.times[r] << '\n';
            double med = -1, mn = -1;
            if (!e.times.empty()) {
                std::sort(e.times.begin(), e.times.end());
                med = e.times[e.times.size() / 2];
                mn = e.times.front();
            }
            const size_t b = e.kern->bytes();
            double adds = e.kern->adds_per_row();
            int tile, kc, group;
            if (!case_dir.empty() && samples.is_open() &&
                std::sscanf(e.kern->name().c_str(), "spr.v8.b%d.kc%d.g%d", &tile,&kc,&group) == 3 && kc < K) {
                if (!first_pieces.count(e.p.k)) first_pieces[e.p.k] = first_piece_adds(P, e.p.k);
                adds += first_pieces.at(e.p.k);
            }
            csv << tag << ',' << clean(machine_name()) << ',' << clean(compiler_name()) << ',' << threads << ','
                << M << ',' << K << ',' << N << ',' << s << ',' << e.kern->name() << ',' << (e.kern->uses_k() ? e.p.str() : std::string("-")) << ','
                << med << ',' << mn << ',' << e.times.size() << ',' << e.prep_ms << ',' << b << ','
                << 8.0 * b / ((double)K * N) << ',' << e.err << ',' << e.ok << ',' << adds;
            if (!case_dir.empty()) csv << ',' << e.team << ',' << e.verify_ms;
            csv << '\n';
            std::printf("s=%.2f %-70s %-5s %10.3f ms  prep %9.1f ms %s\n", s, e.kern->name().c_str(),
                        e.kern->uses_k() ? e.p.str().c_str() : "", med, e.prep_ms, e.ok ? "" : "WRONG");
        }
        csv.flush();
    }
    return 0;
}
