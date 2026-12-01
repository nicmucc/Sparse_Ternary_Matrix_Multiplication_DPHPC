#include <iomanip>
#include <iostream>
#include <numeric>
#include "spr/cuda_launch.cuh"
#include "spr/harness.hpp"

namespace {
using namespace spr;
constexpr int seed = 42;

void select_gpu(int device) { check_cuda(cudaSetDevice(device), "select GPU"); }

struct Shard {
    int device, first;
    std::unique_ptr<Kernel> kernel;
    CudaLaunch* async;
    std::vector<float> packed_x, y;
    IO io;

    Shard(int device_, int first_, int rows, const Problem& p, const std::string& name, int k)
        : device(device_), first(first_), kernel(make_kernel(name)),
          async(dynamic_cast<CudaLaunch*>(kernel.get())), y(size_t(rows) * p.N) {
        select_gpu(device);
        Params params;
        params.k = k;
        if (!kernel->supports(rows, p.K, p.N, params))
            throw std::invalid_argument("unsupported shape or width for " + name);
        kernel->prepare(p.W.data(), p.K, p.N, params);
        const float* x = p.X.data() + size_t(first) * p.K;
        if (kernel->layout() == Layout::ColMajor) {
            packed_x.resize(size_t(rows) * p.K);
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < p.K; ++j)
                    packed_x[size_t(j) * rows + r] = x[size_t(r) * p.K + j];
            x = packed_x.data();
        }
        io = {rows, p.K, p.N, x, y.data()};
        kernel->bind(io);
    }
    ~Shard() {
        cudaSetDevice(device);
        kernel.reset();
    }
};

// A single CPU thread issues all launches before it waits for either GPU.
// Xt receives the entire operation in one blocking library call.
struct Method {
    std::string name;
    int devices, k;
    std::vector<std::unique_ptr<Shard>> shards;
    std::vector<double> samples;

    Method(const std::string& name_, int devices_, int k_, const Problem& p)
        : name(name_), devices(devices_), k(k_) {
        int parts = name == "lib.cublasxt.cuda" ? 1 : devices;
        for (int d = 0; d < parts; ++d) {
            int first = int(int64_t(p.M) * d / parts);
            int last = int(int64_t(p.M) * (d + 1) / parts);
            if (last > first)
                shards.emplace_back(new Shard(d, first, last - first, p, name, k));
        }
    }
    void run() {
        for (auto& shard : shards) {
            select_gpu(shard->device);
            if (shard->async) shard->async->enqueue(shard->io);
            else shard->kernel->run(shard->io);
        }
        for (int d = 0; d < devices; ++d) {
            select_gpu(d);
            check_cuda(cudaDeviceSynchronize(), "wait for result");
        }
    }
    double verify(const std::vector<int>& rows, const std::vector<float>& ref) {
        double error = 0;
        for (auto& shard : shards) {
            select_gpu(shard->device);
            shard->kernel->finish(shard->io);
            const auto& io = shard->io;
            for (size_t i = 0; i < rows.size(); ++i) {
                const int r = rows[i] - shard->first;
                if (r < 0 || r >= io.M) continue;
                for (int n = 0; n < io.N; ++n) {
                    const size_t at = shard->kernel->layout() == Layout::ColMajor ?
                        size_t(n) * io.M + r : size_t(r) * io.N + n;
                    const double e = std::abs(double(io.Y[at]) - ref[i * io.N + n]);
                    if (!std::isfinite(e)) throw std::runtime_error(name + " produced nonfinite output");
                    error = std::max(error, e);
                }
            }
        }
        return error;
    }
};

void benchmark(int M, int K, int N, double sparsity, int k8, int k9, int rounds) {
    if (M < 2 || K < 1 || K > 65535 || N < 1 || rounds < 1 || !std::isfinite(sparsity) ||
        sparsity < 0 || sparsity > 1) throw std::invalid_argument("invalid benchmark dimensions or options");
    int visible = 0;
    check_cuda(cudaGetDeviceCount(&visible), "enumerate GPUs");
    if (visible < 2) throw std::runtime_error("this comparison requires two visible CUDA devices");
    auto p = make_problem(M, K, N, sparsity, seed, 0);
    std::vector<int> rows{0, M / 2 - 1, M / 2, M - 1};
    if (size_t(M) * K * N < 8000000) {
        rows.resize(M);
        std::iota(rows.begin(), rows.end(), 0);
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    std::vector<float> ref(rows.size() * N);
    for (size_t i = 0; i < rows.size(); ++i)
        reference_gemm(p.X.data() + size_t(rows[i]) * K, p.W.data(), ref.data() + i * N, 1, K, N);

    std::vector<Method> methods;
    for (int devices : {1, 2}) {
        if (k8 <= 16)
            methods.emplace_back("spr.v8.cuda", devices, k8, p);
        methods.emplace_back("spr.v8.wide.cuda", devices, k8, p);
        methods.emplace_back("spr.v8.flipped.cuda", devices, k8, p);
        if (k8 != k9)
            methods.emplace_back("spr.v9.cuda", devices, k8, p);
        methods.emplace_back("spr.v9.cuda", devices, k9, p);
        methods.emplace_back("lib.cublas.cuda", devices, 0, p);
    }
    methods.emplace_back("lib.cublasxt.cuda", 2, 0, p);
    std::vector<int> order(methods.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(seed);
    for (int rep = -3; rep < rounds; ++rep) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int idx : order) {
            auto& method = methods[idx];
            const double start = now_ms();
            method.run();
            const double elapsed = now_ms() - start;
            if (rep >= 0) method.samples.push_back(elapsed);
        }
    }
    for (auto& method : methods) {
        const double error = method.verify(rows, ref);
        if (error > tolerance(K)) throw std::runtime_error(method.name + " failed reference check, max error " + std::to_string(error));
        for (size_t rep = 0; rep < method.samples.size(); ++rep)
            std::cout << M << ',' << K << ',' << N << ',' << sparsity << ',' << method.name << ','
                      << method.devices << ',' << method.k << ',' << rep + 1 << ',' << std::setprecision(10)
                      << method.samples[rep] << ',' << rows.size() << ',' << error << '\n';
    }
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 8) throw std::invalid_argument("usage: bench_two_gpu M K N zero_fraction k8 k9 rounds");
        benchmark(std::stoi(argv[1]), std::stoi(argv[2]), std::stoi(argv[3]), std::stod(argv[4]),
                  std::stoi(argv[5]), std::stoi(argv[6]), std::stoi(argv[7]));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
