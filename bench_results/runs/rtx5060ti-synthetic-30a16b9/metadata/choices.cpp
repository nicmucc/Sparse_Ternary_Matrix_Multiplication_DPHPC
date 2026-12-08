// Compute routes for one seeded weight matrix, using the same generator and selector as --kernels auto.
#include "spr/gpu_selector.hpp"
#include "spr/harness.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 6) return 2;
    const int K = std::stoi(argv[1]), N = std::stoi(argv[2]);
    const double target = std::stod(argv[3]);
    const auto W = spr::random_ternary(K, N, target, std::stoull(argv[4]) + 1);
    const auto zeros = std::count(W.begin(), W.end(), 0);
    const double p = double(zeros) / W.size();
    for (int i = 5; i < argc; ++i) {
        const int M = std::stoi(argv[i]);
        const auto route = spr::select_gpu_spr(M, N, K, p);
        if (!route) return 1;
        const char* name = route->kernel == spr::GpuSprVariant::v9 ? "spr.v9.cuda" :
                           route->kernel == spr::GpuSprVariant::v11 ? "spr.v11.cuda" : "spr.v12.cuda";
        std::cout << M << ',' << zeros << ',' << std::setprecision(17) << p << ','
                  << name << ',' << route->k << '\n';
    }
}
