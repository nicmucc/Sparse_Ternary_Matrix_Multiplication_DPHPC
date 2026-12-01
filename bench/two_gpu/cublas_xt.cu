#include <cublasXt.h>
#include "spr/cuda_launch.cuh"

namespace spr {
namespace {
void check_xt(cublasStatus_t status, const char* op) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(op) + ": " + cublasGetStatusString(status));
}

// The driver places the complete matrices on logical GPU 0. Xt owns the
// tiling, internal transfers and choice of work for the two selected GPUs.
class CublasXt final : public Kernel {
    cublasXtHandle_t handle_ = nullptr;
    float *x_ = nullptr, *w_ = nullptr, *y_ = nullptr;
    size_t weight_bytes_ = 0;
public:
    ~CublasXt() override {
        if (handle_) cublasXtDestroy(handle_);
        cudaFree(x_);
        cudaFree(w_);
        cudaFree(y_);
    }
    std::string name() const override { return "lib.cublasxt.cuda"; }
    size_t bytes() const override { return weight_bytes_; }

    void prepare(const int8_t* weights, int K, int N, const Params&) override {
        check_xt(cublasXtCreate(&handle_), "create cuBLASXt handle");
        int devices[] = {0, 1};
        check_xt(cublasXtDeviceSelect(handle_, 2, devices), "select both GPUs for Xt");
        check_cuda(cudaSetDevice(0), "select Xt operand device");
        std::vector<float> dense(weights, weights + size_t(K) * N);
        weight_bytes_ = dense.size() * sizeof(float);
        check_cuda(cudaMalloc(&w_, weight_bytes_), "allocate Xt W");
        check_cuda(cudaMemcpy(w_, dense.data(), weight_bytes_, cudaMemcpyHostToDevice), "upload Xt W");
    }
    void bind(const IO& io) override {
        const size_t bytes = size_t(io.M) * io.K * sizeof(float);
        check_cuda(cudaMalloc(&x_, bytes), "allocate Xt X");
        check_cuda(cudaMalloc(&y_, size_t(io.M) * io.N * sizeof(float)), "allocate Xt Y");
        check_cuda(cudaMemcpy(x_, io.X, bytes, cudaMemcpyHostToDevice), "upload Xt X");
    }
    void run(IO& io) override {
        const float alpha = 1, beta = 0;
        check_xt(cublasXtSgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N, io.N, io.M, io.K,
                               &alpha, w_, io.N, x_, io.K, &beta, y_, io.N), "cuBLASXt SGEMM");
    }
    void finish(IO& io) override {
        check_cuda(cudaMemcpy(io.Y, y_, size_t(io.M) * io.N * sizeof(float),
                              cudaMemcpyDeviceToHost), "download Xt Y");
    }
};
SPR_REGISTER_KERNEL("lib.cublasxt.cuda", CublasXt);
}
}
