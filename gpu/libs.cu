#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <cstdint>
#include <limits>
#include <utility>

#include "spr/cuda_launch.cuh"

namespace spr {
namespace {

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void cublas_check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuBLAS status " + std::to_string(status));
}

class DenseCublas final : public CudaLaunch {
    cublasHandle_t handle_ = nullptr;
    float* d_w_ = nullptr;
    float* d_x_ = nullptr;
    float* d_y_ = nullptr;
    size_t weight_bytes_ = 0;

public:
    ~DenseCublas() override {
        cudaFree(d_y_);
        cudaFree(d_x_);
        cudaFree(d_w_);
        if (handle_) cublasDestroy(handle_);
    }

    std::string name() const override { return "lib.cublas.cuda"; }

    void prepare(const int8_t* W, int K, int N, const Params&) override {
        if (!handle_) cublas_check(cublasCreate(&handle_), "cublasCreate");
        cuda_check(cudaFree(d_w_), "cudaFree W");
        d_w_ = nullptr;
        const size_t count = size_t(K) * N;
        weight_bytes_ = count * sizeof(float);
        if (!count) return;
        const std::vector<float> weights(W, W + count);
        cuda_check(cudaMalloc(&d_w_, weight_bytes_), "cudaMalloc W");
        cuda_check(cudaMemcpy(d_w_, weights.data(), weight_bytes_, cudaMemcpyHostToDevice), "upload W");
    }

    void bind(const IO& io) override {
        if (!io.M || !io.N) return;
        cuda_check(cudaFree(d_x_), "cudaFree X");
        d_x_ = nullptr;
        cuda_check(cudaFree(d_y_), "cudaFree Y");
        d_y_ = nullptr;
        cuda_check(cudaMalloc(&d_y_, size_t(io.M) * io.N * sizeof(float)), "cudaMalloc Y");
        if (!io.K) return;
        const size_t x_bytes = size_t(io.M) * io.K * sizeof(float);
        cuda_check(cudaMalloc(&d_x_, x_bytes), "cudaMalloc X");
        cuda_check(cudaMemcpy(d_x_, io.X, x_bytes, cudaMemcpyHostToDevice), "upload X");
    }

    void enqueue(IO& io) override {
        if (!io.M || !io.N) return;
        if (!io.K) {
            cuda_check(cudaMemset(d_y_, 0, size_t(io.M) * io.N * sizeof(float)), "zero Y");
        } else {
            const float alpha = 1.f, beta = 0.f;
            // cuBLAS sees the row-major buffers as column-major transposes: Y^T = W^T X^T.
            cublas_check(cublasSgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N, io.N, io.M, io.K,
                                     &alpha, d_w_, io.N, d_x_, io.K, &beta, d_y_, io.N), "cublasSgemm");
        }
    }

    void finish(IO& io) override {
        if (!io.M || !io.N) return;
        cuda_check(cudaMemcpy(io.Y, d_y_, size_t(io.M) * io.N * sizeof(float), cudaMemcpyDeviceToHost),
                   "download Y");
    }

    size_t bytes() const override { return weight_bytes_; }
};
SPR_REGISTER_KERNEL("lib.cublas.cuda", DenseCublas);

void cusparse_check(cusparseStatus_t status, const char* operation) {
    if (status != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cusparseGetErrorString(status));
}

template<class T>
void upload(T*& device, const std::vector<T>& host, const char* operation) {
    const size_t bytes = host.size() * sizeof(T);
    check_cuda(cudaMalloc(&device, bytes), operation);
    check_cuda(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice), operation);
}

class SparseCusparse final : public CudaLaunch {
    static constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
    static constexpr auto algorithm = CUSPARSE_SPMM_CSR_ALG2;
    static constexpr float alpha = 1.f, beta = 0.f;

    cusparseHandle_t handle_ = nullptr;
    cusparseSpMatDescr_t w_ = nullptr;
    cusparseDnMatDescr_t x_ = nullptr, y_ = nullptr;
    int32_t* d_offsets_ = nullptr;
    int32_t* d_columns_ = nullptr;
    float* d_values_ = nullptr;
    float* d_x_ = nullptr;
    float* d_y_ = nullptr;
    void* workspace_ = nullptr;
    size_t weight_bytes_ = 0;

    void release_binding() {
        if (x_) cusparseDestroyDnMat(std::exchange(x_, nullptr));
        if (y_) cusparseDestroyDnMat(std::exchange(y_, nullptr));
        cudaFree(std::exchange(workspace_, nullptr));
        cudaFree(std::exchange(d_y_, nullptr));
        cudaFree(std::exchange(d_x_, nullptr));
    }

    void release_weights() {
        if (w_) cusparseDestroySpMat(std::exchange(w_, nullptr));
        cudaFree(std::exchange(d_values_, nullptr));
        cudaFree(std::exchange(d_columns_, nullptr));
        cudaFree(std::exchange(d_offsets_, nullptr));
        weight_bytes_ = 0;
    }

public:
    ~SparseCusparse() override {
        release_binding();
        release_weights();
        if (handle_) cusparseDestroy(handle_);
    }

    std::string name() const override { return "lib.cusparse.cuda"; }
    Layout layout() const override { return Layout::ColMajor; }

    void prepare(const int8_t* W, int K, int N, const Params&) override {
        release_binding();
        release_weights();
        if (!K || !N) return;

        // Build CSR for W^T in two passes over the row-major source.
        std::vector<int32_t> offsets(size_t(N) + 1, 0);
        for (int k = 0; k < K; ++k)
            for (int n = 0; n < N; ++n)
                offsets[size_t(n) + 1] += W[size_t(k) * N + n] != 0;

        size_t nnz = 0;
        for (auto& offset : offsets) {
            nnz += offset;
            if (nnz > std::numeric_limits<int32_t>::max())
                throw NotImplemented("cuSPARSE CSR exceeds the 32-bit index limit");
            offset = static_cast<int32_t>(nnz);
        }
        if (!nnz) return;

        std::vector<int32_t> next(offsets.begin(), offsets.end() - 1);
        std::vector<int32_t> columns(nnz);
        std::vector<float> values(nnz);
        for (int k = 0; k < K; ++k) {
            for (int n = 0; n < N; ++n) {
                const int8_t weight = W[size_t(k) * N + n];
                if (!weight) continue;
                const int32_t index = next[n]++;
                columns[index] = k;
                values[index] = weight;
            }
        }

        if (!handle_) cusparse_check(cusparseCreate(&handle_), "cusparseCreate");
        upload(d_offsets_, offsets, "upload CSR row offsets");
        upload(d_columns_, columns, "upload CSR column indices");
        upload(d_values_, values, "upload CSR values");
        cusparse_check(cusparseCreateCsr(&w_, N, K, nnz, d_offsets_, d_columns_, d_values_,
                                        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F), "cusparseCreateCsr");
        weight_bytes_ = offsets.size() * sizeof(int32_t) + nnz * (sizeof(int32_t) + sizeof(float));
    }

    void bind(const IO& io) override {
        release_binding();
        if (!io.M || !io.N) return;
        check_cuda(cudaMalloc(&d_y_, size_t(io.M) * io.N * sizeof(float)), "cudaMalloc Y");
        if (!w_) return;

        const size_t x_bytes = size_t(io.M) * io.K * sizeof(float);
        check_cuda(cudaMalloc(&d_x_, x_bytes), "cudaMalloc X");
        check_cuda(cudaMemcpy(d_x_, io.X, x_bytes, cudaMemcpyHostToDevice), "upload X");

        // Column-major X and Y are row-major as X^T and Y^T.
        cusparse_check(cusparseCreateDnMat(&x_, io.K, io.M, io.M, d_x_, CUDA_R_32F,
                                          CUSPARSE_ORDER_ROW), "create X descriptor");
        cusparse_check(cusparseCreateDnMat(&y_, io.N, io.M, io.M, d_y_, CUDA_R_32F,
                                          CUSPARSE_ORDER_ROW), "create Y descriptor");
        size_t workspace_bytes = 0;
        cusparse_check(cusparseSpMM_bufferSize(handle_, op, op, &alpha, w_, x_, &beta, y_,
                                              CUDA_R_32F, algorithm, &workspace_bytes),
                       "cusparseSpMM_bufferSize");
        if (workspace_bytes)
            check_cuda(cudaMalloc(&workspace_, workspace_bytes), "allocate SpMM workspace");
    }

    void enqueue(IO& io) override {
        if (!io.M || !io.N) return;
        if (!w_) {
            check_cuda(cudaMemsetAsync(d_y_, 0, size_t(io.M) * io.N * sizeof(float)), "zero Y");
            return;
        }
        cusparse_check(cusparseSpMM(handle_, op, op, &alpha, w_, x_, &beta, y_, CUDA_R_32F,
                                   algorithm, workspace_), "cusparseSpMM");
    }

    void finish(IO& io) override {
        if (!io.M || !io.N) return;
        check_cuda(cudaMemcpy(io.Y, d_y_, size_t(io.M) * io.N * sizeof(float), cudaMemcpyDeviceToHost),
                   "download Y");
    }

    size_t bytes() const override { return weight_bytes_; }
};
SPR_REGISTER_KERNEL("lib.cusparse.cuda", SparseCusparse);

}  // namespace
}  // namespace spr
