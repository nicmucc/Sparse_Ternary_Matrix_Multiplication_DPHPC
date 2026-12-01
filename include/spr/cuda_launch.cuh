#pragma once

#include <cuda_runtime.h>
#include "spr/kernel.hpp"

namespace spr {

inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

// The regular harness expects run() to block. The multi-device driver calls
// enqueue() on each current device first, then waits for every participating device.
struct CudaLaunch : Kernel {
    virtual void enqueue(IO& io) = 0;
    void run(IO& io) final {
        enqueue(io);
        if (io.M && io.N)
            check_cuda(cudaDeviceSynchronize(), "complete CUDA run");
    }
};

} // namespace spr
