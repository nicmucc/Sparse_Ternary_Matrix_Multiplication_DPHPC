#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace spr::v11 {

// Bit j selects output column j within a weight block.
struct Slot {
    uint16_t len, pos_mask, neg_mask;
};


struct BlockMetadata {
    size_t row, slot;
    int num_slots, width;
};

// One warp per weight block; each lane reduces every 32nd input in a slot.
template<int KW, class Input, class Accum>
__global__ void spr_v11_kernel(const Input* X, Accum* Y, size_t num_blocks,
                                  const BlockMetadata* blocks, const Slot* slots,
                                  const uint16_t* rows) {
    const int lane = threadIdx.x % 32;
    const size_t b = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= num_blocks)
        return;

    const BlockMetadata block = blocks[b];
    size_t row = block.row;
    Accum y[KW] = {};
    for (int d = 0; d < block.num_slots; ++d) {
        const Slot slot = slots[block.slot + d];
        Accum partial = 0;
        for (int t = lane; t < slot.len; t += 32)
            partial += X[rows[row + t]];
        row += slot.len;
#pragma unroll
        for (int j = 0; j < KW; ++j) {
            if (slot.pos_mask & (1u << j)) y[j] += partial;
            if (slot.neg_mask & (1u << j)) y[j] -= partial;
        }
    }

#pragma unroll
    for (int j = 0; j < KW; ++j) {
        for (int offset = 16; offset; offset /= 2)
            y[j] += __shfl_down_sync(0xffffffff, y[j], offset);
        if (lane == 0 && j < block.width)
            Y[b * KW + j] = y[j];
    }
}

} // namespace spr::v11
