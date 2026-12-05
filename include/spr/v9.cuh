#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace spr::v9 {

// Preserve the smaller slot format through k=32. Wider masks hold bits 32..63.
template<class Mask>
struct Slot {
    uint16_t len, opposite_len;
    Mask pos_mask, neg_mask;
};


struct BlockMetadata {
    size_t row, slot;
    int num_slots, width;
};

template<int KW, class Mask, class Input, class Accum>
__global__ void spr_v9_kernel(const Input* X, Accum* Y, int M,
                              const BlockMetadata* blocks, const Slot<Mask>* slots,
                              const uint16_t* rows) {
    const size_t m = size_t(blockIdx.y) * blockDim.x + threadIdx.x;
    if (m >= size_t(M))
        return;

    const size_t b = blockIdx.x;
    const BlockMetadata block = blocks[b];
    Accum y[KW] = {};
    size_t row = block.row;

    for (int d = 0; d < block.num_slots; ++d) {
        const auto slot = slots[block.slot + d];
        Accum sum = 0;
        for (int t = 0; t < slot.len; ++t)
            sum += X[size_t(rows[row++]) * M + m];
        if (slot.opposite_len) {
            Accum opposite_sum = 0;
            for (int t = 0; t < slot.opposite_len; ++t)
                opposite_sum += X[size_t(rows[row++]) * M + m];
            sum -= opposite_sum;
        }

#pragma unroll
        for (int j = 0; j < KW; ++j) {
            if (slot.pos_mask & (Mask{1} << j)) y[j] += sum;
            if (slot.neg_mask & (Mask{1} << j)) y[j] -= sum;
        }
    }

#pragma unroll
    for (int j = 0; j < KW; ++j)
        if (j < block.width)
            Y[(b * KW + j) * size_t(M) + m] = y[j];
}

template<class Key, class Mask>
void pack(const int8_t* W, int K, int N, int block_width,
          std::vector<BlockMetadata>& blocks, std::vector<Slot<Mask>>& slots,
          std::vector<uint16_t>& rows) {
    struct KeyedRow {
        Key signed_key;
        uint16_t row;
    };
    std::vector<KeyedRow> keyed;
    keyed.reserve(K);
    for (int c0 = 0; c0 < N; c0 += block_width) {
        const int width = std::min(block_width, N - c0);
        BlockMetadata block{rows.size(), slots.size(), 0, width};
        keyed.clear();
        for (int r = 0; r < K; ++r) {
            // Normalize the highest nonzero column to +1. The low bit of
            // signed_key orders P before -P within the resulting group.
            Key key = 0;
            bool opposite = false;
            for (int j = width - 1; j >= 0; --j) {
                const int8_t w = W[size_t(r) * N + c0 + j];
                if (key == 0 && w != 0) opposite = w < 0;
                const int digit_weight = opposite ? -w : w;
                key = 3 * key + (digit_weight == 1 ? 1u : digit_weight == -1 ? 2u : 0u);
            }
            if (key)
                keyed.push_back({(key << 1) | Key(opposite), static_cast<uint16_t>(r)});
        }
        std::sort(keyed.begin(), keyed.end(), [](const KeyedRow& a, const KeyedRow& b) {
            return a.signed_key < b.signed_key;
        });

        for (size_t i = 0; i < keyed.size();) {
            const size_t start = i;
            const Key group = keyed[i].signed_key >> 1;
            // Append the two orientations consecutively. Either may be absent.
            while (i < keyed.size() && keyed[i].signed_key == (group << 1))
                rows.push_back(keyed[i++].row);
            const size_t split = i;
            while (i < keyed.size() && keyed[i].signed_key == ((group << 1) | Key(1)))
                rows.push_back(keyed[i++].row);

            Slot<Mask> slot{static_cast<uint16_t>(split - start),
                            static_cast<uint16_t>(i - split), 0, 0};
            Key key = group;
            for (int j = 0; j < width; ++j, key /= 3) {
                const unsigned digit = key % 3;
                if (digit == 1) slot.pos_mask |= Mask{1} << j;
                if (digit == 2) slot.neg_mask |= Mask{1} << j;
            }
            if (slot.len == 0) {
                // A lone -P uses its actual masks and needs no extra subtraction.
                std::swap(slot.len, slot.opposite_len);
                std::swap(slot.pos_mask, slot.neg_mask);
            }

            slots.push_back(slot);
        }
        block.num_slots = static_cast<int>(slots.size() - block.slot);
        blocks.push_back(block);
    }
}

} // namespace spr::v9
