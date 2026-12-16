// The plan of the prefetcher (ops/prefetch.py).
#pragma once
#include <cstdint>

constexpr uint32_t BANKS = get_compile_time_arg_val(0);
constexpr uint32_t STRIDE = get_compile_time_arg_val(1);
constexpr uint32_t SLOT = get_compile_time_arg_val(2);  // tiles
constexpr uint32_t RING_SLOTS = get_compile_time_arg_val(3);
constexpr uint32_t W_TILE = get_compile_time_arg_val(4);
constexpr uint32_t ITEMS = get_compile_time_arg_val(5);
constexpr uint32_t SHAPES = get_compile_time_arg_val(6);
constexpr uint32_t SLOT_BYTES = SLOT * W_TILE;
constexpr uint32_t CB_SLOTS = 0;
constexpr uint32_t WORKERS = STRIDE / BANKS;
constexpr uint32_t CB_UNITS = 1;  // parts of the units of guessed experts
constexpr uint32_t CB_NUMBER = 2;  // of each part: p + HELD_PARTS * (worker + WORKERS * slot); END after the last guess
constexpr uint32_t END = 0xFFFFFFFF;
#ifdef GUESS_K
constexpr uint32_t PART_BYTES = HELD_BYTES / HELD_PARTS;
#endif

template <uint32_t N = 0>
FORCE_INLINE void shape_of(uint32_t index, uint32_t& tiles, uint32_t& shards) {
    if constexpr (N < SHAPES) {
        if (index == N) {
            tiles = get_compile_time_arg_val(7 + 2 * N);
            shards = get_compile_time_arg_val(8 + 2 * N);
        } else {
            shape_of<N + 1>(index, tiles, shards);
        }
    }
}

// Calls f(worker, address, tiles) for the slots of a bank in the order in which they travel. The plan
// starts at runtime argument `arg`. Worker w of the bank gets every WORKERS-th shard of the bank.
template <typename F>
FORCE_INLINE void for_each_slot(uint32_t bank, uint32_t arg, F&& f) {
    for (uint32_t i = 0; i < ITEMS; ++i, arg += 2) {
        uint32_t shard_tiles = 0, shards = 0;
        shape_of(get_arg_val<uint32_t>(arg + 1), shard_tiles, shards);
        const uint32_t addr = get_arg_val<uint32_t>(arg);
        const uint32_t count = shards > bank ? (shards - bank + BANKS - 1) / BANKS : 0;
        const uint32_t per_shard = (shard_tiles + SLOT - 1) / SLOT;
        const uint32_t most = (count + WORKERS - 1) / WORKERS * per_shard;
        for (uint32_t k = 0; k < most; ++k) {
            const uint32_t s = k % per_shard;
            const uint32_t tiles = shard_tiles - s * SLOT < SLOT ? shard_tiles - s * SLOT : SLOT;
            for (uint32_t w = 0; w < WORKERS; ++w) {
                const uint32_t shard = w + WORKERS * (k / per_shard);
                if (shard < count) {
                    f(w, addr + (shard * shard_tiles + s * SLOT) * W_TILE, tiles);
                }
            }
        }
    }
}
