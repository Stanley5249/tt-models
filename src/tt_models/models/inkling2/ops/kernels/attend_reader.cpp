// Prefill attention: queries, the diagonal of r, the distance table, sinks and keys (see attend.hpp).
// compile-time args: attend.hpp's, then [RING, TILE_BYTES of keys and table, PARTS, KV_HEADS]
//   + accessors (q, r, sink, k, table, parts)
// runtime args: [q, r, sink, k, table, parts, tile rows of the pass, first unit, units]
// A unit is a key/value head and a part of the pass (rows.hpp).
#include "api/dataflow/dataflow_api.h"
#include "attend.hpp"
#include "rows.hpp"

constexpr uint32_t RING = get_compile_time_arg_val(7);  // key tiles of a head's cache
constexpr uint32_t KB = get_compile_time_arg_val(8);
constexpr uint32_t PARTS = get_compile_time_arg_val(9);
constexpr uint32_t KV_HEADS = get_compile_time_arg_val(10);
constexpr auto q_args = TensorAccessorArgs<11>();
constexpr auto r_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto s_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
constexpr auto k_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
constexpr auto part_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr uint32_t BF16 = 2048;
constexpr uint32_t FACE = 512;
constexpr uint32_t TABLE_ROWS = 16;  // tiles of r in the stored table, before the mask

using Words = volatile tt_l1_ptr uint32_t*;

FORCE_INLINE Words words(uint32_t address) { return reinterpret_cast<Words>(address); }

FORCE_INLINE void copy32(uint32_t from, uint32_t to) {
    for (uint32_t w = 0; w < 8; ++w) {
        words(to)[w] = words(from)[w];
    }
}

// Clears the diagonal tiles and writes the identities. Every unit then overwrites the same diagonal.
void prepare_diagonal(uint32_t base) {
    for (uint32_t h = 0; h < HEADS; ++h) {
        const uint32_t head = base + h * NEAR_IN * BF16;
        for (uint32_t w = 0; w < NEAR_IN * BF16 / 4; ++w) {
            words(head)[w] = 0;
        }
        const uint32_t identity = head + RT * BF16;
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t face = i < 16 ? 0 : 3;
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(identity + face * FACE)[(i & 15) * 17] = 0x3F80;
        }
    }
}

void kernel_main() {
    const auto s_q = TensorAccessor(q_args, get_arg_val<uint32_t>(0), BF16);
    const auto s_r = TensorAccessor(r_args, get_arg_val<uint32_t>(1), BF16);
    const auto s_s = TensorAccessor(s_args, get_arg_val<uint32_t>(2), BF16);
    const auto s_k = TensorAccessor(k_args, get_arg_val<uint32_t>(3), KB);
    const auto s_t = TensorAccessor(t_args, get_arg_val<uint32_t>(4), KB);
    const auto s_parts = TensorAccessor(part_args, get_arg_val<uint32_t>(5), PARTS * sizeof(Part));
    const uint32_t rows = get_arg_val<uint32_t>(6);
    const uint32_t first = get_arg_val<uint32_t>(7);
    const uint32_t units = get_arg_val<uint32_t>(8);

    // The compute kernel and the writer read the parts too.
    cb_reserve_back(CB_PARTS, 1);
    const uint32_t parts_at = get_write_ptr(CB_PARTS);
    noc_async_read(s_parts.get_noc_addr(0), parts_at, PARTS * sizeof(Part));
    const auto read_table = [&](uint32_t from_row, uint32_t to_row, uint32_t count) {
        uint32_t at = get_write_ptr(CB_TABLE) + to_row * WINDOW * KB;
        for (uint32_t t = from_row * WINDOW; t < (from_row + count) * WINDOW; ++t, at += KB) {
            noc_async_read(s_t.get_noc_addr(t), at, KB);
        }
    };
    if (!SINGLE) {
        cb_reserve_back(CB_TABLE, NEAR_IN * WINDOW);
        read_table(0, 0, NEAR_IN);
    }
    prepare_diagonal(get_write_ptr(CB_X));
    noc_async_read_barrier();
    if (!SINGLE) {
        cb_push_back(CB_TABLE, NEAR_IN * WINDOW);
    }
    cb_push_back(CB_PARTS, 1);
    volatile tt_l1_ptr Part* parts = reinterpret_cast<volatile tt_l1_ptr Part*>(parts_at);

    const uint32_t scratch = get_write_ptr(CB_R), scratch_q = scratch + 2 * HEADS * BF16;
    for (uint32_t u = first; u < first + units; ++u) {
        const uint32_t kv = u / PARTS;
        volatile tt_l1_ptr Part& part = parts[u % PARTS];
        const uint32_t n = part.count, from = part.from, to = part.to, position = part.position;
        if (n == 0) {
            continue;
        }
        if (SINGLE) {
            cb_reserve_back(CB_TABLE, NEAR_IN * WINDOW);
            read_table(to / 2, 0, 1);
            read_table(TABLE_ROWS, 1, 1);
        }
        const bool whole = !SINGLE && from == to;  // the rows keep their place in the tile
        cb_reserve_back(CB_Q, HEADS * DT);
        cb_reserve_back(CB_X, HEADS * NEAR_IN);
        cb_reserve_back(CB_SINK, HEADS);
        const uint32_t q = get_write_ptr(CB_Q), x = get_write_ptr(CB_X), s = get_write_ptr(CB_SINK);
        for (uint32_t h = 0; h < HEADS; ++h) {
            const uint32_t head_row = (kv * HEADS + h) * rows + part.tile;
            for (uint32_t d = 0; d < DT; ++d) {
                noc_async_read(s_q.get_noc_addr(head_row * DT + d), (whole ? q + h * DT * BF16 : scratch_q + h * DT * BF16) + d * BF16, BF16);
            }
            noc_async_read(s_r.get_noc_addr(head_row), scratch + h * BF16, BF16);
            noc_async_read(s_s.get_noc_addr(head_row), scratch + (HEADS + h) * BF16, BF16);
        }
        noc_async_read_barrier();
        if (SINGLE) {
            cb_push_back(CB_TABLE, NEAR_IN * WINDOW);
        }
        for (uint32_t h = 0; h < HEADS; ++h) {
            const uint32_t r = scratch + h * BF16, sink = scratch + (HEADS + h) * BF16;
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t source = row16(from + j), i = SINGLE ? 0 : to + j;
                if (!whole) {
                    for (uint32_t d = 0; d < 2 * DT; ++d) {
                        const uint32_t at = (h * DT + d / 2) * BF16 + (d & 1) * FACE;
                        copy32(scratch_q + at + source, q + at + row16(i));
                    }
                }
                // r fills the left faces, one face row of 32 bytes per query
                const uint32_t below = i >> 4, line = (i & 15) * 32;
                Words from_r = words(r + source);
                if (SINGLE) {
                    // Row 0 alone stands for row `to` of the sequence's tile: its r and a 1 in its column.
                    const uint32_t tile = x + h * NEAR_IN * BF16;
                    Words mine = words(tile + (to & 1) * FACE), other = words(tile + (~to & 1) * FACE);
                    Words left = words(tile + BF16), right = words(tile + BF16 + FACE);
                    for (uint32_t w = 0; w < 8; ++w) {
                        mine[w] = from_r[w];
                        other[w] = left[w] = right[w] = 0;
                    }
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(to < 16 ? left : right)[to & 15] = 0x3F80;
                } else {
                    Words to_r = words(x + (h * NEAR_IN + i / 2) * BF16 + (2 * below + (i & 1)) * FACE + line);
                    for (uint32_t w = 0; w < 8; ++w) {
                        to_r[w] = from_r[w];
                    }
                }
                const uint32_t one = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sink + source);
                Words left = words(s + h * BF16 + 2 * below * FACE + line);
                Words right = words(s + h * BF16 + (2 * below + 1) * FACE + line);
                for (uint32_t w = 0; w < 8; ++w) {
                    left[w] = right[w] = one << 16 | one;
                }
            }
        }
        cb_push_back(CB_Q, HEADS * DT);
        cb_push_back(CB_X, HEADS * NEAR_IN);
        cb_push_back(CB_SINK, HEADS);

        const Keys keys = keys_of(position);
        for (uint32_t k = keys.lo; k < keys.hi;) {
            const uint32_t end = chunk_end(keys, k);
            cb_reserve_back(CB_K, DT * CHUNK);
            const uint32_t l1 = get_write_ptr(CB_K);
            for (uint32_t j = k; j < end; ++j) {
                const uint32_t page = ((part.slot * KV_HEADS + kv) * RING + j % RING) * DT;
                for (uint32_t d = 0; d < DT; ++d) {
                    noc_async_read(s_k.get_noc_addr(page + d), l1 + (d * CHUNK + j - k) * KB, KB);
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_K, DT * CHUNK);
            k = end;
        }
    }
}
