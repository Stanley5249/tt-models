// Prefill attention: queries, the diagonal of r, the distance table, sinks and keys (see attend.hpp).
// compile-time args: attend.hpp's, then [RING, TILE_BYTES of keys and table] + accessors (q, r, sink, k, table)
// runtime args: [q, r, sink, k, table, first page of the slot, position tile, rows, heads, first unit, units]
#include "api/dataflow/dataflow_api.h"
#include "attend.hpp"

constexpr uint32_t RING = get_compile_time_arg_val(6);  // key tiles of a head's cache
constexpr uint32_t KB = get_compile_time_arg_val(7);
constexpr auto q_args = TensorAccessorArgs<8>();
constexpr auto r_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto s_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
constexpr auto k_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
constexpr uint32_t BF16 = 2048;
constexpr uint32_t FACE = 512;

using Words = volatile tt_l1_ptr uint32_t*;

FORCE_INLINE Words words(uint32_t address) { return reinterpret_cast<Words>(address); }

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
    const uint32_t slot = get_arg_val<uint32_t>(5);
    const uint32_t position = get_arg_val<uint32_t>(6);
    const uint32_t rows = get_arg_val<uint32_t>(7);
    const uint32_t first = get_arg_val<uint32_t>(9);
    const uint32_t units = get_arg_val<uint32_t>(10);

    cb_reserve_back(CB_TABLE, NEAR_IN * WINDOW);
    uint32_t at = get_write_ptr(CB_TABLE);
    for (uint32_t t = 0; t < NEAR_IN * WINDOW; ++t, at += KB) {
        noc_async_read(s_t.get_noc_addr(t), at, KB);
    }
    prepare_diagonal(get_write_ptr(CB_X));
    noc_async_read_barrier();
    cb_push_back(CB_TABLE, NEAR_IN * WINDOW);

    const uint32_t scratch = get_write_ptr(CB_R);
    for (uint32_t u = first; u < first + units; ++u) {
        const uint32_t kv = u / rows, row = u % rows;
        cb_reserve_back(CB_Q, HEADS * DT);
        cb_reserve_back(CB_X, HEADS * NEAR_IN);
        cb_reserve_back(CB_SINK, HEADS);
        const uint32_t q = get_write_ptr(CB_Q), x = get_write_ptr(CB_X), s = get_write_ptr(CB_SINK);
        for (uint32_t h = 0; h < HEADS; ++h) {
            const uint32_t head_row = (kv * HEADS + h) * rows + row;
            for (uint32_t d = 0; d < DT; ++d) {
                noc_async_read(s_q.get_noc_addr(head_row * DT + d), q + (h * DT + d) * BF16, BF16);
            }
            noc_async_read(s_r.get_noc_addr(head_row), scratch + h * BF16, BF16);
            noc_async_read(s_s.get_noc_addr(head_row), scratch + (HEADS + h) * BF16, BF16);
        }
        noc_async_read_barrier();
        for (uint32_t h = 0; h < HEADS; ++h) {
            const uint32_t r = scratch + h * BF16, sink = scratch + (HEADS + h) * BF16;
            for (uint32_t i = 0; i < 32; ++i) {
                // r fills the left faces, one face row of 32 bytes per query
                const uint32_t below = i >> 4, line = (i & 15) * 32;
                Words from = words(r + 2 * below * FACE + line);
                Words to = words(x + (h * NEAR_IN + i / 2) * BF16 + (2 * below + (i & 1)) * FACE + line);
                for (uint32_t w = 0; w < 8; ++w) {
                    to[w] = from[w];
                }
                const uint32_t one = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sink + 2 * below * FACE + line);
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

        const Keys keys = keys_of(position + row);
        for (uint32_t k = keys.lo; k < keys.hi;) {
            const uint32_t end = chunk_end(keys, k);
            cb_reserve_back(CB_K, DT * CHUNK);
            const uint32_t l1 = get_write_ptr(CB_K);
            for (uint32_t j = k; j < end; ++j) {
                const uint32_t page = slot + (kv * RING + j % RING) * DT;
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
