// Queries, the diagonal of r, the distance table, sinks and keys (see attend.hpp).
// compile-time args: attend.hpp's, then [TILE_BYTES of keys and table, KV_HEADS, TABLE_ROWS, WHOLE_PART]
//   + accessors (q, r, sink, k, table, parts, pages)
// With ROW_TILES, q holds the queries and then r, sink is the tensor of all projections, and two more compile-time args
// follow the accessors: the first pages of the sinks and of the gates in it.
// runtime args: [q, r, sink, k, table, parts, pages, tile rows of the pass, unit, shard, page of lane 0]
#include "api/dataflow/dataflow_api.h"
#include "attend.hpp"
#include "paged.hpp"
#include "rows.hpp"

constexpr uint32_t KB = get_compile_time_arg_val(10);
constexpr uint32_t KV_HEADS = get_compile_time_arg_val(11);
constexpr uint32_t TABLE_ROWS = get_compile_time_arg_val(12);  // tiles of r in the stored table, before the mask
constexpr bool WHOLE_PART = get_compile_time_arg_val(13) == 1;  // every query reads what the part's last one does
constexpr auto q_args = TensorAccessorArgs<14>();
constexpr auto r_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto s_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
constexpr auto k_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
constexpr auto part_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto page_args = TensorAccessorArgs<part_args.next_compile_time_args_offset()>();
constexpr uint32_t BF16 = 64 * TILE_H;                           // bytes of a tile in the buffers
constexpr uint32_t HALF = TILE_H == 32 ? 512 : BF16 / 2;         // and of a face

using Words = volatile tt_l1_ptr uint32_t*;

FORCE_INLINE Words words(uint32_t address) { return reinterpret_cast<Words>(address); }

FORCE_INLINE void copy32(uint32_t from, uint32_t to) {
    for (uint32_t w = 0; w < 8; ++w) {
        words(to)[w] = words(from)[w];
    }
}

void kernel_main() {
#ifdef ROW_TILES
    constexpr uint32_t PAGE = ROW_TILES * 64;
#else
    constexpr uint32_t PAGE = BF16;
#endif
    const auto s_q = TensorAccessor(q_args, get_arg_val<uint32_t>(0), PAGE);
#ifndef ROW_TILES
    const auto s_r = TensorAccessor(r_args, get_arg_val<uint32_t>(1), PAGE);
#endif
    const auto s_s = TensorAccessor(s_args, get_arg_val<uint32_t>(2), PAGE);
    const auto s_k = TensorAccessor(k_args, get_arg_val<uint32_t>(3), KB);
    const auto s_t = TensorAccessor(t_args, get_arg_val<uint32_t>(4), KB);
    const auto s_parts = TensorAccessor(part_args, get_arg_val<uint32_t>(5));
    const auto s_pages = TensorAccessor(page_args, get_arg_val<uint32_t>(6));
    const uint32_t rows = get_arg_val<uint32_t>(7);
    const uint32_t unit = get_arg_val<uint32_t>(8);
    const uint32_t shard = get_arg_val<uint32_t>(9);
    const uint32_t first_page = get_arg_val<uint32_t>(10);

    // The compute kernel and the writer read the parts too.
    cb_reserve_back(CB_PARTS, 1);
    const uint32_t parts_at = get_write_ptr(CB_PARTS);
    noc_async_read(s_parts.get_noc_addr(0), parts_at, PARTS * sizeof(Part));
    noc_async_read_barrier();
    cb_push_back(CB_PARTS, 1);
    const uint32_t kv = unit / PARTS;
    volatile tt_l1_ptr Part& part = reinterpret_cast<volatile tt_l1_ptr Part*>(parts_at)[unit % PARTS];
    const uint32_t n = part.count, from = part.from, to = part.to;
    if (n == 0) {
        return;
    }
    const Keys keys = keys_of(part.position, to, n, shard);
    if (keys.lo == keys.hi) {
        return;
    }
    const uint32_t pages = read_table(s_pages, first_page + part.lane, keys.lo, keys.hi, get_write_ptr(CB_PAGES));

    // Only the table's part that this job needs.
    cb_reserve_back(CB_TABLE, NEAR_IN * WINDOW);
    const uint32_t place = PREFILL ? 0 : to / 2;  // the first tile of r's rows
    if (keys.hi > keys.near) {
        const uint32_t first = (keys.lo > keys.near ? keys.lo : keys.near) - keys.column0;
        const uint32_t end = keys.hi - keys.column0;
        for (uint32_t i = 0; i < NEAR_IN; ++i) {
            const uint32_t row = i < RT ? place + i : TABLE_ROWS + i - RT;
            for (uint32_t c = first; c < end; ++c) {
                noc_async_read(s_t.get_noc_addr(row * WINDOW + c), get_write_ptr(CB_TABLE) + (i * WINDOW + c) * KB, KB);
            }
        }
    }
    cb_reserve_back(CB_Q, HEADS * DT);
    cb_reserve_back(CB_X, HEADS * NEAR_IN);
    cb_reserve_back(CB_SINK, HEADS);
    const uint32_t q = get_write_ptr(CB_Q), x = get_write_ptr(CB_X), s = get_write_ptr(CB_SINK);
    for (uint32_t done = 0; done < HEADS * NEAR_IN * BF16; done += MEM_ZEROS_SIZE) {
        const uint32_t left = HEADS * NEAR_IN * BF16 - done;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), x + done, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
#ifdef ROW_TILES
    constexpr uint32_t SINKS = get_compile_time_arg_val(page_args.next_compile_time_args_offset());
    constexpr uint32_t GATES = get_compile_time_arg_val(page_args.next_compile_time_args_offset() + 1);
    const uint32_t heads = rows;  // of the chip
    // The rows of this part start at row `from` of the tensors' tiles, and at row 0 of the buffers'.
    const auto half = [&](uint32_t side) { return side * PAGE / 2 + from * 32; };
    noc_async_read_barrier();  // the zeros
    for (uint32_t h = 0; h < HEADS; ++h) {
        const uint32_t head = kv * HEADS + h, diagonal = x + h * NEAR_IN * BF16;
        for (uint32_t side = 0; side < 2; ++side) {
            for (uint32_t d = 0; d < DT; ++d) {
                noc_async_read(s_q.get_noc_addr(head * DT + d, half(side)), q + (h * DT + d) * BF16 + side * HALF, n * 32);
            }
            if (shard == 0) {
                for (uint32_t d = 0; d < DT; ++d) {
                    noc_async_read(
                        s_s.get_noc_addr(GATES + head * DT + d, half(side)),
                        get_write_ptr(CB_GATE) + (h * DT + d) * BF16 + side * HALF,
                        n * 32);
                }
            }
        }
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t column = to + j - 2 * place;  // in faces
            noc_async_read(
                s_q.get_noc_addr(heads * DT + head, half(0) + j * 32),
                diagonal + column / 2 * BF16 + (column & 1) * HALF + j * 32,
                32);
            const uint32_t one = to + (WHOLE_PART ? n - 1 : j);
            const uint32_t face = diagonal + (RT + one / 32) * BF16 + (one >> 4 & 1) * HALF + j * 32;
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(face)[one & 15] = 0x3F80;
        }
        if (shard == 0) {
            noc_async_read(s_s.get_noc_addr(SINKS + head, half(0)), s + h * BF16, n * 32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_TABLE, NEAR_IN * WINDOW);
    for (uint32_t h = 0; h < HEADS && shard == 0; ++h) {
        // the sink of a row to all of its columns
        for (uint32_t j = 0; j < n; ++j) {
            Words left = words(s + h * BF16 + j * 32), right = left + HALF / 4;
            const uint32_t value = left[0] & 0xFFFF;
            for (uint32_t w = 0; w < 8; ++w) {
                left[w] = right[w] = value << 16 | value;
            }
        }
    }
    cb_push_back(CB_GATE, HEADS * DT);
#else
    const uint32_t scratch = get_write_ptr(CB_R), scratch_q = scratch + 2 * HEADS * BF16;
    for (uint32_t h = 0; h < HEADS; ++h) {
        const uint32_t head_row = (kv * HEADS + h) * rows + part.tile;
        for (uint32_t d = 0; d < DT; ++d) {
            noc_async_read(s_q.get_noc_addr(head_row * DT + d), (PREFILL ? q : scratch_q) + (h * DT + d) * BF16, BF16);
        }
        noc_async_read(s_r.get_noc_addr(head_row), scratch + h * BF16, BF16);
        noc_async_read(s_s.get_noc_addr(head_row), scratch + (HEADS + h) * BF16, BF16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_TABLE, NEAR_IN * WINDOW);
    for (uint32_t h = 0; h < HEADS; ++h) {
        const uint32_t r = scratch + h * BF16, sink = scratch + (HEADS + h) * BF16, diagonal = x + h * NEAR_IN * BF16;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t source = row16(from + j);
            const uint32_t row = PREFILL ? to + j : j;                 // in the tiles of the queries
            const uint32_t column = to + j - 2 * place;                // of r, in faces
            const uint32_t below = row >> 4, line = (row & 15) * 32;
            if (!PREFILL) {
                for (uint32_t d = 0; d < 2 * DT; ++d) {
                    const uint32_t at = (h * DT + d / 2) * BF16 + (d & 1) * HALF;
                    copy32(scratch_q + at + source, q + at + row16(row));
                }
            }
            copy32(r + source, diagonal + column / 2 * BF16 + (2 * below + (column & 1)) * HALF + line);
            const uint32_t one = to + (WHOLE_PART ? n - 1 : j);
            const uint32_t face = diagonal + (RT + one / 32) * BF16 + (2 * below + (one >> 4 & 1)) * HALF + line;
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(face)[one & 15] = 0x3F80;
            const uint32_t value = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sink + source);
            Words left = words(s + h * BF16 + 2 * below * HALF + line), right = left + HALF / 4;
            for (uint32_t w = 0; w < 8; ++w) {
                left[w] = right[w] = value << 16 | value;
            }
        }
    }
#endif
    cb_push_back(CB_Q, HEADS * DT);
    cb_push_back(CB_X, HEADS * NEAR_IN);
    cb_push_back(CB_SINK, HEADS);

    for (uint32_t k = keys.lo; k < keys.hi;) {
        const uint32_t end = chunk_end(keys, k);
        cb_reserve_back(CB_K, DT * CHUNK);
        const uint32_t l1 = get_write_ptr(CB_K);
        for (uint32_t j = k; j < end; ++j) {
            const uint32_t page = cache_page(pages, KV_HEADS, kv, j, DT);
            for (uint32_t d = 0; d < DT; ++d) {
                noc_async_read(s_k.get_noc_addr(page + d), l1 + (d * CHUNK + j - k) * KB, KB);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_K, DT * CHUNK);
        k = end;
    }
}
