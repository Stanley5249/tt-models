// Writes the keys or values of a pass into the rings of their sequences, row by row.
// A bfp8 tile holds an exponent byte per face row, then 16 mantissa bytes per face row, so rows can be
// replaced without conversion. Every tile of a ring has one writer. Its first row clears the tile, because the
// mask of the attention cannot hide an infinity that the memory held before.
// compile-time args: [TILE_BYTES, DT, RING, CB, CB_PARTS, PARTS, HEADS] + accessors (source, cache, parts)
// runtime args: [source, cache, parts, tile rows of the pass, first (head, part), count]
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"

constexpr uint32_t BYTES = get_compile_time_arg_val(0);
constexpr uint32_t DT = get_compile_time_arg_val(1);
constexpr uint32_t RING = get_compile_time_arg_val(2);
constexpr uint32_t CB = get_compile_time_arg_val(3);
constexpr uint32_t CB_PARTS = get_compile_time_arg_val(4);
constexpr uint32_t PARTS = get_compile_time_arg_val(5);
constexpr uint32_t HEADS = get_compile_time_arg_val(6);
constexpr auto src_args = TensorAccessorArgs<7>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
constexpr auto part_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
constexpr uint32_t EXPONENTS = 64;

using Bytes = volatile tt_l1_ptr uint8_t*;
using Words = volatile tt_l1_ptr uint32_t*;

void copy_row(uint32_t from, uint32_t from_row, uint32_t to, uint32_t to_row) {
    for (uint32_t side = 0; side < 2; ++side) {
        const uint32_t a = ((from_row >> 4) * 2 + side) * 16 + (from_row & 15);
        const uint32_t b = ((to_row >> 4) * 2 + side) * 16 + (to_row & 15);
        reinterpret_cast<Bytes>(to)[b] = reinterpret_cast<Bytes>(from)[a];
        Words source = reinterpret_cast<Words>(from + EXPONENTS + a * 16);
        Words target = reinterpret_cast<Words>(to + EXPONENTS + b * 16);
        for (uint32_t w = 0; w < 4; ++w) {
            target[w] = source[w];
        }
    }
}

void kernel_main() {
    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0), BYTES);
    const auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(1), BYTES);
    const auto s_parts = TensorAccessor(part_args, get_arg_val<uint32_t>(2), PARTS * sizeof(Part));
    const uint32_t rows = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t count = get_arg_val<uint32_t>(5);
    const uint32_t l1 = get_write_ptr(CB), old = l1 + DT * BYTES;
    const uint32_t parts_at = get_write_ptr(CB_PARTS);
    noc_async_read(s_parts.get_noc_addr(0), parts_at, PARTS * sizeof(Part));
    noc_async_read_barrier();
    volatile tt_l1_ptr Part* parts = reinterpret_cast<volatile tt_l1_ptr Part*>(parts_at);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t head = u / PARTS;
        volatile tt_l1_ptr Part& part = parts[u % PARTS];
        const uint32_t n = part.count;
        if (n == 0) {
            continue;
        }
        const bool whole = n == 32, fresh = part.to == 0;
        const uint32_t from = (head * rows + part.tile) * DT;
        const uint32_t to = ((part.slot * HEADS + head) * RING + part.position % RING) * DT;
        for (uint32_t d = 0; d < DT; ++d) {
            noc_async_read(src.get_noc_addr(from + d), l1 + d * BYTES, BYTES);
            if (!whole && !fresh) {
                noc_async_read(dst.get_noc_addr(to + d), old + d * BYTES, BYTES);
            }
        }
        for (uint32_t w = 0; w < DT * BYTES / 4 && !whole && fresh; ++w) {
            reinterpret_cast<Words>(old)[w] = 0;
        }
        noc_async_read_barrier();
        for (uint32_t d = 0; d < DT && !whole; ++d) {
            for (uint32_t r = 0; r < n; ++r) {
                copy_row(l1 + d * BYTES, part.from + r, old + d * BYTES, part.to + r);
            }
        }
        for (uint32_t d = 0; d < DT; ++d) {
            noc_async_write((whole ? l1 : old) + d * BYTES, dst.get_noc_addr(to + d), BYTES);
        }
        noc_async_write_barrier();
    }
}
