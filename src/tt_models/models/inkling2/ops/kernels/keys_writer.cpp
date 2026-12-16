// Stores a head's keys or values of every lane in the cache, row by row like store.cpp, from tiles of the live rows.
// compile-time args: heads.hpp's, then [PARTS, HEADS] + accessors (cache, parts, pages)
// runtime args: [cache, parts, pages, page of lane 0, head]
#include "api/dataflow/dataflow_api.h"
#include "heads.hpp"
#include "paged.hpp"
#include "rows.hpp"

constexpr uint32_t PARTS = get_compile_time_arg_val(3);
constexpr uint32_t HEADS = get_compile_time_arg_val(4);
constexpr auto dst_args = TensorAccessorArgs<5>();
constexpr auto part_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
constexpr auto page_args = TensorAccessorArgs<part_args.next_compile_time_args_offset()>();
// A bfp8 tile holds an exponent byte per face row, and then 16 mantissa bytes per face row. CB_OUT has whole tiles too,
// because the packer loses a row of block floats in tiles of 16 rows or less.
constexpr uint32_t BYTES = 1088, EXPONENTS = 64;

using Bytes = volatile tt_l1_ptr uint8_t*;
using Words = volatile tt_l1_ptr uint32_t*;

void copy_row(uint32_t from, uint32_t from_row, uint32_t to, uint32_t to_row) {
    for (uint32_t side = 0; side < 2; ++side) {
        const uint32_t a = side * 16 + from_row;  // at most 16 rows are live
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
    const auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(0), BYTES);
    const auto s_parts = TensorAccessor(part_args, get_arg_val<uint32_t>(1));
    const auto s_pages = TensorAccessor(page_args, get_arg_val<uint32_t>(2));
    const uint32_t first_page = get_arg_val<uint32_t>(3), head = get_arg_val<uint32_t>(4);
    const uint32_t old = get_write_ptr(CB_OLD), parts_at = get_write_ptr(CB_PARTS_W);
    noc_async_read(s_parts.get_noc_addr(0), parts_at, PARTS * sizeof(Part));
    noc_async_read_barrier();
    volatile tt_l1_ptr Part* parts = reinterpret_cast<volatile tt_l1_ptr Part*>(parts_at);
    for (uint32_t i = 0; i < PARTS; ++i) {
        volatile tt_l1_ptr Part& part = parts[i];
        const uint32_t n = part.count, to = part.to;
        if (n == 0) {
            continue;
        }
        const uint32_t end = part.position + (to + n - 1) / 32 + 1;
        const uint32_t pages =
            read_table(s_pages, first_page + part.lane, part.position, end, get_write_ptr(CB_PAGES));
        noc_async_read_barrier();
        for (uint32_t done = 0; done < n;) {
            const uint32_t place = (to + done) % 32, left = n - done, size = left < 32 - place ? left : 32 - place;
            const uint32_t page = cache_page(pages, HEADS, head, part.position + (to + done) / 32, DT);
            if (place == 0) {
                for (uint32_t w = 0; w < DT * BYTES / 4; ++w) {
                    reinterpret_cast<Words>(old)[w] = 0;
                }
            } else {
                for (uint32_t d = 0; d < DT; ++d) {
                    noc_async_read(dst.get_noc_addr(page + d), old + d * BYTES, BYTES);
                }
                noc_async_read_barrier();
            }
            cb_wait_front(CB_OUT, DT);
            const uint32_t l1 = get_read_ptr(CB_OUT);
            for (uint32_t d = 0; d < DT; ++d) {
                for (uint32_t r = 0; r < size; ++r) {
                    copy_row(l1 + d * BYTES, part.from + done + r, old + d * BYTES, place + r);
                }
                // The NoC may read L1 before the last stores arrive there.
                (void)reinterpret_cast<Words>(old + d * BYTES + EXPONENTS)[0];
                noc_async_write(old + d * BYTES, dst.get_noc_addr(page + d), BYTES);
            }
            noc_async_write_barrier();
            done += size;
        }
    }
}
