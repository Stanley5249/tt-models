// Values in, sums between the jobs of a unit, results out (see attend.hpp).
// compile-time args: attend.hpp's, then [TILE_BYTES of values, KV_HEADS] + accessors (v, out, pages)
// runtime args: [v, out, pages, tile rows of the pass, unit, shard, page of lane 0, x and y of job 0, 1, ...]
#include "api/dataflow/dataflow_api.h"
#include "attend.hpp"
#include "paged.hpp"
#include "rows.hpp"

static_assert(get_compile_time_arg_val(10) == 1088, "values are bfloat8_b");
constexpr uint32_t VB = get_compile_time_arg_val(10);
constexpr uint32_t KV_HEADS = get_compile_time_arg_val(11);
constexpr auto v_args = TensorAccessorArgs<12>();
constexpr auto o_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
constexpr auto page_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
constexpr uint32_t BF16 = 64 * TILE_H, F32 = 2 * BF16;             // tiles of the buffers
constexpr uint32_t FACE_F32 = TILE_H == 32 ? F32 / 4 : F32 / 2;
constexpr uint32_t DEPTH = 2;  // chunks that CB_V holds
constexpr uint32_t COORDS = 7;

void kernel_main() {
    const auto s_v = TensorAccessor(v_args, get_arg_val<uint32_t>(0), VB);
#ifdef ROW_TILES
    const auto s_o = TensorAccessor(o_args, get_arg_val<uint32_t>(1), ROW_TILES * 64);
#else
    const auto s_o = TensorAccessor(o_args, get_arg_val<uint32_t>(1), BF16);
#endif
    const auto s_pages = TensorAccessor(page_args, get_arg_val<uint32_t>(2));
    const uint32_t rows = get_arg_val<uint32_t>(3);
    const uint32_t unit = get_arg_val<uint32_t>(4);
    const uint32_t shard = get_arg_val<uint32_t>(5);
    const uint32_t first_page = get_arg_val<uint32_t>(6);

    cb_wait_front(CB_PARTS, 1);
    const uint32_t kv = unit / PARTS;
    volatile tt_l1_ptr Part& part = reinterpret_cast<volatile tt_l1_ptr Part*>(get_read_ptr(CB_PARTS))[unit % PARTS];
    const uint32_t n = part.count;
    if (n == 0) {
        return;
    }
    const Keys keys = keys_of(part.position, part.to, n, shard);
    if (keys.lo == keys.hi) {
        return;
    }
    const uint32_t pages = read_table(s_pages, first_page + part.lane, keys.lo, keys.hi, get_write_ptr(CB_PAGES_W));
    // The tiles of ones stay: the chunks of the buffer lie at fixed places.
    const uint32_t base = get_write_ptr(CB_V);
    // Every core writes them itself: one tile in DRAM would keep all of them waiting at its bank.
    volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + DT * VB);
    for (uint32_t w = 0; w < VB / 4; ++w) {
        one[w] = w < 16 ? 0x7F7F7F7F : 0x40404040;  // the exponents, then the mantissas, of a block float
    }
    // The NoC may read L1 before the last stores arrive there.
    while (one[VB / 4 - 1] != 0x40404040) {
    }
    for (uint32_t t = 1; t < DEPTH * CHUNK; ++t) {
        noc_async_read(get_noc_addr(base + DT * VB), base + (t * VT + DT) * VB, VB);
    }
    noc_async_read_barrier();  // the loop needs the page table
    for (uint32_t k = keys.lo; k < keys.hi;) {
        const uint32_t end = chunk_end(keys, k);
        cb_reserve_back(CB_V, VT * CHUNK);
        const uint32_t l1 = get_write_ptr(CB_V);
        for (uint32_t j = k; j < end; ++j) {
            const uint32_t page = cache_page(pages, KV_HEADS, kv, j, DT);
            for (uint32_t d = 0; d < DT; ++d) {
                noc_async_read(s_v.get_noc_addr(page + d), l1 + ((j - k) * VT + d) * VB, VB);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_V, VT * CHUNK);
        k = end;
    }

    // The buffers of the received sums are free from the start of the program, so a sender needs no permission.
    const uint32_t sums = get_write_ptr(CB_SUMS);
    uint32_t round = 0;
    for (; (1u << round) < SHARDS && (shard >> round & 1) == 0; ++round) {
        if (receives(shard, round, keys.jobs)) {
            cb_reserve_back(CB_SUMS, SUMS);
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(round)), 1);
            cb_push_back(CB_SUMS, SUMS);
        }
    }
    if (shard != 0) {
        const uint32_t to = shard - (1u << round);
        const uint32_t x = get_arg_val<uint32_t>(COORDS + 2 * to), y = get_arg_val<uint32_t>(COORDS + 2 * to + 1);
        // The receiver pushes only the rounds that happen, but those are its first ones.
        const uint64_t target = get_noc_addr(x, y, sums + round * SUMS * F32);
        cb_wait_front(CB_ACC, SUMS);
        const uint32_t from = get_read_ptr(CB_ACC);
        for (uint32_t t = 0; t < SUMS; ++t) {
            if (n > 16 || PREFILL) {
                noc_async_write(from + t * F32, target + t * F32, F32);
            } else {
                for (uint32_t face = 0; face < 2; ++face) {
                    const uint32_t at = t * F32 + face * FACE_F32;
                    noc_async_write(from + at, target + at, n * 64);
                }
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(round)), 1);
        noc_async_atomic_barrier();
        return;
    }

#ifdef ROW_TILES
    for (uint32_t h = 0; h < HEADS; ++h) {
        cb_wait_front(CB_OUT, (h + 1) * DT);
        for (uint32_t d = 0; d < DT; ++d) {
            const uint64_t to = s_o.get_noc_addr((kv * HEADS + h) * DT + d, part.from * 32);
            const uint32_t out = get_read_ptr(CB_OUT) + (h * DT + d) * BF16;
            for (uint32_t side = 0; side < 2; ++side) {
                noc_async_write(out + side * BF16 / 2, to + side * ROW_TILES * 32, n * 32);
            }
        }
    }
    noc_async_write_barrier();
    return;
#endif
    for (uint32_t h = 0; h < HEADS; ++h) {
        cb_wait_front(CB_OUT, (h + 1) * DT);
        const uint32_t out = get_read_ptr(CB_OUT) + h * DT * BF16;
        const uint32_t page = ((kv * HEADS + h) * rows + part.tile) * DT;
        for (uint32_t d = 0; d < DT; ++d) {
            const uint64_t to = s_o.get_noc_addr(page + d);
            if (n == 32) {
                noc_async_write(out + d * BF16, to, BF16);
                continue;
            }
            // Other lanes write the other rows of this tile. A step keeps the rows of a lane in one face.
            for (uint32_t r = 0; r < n;) {
                const uint32_t source = (PREFILL ? part.to : 0) + r, row = part.from + r;
                uint32_t run = 16 - (source & 15);
                run = run < 16 - (row & 15) ? run : 16 - (row & 15);
                run = run < n - r ? run : n - r;
                for (uint32_t side = 0; side < 2; ++side) {
                    noc_async_write(
                        out + d * BF16 + row16(source) + side * FACE16, to + row16(row) + side * FACE16, run * 32);
                }
                r += run;
            }
        }
    }
    noc_async_write_barrier();
}
