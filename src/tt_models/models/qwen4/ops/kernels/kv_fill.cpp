// KV fill: the K or V rows of a prefill pass into a lane's paged cache [blocks, 1, 64, 256], in BF16, BFP8 or BFP4.
//
// Row i of the pass t [1, 1, T, 256] (bf16 TILE, DRAM) goes to position first + i, for i < n, through the lane's page
// table. Each core takes a range of the positions' tile rows of 32; a cache tile row that the pass covers only in part
// is read first, so the rows around the pass keep their values. The positions are runtime args, so one program serves
// every pass of T rows.
//
// The two data movement RISCs of a core run this kernel, one per half of the head dim (4 tile columns each).
// compile-time args: [PAGE, ROW, EXP, MBITS, TABLE_BYTES, HALF, REGION] + accessors (t, cache, table)
// runtime args: [t, cache, table, first, n, tile row from, tile row to]
#include "api/dataflow/dataflow_api.h"
#include "bfp_rows.hpp"

constexpr uint32_t PAGE = get_compile_time_arg_val(0);  // bytes of a cache tile
constexpr uint32_t ROW = get_compile_time_arg_val(1);  // bytes of a face row's values: 32, 16 or 8
constexpr uint32_t EXP = get_compile_time_arg_val(2);  // bytes of shared exponents before them: 0 or 64
constexpr uint32_t MBITS = get_compile_time_arg_val(3);  // BFP mantissa bits: 7 or 3
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(4);  // the lane's table row, a multiple of 32
constexpr uint32_t HALF = get_compile_time_arg_val(5);
constexpr uint32_t REGION = get_compile_time_arg_val(6);  // L1 bytes of each RISC's stage
constexpr auto t_args = TensorAccessorArgs<7>();
constexpr auto cache_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
constexpr uint32_t CB = 0;
constexpr uint32_t COLS = 4;  // tile columns per RISC
constexpr uint32_t ALL_COLS = 8;
constexpr uint32_t BLOCK = 64;
constexpr uint32_t IN_TILE = 2048;  // a bf16 tile of t
constexpr uint32_t IN_FACE = 512;

void kernel_main() {
    const uint32_t t_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t table_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t n = get_arg_val<uint32_t>(4);
    const uint32_t from = get_arg_val<uint32_t>(5);
    const uint32_t to = get_arg_val<uint32_t>(6);
    const auto src = TensorAccessor(t_args, t_addr, IN_TILE);
    const auto cache = TensorAccessor(cache_args, cache_addr, PAGE);
    const auto table = TensorAccessor(table_args, table_addr, TABLE_BYTES);

    // L1: 32 bytes of the table row, COLS cache tiles, then two tile rows of t's COLS columns
    const uint32_t base = get_write_ptr(CB) + HALF * REGION;
    const uint32_t entry_l1 = base;
    const uint32_t tiles = base + 32;
    const uint32_t in = tiles + COLS * PAGE;
    volatile tt_l1_ptr uint32_t* entry = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(entry_l1);

    for (uint32_t pt = from; pt < to; ++pt) {
        const uint32_t lo = pt * 32 > first ? pt * 32 : first;
        const uint32_t hi = pt * 32 + 32 < first + n ? pt * 32 + 32 : first + n;
        const uint32_t bi = pt * 32 / BLOCK;
        if (lo >= hi || bi * 4 >= TABLE_BYTES) {
            continue;
        }
        noc_async_read(table.get_noc_addr(0) + (bi * 4 & ~31u), entry_l1, 32);
        noc_async_read_barrier();
        const uint32_t key = 2 * entry[bi % 8] + pt % 2;  // the cache tile row
        const uint32_t tile0 = key * ALL_COLS + HALF * COLS;
        if (hi - lo < 32) {
            for (uint32_t c = 0; c < COLS; ++c) {
                noc_async_read(cache.get_noc_addr(tile0 + c), tiles + c * PAGE, PAGE);
            }
        }
        // the tile rows of t that hold rows lo - first .. hi - 1 - first: one or two
        const uint32_t t0 = (lo - first) / 32;
        const uint32_t t1 = (hi - 1 - first) / 32;
        for (uint32_t r = t0; r <= t1; ++r) {
            for (uint32_t c = 0; c < COLS; ++c) {
                noc_async_read(
                    src.get_noc_addr(r * ALL_COLS + HALF * COLS + c), in + ((r - t0) * COLS + c) * IN_TILE, IN_TILE);
            }
        }
        noc_async_read_barrier();
        for (uint32_t p = lo; p < hi; ++p) {
            const uint32_t i = p - first;
            const uint32_t r = i % 32;
            const uint32_t rr = p % 32;
            for (uint32_t c = 0; c < COLS; ++c) {
                const uint32_t tile = in + ((i / 32 - t0) * COLS + c) * IN_TILE;
                for (uint32_t h = 0; h < 2; ++h) {
                    bfp_rows::put_row<ROW, EXP, MBITS>(
                        tile + ((r >> 4) * 2 + h) * IN_FACE + (r & 15) * 32,
                        tiles + c * PAGE,
                        (rr >> 4) * 2 + h,
                        rr & 15);
                }
            }
        }
        for (uint32_t c = 0; c < COLS; ++c) {
            noc_async_write(tiles + c * PAGE, cache.get_noc_addr(tile0 + c), PAGE);
        }
        noc_async_write_barrier();
    }
}
