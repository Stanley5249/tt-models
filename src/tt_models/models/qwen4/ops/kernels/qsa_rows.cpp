// QSA rows: row i of the bf16 TILE tensor src [N, 128] goes to row dst[i] % 32 of tile row dst[i] / 32 of the
// indexer cache [blocks, 1, 32, 128] or of a ring, in BF16 or BFP8 (see bfp_rows.hpp). A cache tile row is read, the
// rows that land in it are written into it, and it goes back to DRAM, so consecutive rows cost one read and one write.
//
// MODE 0, the prefill passes: dst is the int32 [N] map (-1 skips the row); they write their group keys and the raw
// keys of their last, incomplete group with it, on several cores: a core writes the columns c0 .. c1 - 1 of the
// cache tile rows whose index is `part` modulo `parts`. MODE 1, a decode step: row u is the key of the group that position
// pos[u] completes (pos % 4 == 3, else none), whose block is entry pos / 64 of table row u (see qsa_compress_writer).
// compile-time args: [MODE, PAGE, ROW, EXP, MBITS, POS_BYTES, TABLE_BYTES] + accessors (src, map or pos, cache, table)
// runtime args: [src, map or pos, cache, table, n, c0, c1, part, parts]
#include "api/dataflow/dataflow_api.h"
#include "bfp_rows.hpp"

constexpr uint32_t MODE = get_compile_time_arg_val(0);
constexpr uint32_t PAGE = get_compile_time_arg_val(1);  // bytes of a cache tile
constexpr uint32_t ROW = get_compile_time_arg_val(2);
constexpr uint32_t EXP = get_compile_time_arg_val(3);
constexpr uint32_t MBITS = get_compile_time_arg_val(4);
constexpr uint32_t POS_BYTES = get_compile_time_arg_val(5);
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(6);
constexpr auto src_args = TensorAccessorArgs<7>();
constexpr auto map_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
constexpr auto cache_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
constexpr uint32_t IN_TILE = 2048;
constexpr uint32_t IN_FACE = 512;
constexpr uint32_t COLS = 4;  // tiles across the key dim
constexpr uint32_t CB = 0;

constexpr uint32_t up32(uint32_t x) { return (x + 31) & ~31u; }

// the byte offset of face row r (of its upper or lower face pair) in a bf16 tile
FORCE_INLINE uint32_t row_offset(uint32_t r) { return ((r & 31) >> 4) * 2 * IN_FACE + (r & 15) * 32; }

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t map_addr = get_arg_val<uint32_t>(1);
    const uint32_t cache_addr = get_arg_val<uint32_t>(2);
    const uint32_t table_addr = get_arg_val<uint32_t>(3);
    const uint32_t N = get_arg_val<uint32_t>(4);
    const uint32_t c0 = get_arg_val<uint32_t>(5);
    const uint32_t c1 = get_arg_val<uint32_t>(6);
    const uint32_t part = get_arg_val<uint32_t>(7);
    const uint32_t parts = get_arg_val<uint32_t>(8);
    const uint32_t MAP_BYTES = MODE == 0 ? N * 4 : POS_BYTES;
    const auto src = TensorAccessor(src_args, src_addr, IN_TILE);
    const auto map = TensorAccessor(map_args, map_addr, MAP_BYTES);
    const auto cache = TensorAccessor(cache_args, cache_addr, PAGE);
    const auto table = TensorAccessor(table_args, table_addr, TABLE_BYTES);
    // L1: the map or positions, 32 bytes of a table row, a tile row of src, then a tile row of the cache
    const uint32_t stage = get_write_ptr(CB);
    const uint32_t entry_l1 = stage + up32(MAP_BYTES);
    const uint32_t rows = entry_l1 + 32;
    const uint32_t tiles = rows + COLS * IN_TILE;
    noc_async_read(map.get_noc_addr(0), stage, MAP_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* dst = reinterpret_cast<volatile tt_l1_ptr int32_t*>(stage);
    volatile tt_l1_ptr uint32_t* entry = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(entry_l1);

    int32_t loaded = -1;  // the cache tile row in `tiles`
    auto flush = [&]() {
        if (loaded >= 0) {
            for (uint32_t c = c0; c < c1; ++c) {
                noc_async_write(tiles + c * PAGE, cache.get_noc_addr(uint32_t(loaded) * COLS + c), PAGE);
            }
            noc_async_write_barrier();
        }
    };
    for (uint32_t tr = 0; tr * 32 < N; ++tr) {
        bool have = false;  // the tile row of src, read when one of its rows is this core's
        for (uint32_t i = tr * 32; i < N && i < tr * 32 + 32; ++i) {
            int32_t to = -1;
            if constexpr (MODE == 0) {
                to = dst[i];
            } else {
                const int32_t p = dst[i];
                if (p >= 0 && (p & 3) == 3 && uint32_t(p) / 64 * 4 < TABLE_BYTES) {
                    const uint32_t e = uint32_t(p) / 64;
                    noc_async_read(table.get_noc_addr(i) + (e * 4 & ~31u), entry_l1, 32);
                    noc_async_read_barrier();
                    const uint32_t block = entry[e % 8];
                    to = int32_t((block >> 1) * 32 + (block & 1) * 16 + ((uint32_t(p) / 4) & 15));
                }
            }
            if (to < 0) {
                continue;
            }
            const int32_t key = to / 32;
            if (uint32_t(key) % parts != part) {
                continue;
            }
            if (!have) {
                for (uint32_t c = c0; c < c1; ++c) {
                    noc_async_read(src.get_noc_addr(tr * COLS + c), rows + c * IN_TILE, IN_TILE);
                }
                noc_async_read_barrier();
                have = true;
            }
            if (key != loaded) {
                flush();
                for (uint32_t c = c0; c < c1; ++c) {
                    noc_async_read(cache.get_noc_addr(uint32_t(key) * COLS + c), tiles + c * PAGE, PAGE);
                }
                noc_async_read_barrier();
                loaded = key;
            }
            const uint32_t rr = uint32_t(to) & 31;
            for (uint32_t c = c0; c < c1; ++c) {
                const uint32_t in = rows + c * IN_TILE + row_offset(i);
                for (uint32_t h = 0; h < 2; ++h) {
                    bfp_rows::put_row<ROW, EXP, MBITS>(in + h * IN_FACE, tiles + c * PAGE, (rr >> 4) * 2 + h, rr & 15);
                }
            }
        }
    }
    flush();
}
