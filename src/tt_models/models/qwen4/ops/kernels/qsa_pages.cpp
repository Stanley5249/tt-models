// QSA page gather: copies the cache blocks of a lane, in the order of its page table, into a plain tensor.
// Block i of lane b goes to output tiles (b * WB + i) * TPB .. + TPB; its source tiles are blk * TPB .. + TPB
// with blk = table[i]. Only the blocks up to the lane's last position are copied: the others are not read.
// With ZERO, the blocks after the lane's last position, up to WB, get zero tiles, so that a masked SDPA over a
// padded width reads no stale NaN.
// With HALF, the source is the paired indexer cache (see qsa.py): block blk is the upper half (two faces) of tiles
// (blk / 2) * TPB .. + TPB if blk is even, else their lower half, and goes to the upper half of its output tiles,
// whose lower half is zero.
// compile-time args: [TPB, PAGE, ROWS_PER_LANE, BLOCK, ZERO, HALF] + accessors (src, table, pos, out)
// runtime args: [src, table, pos, out, lane, first block, blocks, TABLE_BYTES, POS_BYTES, WB]
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TPB = get_compile_time_arg_val(0);  // tiles per block
constexpr uint32_t PAGE = get_compile_time_arg_val(1);
constexpr uint32_t ROWS = get_compile_time_arg_val(2);  // rows per lane: the lane's rows share its table
constexpr uint32_t BLOCK = get_compile_time_arg_val(3);  // positions per block
constexpr uint32_t ZERO = get_compile_time_arg_val(4);
constexpr uint32_t HALF = get_compile_time_arg_val(5);
constexpr auto src_args = TensorAccessorArgs<6>();
constexpr auto table_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
constexpr auto pos_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr uint32_t CB = 0;
constexpr uint32_t BATCH = 8;  // tiles per read barrier

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_arg_val<uint32_t>(3);
    const uint32_t lane = get_arg_val<uint32_t>(4);
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t count = get_arg_val<uint32_t>(6);
    const uint32_t TABLE_BYTES = get_arg_val<uint32_t>(7);  // one row of the page table
    const uint32_t POS_BYTES = get_arg_val<uint32_t>(8);
    const uint32_t WB = get_arg_val<uint32_t>(9);  // blocks per lane in the output
    const auto src = TensorAccessor(src_args, src_addr, PAGE);
    const auto table = TensorAccessor(table_args, table_addr, TABLE_BYTES);
    const auto pos = TensorAccessor(pos_args, pos_addr, POS_BYTES);
    const auto out = TensorAccessor(out_args, out_addr, PAGE);
    // staging: the positions, then the lane's table row, then BATCH tiles
    const uint32_t stage = get_write_ptr(CB);
    const uint32_t rows_addr = stage + ((POS_BYTES + 31) & ~31u);
    const uint32_t tiles = rows_addr + ((TABLE_BYTES + 31) & ~31u);
    noc_async_read(pos.get_noc_addr(0), stage, POS_BYTES);
    noc_async_read(table.get_noc_addr(lane * ROWS), rows_addr, TABLE_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(stage);
    int32_t last = -1;
    for (uint32_t r = lane * ROWS; r < lane * ROWS + ROWS; ++r) {
        last = p[r] > last ? p[r] : last;
    }
    if (last < 0) {
        return;
    }
    if (HALF) {  // the lower halves of the staged tiles stay zero
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles);
        for (uint32_t w = 0; w < BATCH * PAGE / 4; ++w) {
            z[w] = 0;
        }
    }
    const uint32_t blocks = uint32_t(last) / BLOCK + 1;
    const uint32_t end = first + count < blocks ? first + count : blocks;
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_addr);
    uint32_t n = 0;
    for (uint32_t i = first; i < end; ++i) {
        const uint32_t blk = ids[i];
        for (uint32_t k = 0; k < TPB; ++k) {
            if (HALF) {
                noc_async_read(src.get_noc_addr((blk >> 1) * TPB + k) + (blk & 1) * (PAGE / 2), tiles + n * PAGE, PAGE / 2);
            } else {
                noc_async_read(src.get_noc_addr(blk * TPB + k), tiles + n * PAGE, PAGE);
            }
            if (++n == BATCH) {
                noc_async_read_barrier();
                const uint32_t base = (lane * WB + i) * TPB + k + 1 - BATCH;
                for (uint32_t j = 0; j < BATCH; ++j) {
                    noc_async_write(tiles + j * PAGE, out.get_noc_addr(base + j), PAGE);
                }
                noc_async_write_barrier();
                n = 0;
            }
        }
    }
    noc_async_read_barrier();
    if (n) {
        const uint32_t base = (lane * WB + end - 1) * TPB + TPB - n;
        for (uint32_t j = 0; j < n; ++j) {
            noc_async_write(tiles + j * PAGE, out.get_noc_addr(base + j), PAGE);
        }
    }
    noc_async_write_barrier();
    if (ZERO) {
        const uint32_t stop = first + count < WB ? first + count : WB;
        const uint32_t from = blocks > first ? blocks : first;
        if (from < stop) {
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles);
            for (uint32_t w = 0; w < PAGE / 4; ++w) {
                z[w] = 0;
            }
            for (uint32_t i = from; i < stop; ++i) {
                for (uint32_t k = 0; k < TPB; ++k) {
                    noc_async_write(tiles, out.get_noc_addr((lane * WB + i) * TPB + k), PAGE);
                }
            }
            noc_async_write_barrier();
        }
    }
}
