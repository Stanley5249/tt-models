// QSA prefill scores, reader: a unit's indexer queries (4 heads of a tile row of 32 pass rows) and, for each key tile
// of its range, the keys of two consecutive blocks of the sequence: key tile t holds groups 32 t .. 32 t + 31, block
// 2 t in its upper half and block 2 t + 1 in its lower half. A block's keys are half of a tile row of the paired
// indexer cache (see qsa.py), one contiguous half of each of its 4 tiles.
// compile-time args: [QT, TABLE_BYTES, K_PAGE] + accessors (iq, cache, table); K_PAGE: the bytes of a cache tile,
// 2048 (BF16) or 1088 (BFP8, whose half is the exponents of two faces, then their values)
// runtime args: [iq, cache, table, tile row, first key tile, key tiles]
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t QT = get_compile_time_arg_val(0);  // tile rows of iq
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(1);
constexpr uint32_t K_PAGE = get_compile_time_arg_val(2);
constexpr auto q_args = TensorAccessorArgs<3>();
constexpr auto c_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
constexpr uint32_t CB_Q = 0, CB_K = 1, CB_TABLE = 3;
constexpr uint32_t HEADS = 4, KT = 4, TILE = 2048, HALF = 1024;

void kernel_main() {
    const auto q = TensorAccessor(q_args, get_arg_val<uint32_t>(0), TILE);
    const auto cache = TensorAccessor(c_args, get_arg_val<uint32_t>(1), K_PAGE);
    const auto table = TensorAccessor(t_args, get_arg_val<uint32_t>(2), TABLE_BYTES);
    const uint32_t tr = get_arg_val<uint32_t>(3);
    const uint32_t k0 = get_arg_val<uint32_t>(4);
    const uint32_t kn = get_arg_val<uint32_t>(5);
    const uint32_t blocks_addr = get_write_ptr(CB_TABLE);
    noc_async_read(table.get_noc_addr(0), blocks_addr, TABLE_BYTES);
    cb_reserve_back(CB_Q, HEADS * KT);
    const uint32_t qbuf = get_write_ptr(CB_Q);
    for (uint32_t h = 0; h < HEADS; ++h) {
        for (uint32_t d = 0; d < KT; ++d) {
            noc_async_read(q.get_noc_addr((h * QT + tr) * KT + d), qbuf + (h * KT + d) * TILE, TILE);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_Q, HEADS * KT);
    volatile tt_l1_ptr uint32_t* blocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(blocks_addr);
    const uint32_t entries = TABLE_BYTES / 4;
    for (uint32_t t = k0; t < k0 + kn; ++t) {
        cb_reserve_back(CB_K, KT);
        const uint32_t kbuf = get_write_ptr(CB_K);
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t i = 2 * t + half;
            const uint32_t blk = i < entries ? blocks[i] : 0;
            for (uint32_t d = 0; d < KT; ++d) {
                const uint64_t tile = cache.get_noc_addr((blk >> 1) * KT + d);
                if constexpr (K_PAGE == TILE) {
                    noc_async_read(tile + (blk & 1) * HALF, kbuf + d * TILE + half * HALF, HALF);
                } else {
                    noc_async_read(tile + (blk & 1) * 32, kbuf + d * K_PAGE + half * 32, 32);
                    noc_async_read(tile + 64 + (blk & 1) * 512, kbuf + d * K_PAGE + 64 + half * 512, 512);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_K, KT);
    }
}
