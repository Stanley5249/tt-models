// QSA compression, writer: the key of the group a row completes (row 0 of the output tiles) goes to row g % 16 of
// the block's half of its indexer cache tile row (see qsa.py); the outputs of rows that complete no group are
// dropped. With STAGED, row u's output goes to row u of a bf16 staging tile row instead, and `pack_keys` writes
// the keys to a cache of another type on one core: two rows of a lane can complete groups of one tile row.
// compile-time args: [cb_out, cols_t, POS_BYTES, TABLE_BYTES, STAGED] + accessors (pos, table, cache or staging)
// runtime args: [pos, table, cache, user]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t cols_t = get_compile_time_arg_val(1);
constexpr uint32_t POS_BYTES = get_compile_time_arg_val(2);
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(3);
constexpr uint32_t STAGED = get_compile_time_arg_val(4);
constexpr auto pos_args = TensorAccessorArgs<5>();
constexpr auto table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr auto cache_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t face_bytes = 512;
constexpr uint32_t CB_STAGE = 18;

void kernel_main() {
    const uint32_t pos_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const uint32_t cache_addr = get_arg_val<uint32_t>(2);
    const uint32_t user = get_arg_val<uint32_t>(3);
    const auto pos = TensorAccessor(pos_args, pos_addr, POS_BYTES);
    const auto table = TensorAccessor(table_args, table_addr, TABLE_BYTES);
    const auto cache = TensorAccessor(cache_args, cache_addr, tile_bytes);
    if constexpr (STAGED) {
        CircularBuffer co(cb_out);
        co.wait_front(cols_t);
        const uint32_t src = get_read_ptr(cb_out);
        const uint32_t off = ((user & 31) >> 4) * 2 * face_bytes + (user & 15) * 32;
        for (uint32_t c = 0; c < cols_t; ++c) {
            const uint64_t dst = cache.get_noc_addr(c) + off;
            noc_async_write(src + c * tile_bytes, dst, 32);
            noc_async_write(src + c * tile_bytes + face_bytes, dst + face_bytes, 32);
        }
        noc_async_write_barrier();
        co.pop_front(cols_t);
        return;
    }
    const uint32_t stage = get_write_ptr(CB_STAGE);
    noc_async_read(pos.get_noc_addr(0), stage + 64, POS_BYTES);
    noc_async_read_barrier();
    const int32_t p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(stage + 64)[user];
    uint32_t block = 0;
    const bool write = p >= 0 && (p & 3) == 3;
    if (write) {
        const uint32_t entry = uint32_t(p) / 64;
        const uint32_t first = (entry * 4) & ~31u;
        noc_async_read(table.get_noc_addr(user) + first, stage, 32);
        noc_async_read_barrier();
        block = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage)[entry - first / 4];
    }
    CircularBuffer co(cb_out);
    co.wait_front(cols_t);
    if (write) {
        const uint32_t src = get_read_ptr(cb_out);
        const uint32_t off = (block & 1) * 2 * face_bytes + ((uint32_t(p) / 4) & 15) * 32;
        for (uint32_t c = 0; c < cols_t; ++c) {
            const uint64_t dst = cache.get_noc_addr((block >> 1) * cols_t + c) + off;
            noc_async_write(src + c * tile_bytes, dst, 32);
            noc_async_write(src + c * tile_bytes + face_bytes, dst + face_bytes, 32);
        }
        noc_async_write_barrier();
    }
    co.pop_front(cols_t);
}
