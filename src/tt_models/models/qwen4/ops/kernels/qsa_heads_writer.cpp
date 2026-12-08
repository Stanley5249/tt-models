// QSA indexer heads, writer: the normalized, rotated query heads of row `user` go to rows 4 user + h of the plain
// query tensor q [rows, 128] (tensor 0); its raw key (tensor 2) goes to the ring row 16 + pos % 16 of the block of
// its position in the indexer cache [blocks, 1, 32, 128], unless the row is inactive (pos < 0).
// compile-time args: [cb_out, cols_t, hq, POS_BYTES, TABLE_BYTES] + accessors (q, pos, table, cache)
// runtime args: [q, pos, table, cache, user, t]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t cols_t = get_compile_time_arg_val(1);
constexpr uint32_t hq = get_compile_time_arg_val(2);
constexpr uint32_t POS_BYTES = get_compile_time_arg_val(3);
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(4);
constexpr auto q_args = TensorAccessorArgs<5>();
constexpr auto pos_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr auto cache_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t face_bytes = 512;
constexpr uint32_t CB_STAGE = 17;

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr = get_arg_val<uint32_t>(1);
    const uint32_t table_addr = get_arg_val<uint32_t>(2);
    const uint32_t cache_addr = get_arg_val<uint32_t>(3);
    const uint32_t user = get_arg_val<uint32_t>(4);
    const uint32_t t = get_arg_val<uint32_t>(5);
    const auto q = TensorAccessor(q_args, q_addr, tile_bytes);
    const auto pos = TensorAccessor(pos_args, pos_addr, POS_BYTES);
    const auto table = TensorAccessor(table_args, table_addr, TABLE_BYTES);
    const auto cache = TensorAccessor(cache_args, cache_addr, tile_bytes);
    CircularBuffer co(cb_out);
    co.wait_front(cols_t);
    const uint32_t src = get_read_ptr(cb_out);
    if (t == 0) {
        for (uint32_t h = 0; h < hq; ++h) {
            const uint32_t r = hq * user + h;
            const uint32_t off = (r & 31) >> 4 ? 2 * face_bytes : 0;
            for (uint32_t c = 0; c < cols_t; ++c) {
                const uint64_t dst = q.get_noc_addr((r / 32) * cols_t + c) + off + (r & 15) * 32;
                const uint32_t from = src + c * tile_bytes + h * 32;
                noc_async_write(from, dst, 32);
                noc_async_write(from + face_bytes, dst + face_bytes, 32);
            }
        }
    } else {
        const uint32_t stage = get_write_ptr(CB_STAGE);
        noc_async_read(pos.get_noc_addr(0), stage, POS_BYTES);
        noc_async_read_barrier();
        const int32_t p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(stage)[user];
        if (p >= 0) {
            const uint32_t entry = uint32_t(p) / 64;
            const uint32_t first = (entry * 4) & ~31u;  // DRAM reads start on 32-byte boundaries
            const uint32_t table_l1 = stage + ((POS_BYTES + 31) & ~31u);
            noc_async_read(table.get_noc_addr(user) + first, table_l1, 32);
            noc_async_read_barrier();
            const uint32_t block = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_l1)[entry - first / 4];
            const uint32_t off = 2 * face_bytes + (uint32_t(p) & 15) * 32;
            for (uint32_t c = 0; c < cols_t; ++c) {
                const uint64_t dst = cache.get_noc_addr(block * cols_t + c) + off;
                noc_async_write(src + c * tile_bytes, dst, 32);
                noc_async_write(src + c * tile_bytes + face_bytes, dst + face_bytes, 32);
            }
        }
    }
    noc_async_write_barrier();
    co.pop_front(cols_t);
}
