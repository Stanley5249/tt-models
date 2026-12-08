// QSA compression, reader: a decode row at position pos with pos % 4 == 3 completes group g = pos / 4, whose key
// is the mean of the group's four raw keys (rows 16 + (4 g + i) % 16 of the block's ring), normalized and rotated
// at position 4 g. Per row: the four raw keys into rows 0-3 of COLS_T bf16 tiles, the averaging tile (0.25 in
// row 0, columns 0-3), the k norm's gamma, the unit scaler and the row's cos / sin row (row `user` of the step's
// tables, which the host fills with the RoPE of 4 g). Rows that complete no group still feed the compute, whose
// output the writer drops.
// compile-time args: [cb_raw, cb_avg, cb_g, cb_cos, cb_sin, cb_scaler, cols_t, POS_BYTES, TABLE_BYTES]
//                    + accessors (gk, cos, sin, pos, table, cache)
// runtime args: [gk, cos, sin, pos, table, cache, user]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_raw = get_compile_time_arg_val(0);
constexpr uint32_t cb_avg = get_compile_time_arg_val(1);
constexpr uint32_t cb_g = get_compile_time_arg_val(2);
constexpr uint32_t cb_cos = get_compile_time_arg_val(3);
constexpr uint32_t cb_sin = get_compile_time_arg_val(4);
constexpr uint32_t cb_scaler = get_compile_time_arg_val(5);
constexpr uint32_t cols_t = get_compile_time_arg_val(6);
constexpr uint32_t POS_BYTES = get_compile_time_arg_val(7);
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(8);
constexpr auto gk_args = TensorAccessorArgs<9>();
constexpr auto cos_args = TensorAccessorArgs<gk_args.next_compile_time_args_offset()>();
constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
constexpr auto pos_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr auto cache_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t face_bytes = 512;
constexpr uint32_t rope_bytes = cols_t * 64;
constexpr uint32_t CB_STAGE = 17;

FORCE_INLINE void fill(uint32_t addr, uint32_t words, uint32_t value) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < words; ++i) {
        p[i] = value;
    }
}

void kernel_main() {
    const uint32_t gk_addr = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sin_addr = get_arg_val<uint32_t>(2);
    const uint32_t pos_addr = get_arg_val<uint32_t>(3);
    const uint32_t table_addr = get_arg_val<uint32_t>(4);
    const uint32_t cache_addr = get_arg_val<uint32_t>(5);
    const uint32_t user = get_arg_val<uint32_t>(6);
    const auto s_gk = TensorAccessor(gk_args, gk_addr, tile_bytes);
    const auto s_cos = TensorAccessor(cos_args, cos_addr, rope_bytes);
    const auto s_sin = TensorAccessor(sin_args, sin_addr, rope_bytes);
    const auto pos = TensorAccessor(pos_args, pos_addr, POS_BYTES);
    const auto table = TensorAccessor(table_args, table_addr, TABLE_BYTES);
    const auto cache = TensorAccessor(cache_args, cache_addr, tile_bytes);
    const uint32_t stage = get_write_ptr(CB_STAGE);
    const uint32_t rope_l1 = stage + 64 + ((POS_BYTES + 31) & ~31u);
    noc_async_read(pos.get_noc_addr(0), stage + 64, POS_BYTES);
    noc_async_read(s_cos.get_noc_addr(user), rope_l1, rope_bytes);
    noc_async_read(s_sin.get_noc_addr(user), rope_l1 + rope_bytes, rope_bytes);
    CircularBuffer cr(cb_raw), ca(cb_avg), cg(cb_g), ccos(cb_cos), csin(cb_sin), cs(cb_scaler);
    cg.reserve_back(cols_t);
    for (uint32_t c = 0; c < cols_t; ++c) {
        noc_async_read(s_gk.get_noc_addr(c), get_write_ptr(cb_g) + c * tile_bytes, tile_bytes);
    }
    // the constant tiles while the reads fly
    cs.reserve_back(1);
    const uint32_t scaler = get_write_ptr(cb_scaler);
    fill(scaler, tile_bytes / 4, 0);
    for (uint32_t f = 0; f < 4; ++f) {
        fill(scaler + f * 512, 8, 0x3F803F80u);
    }
    cs.push_back(1);
    ca.reserve_back(1);
    const uint32_t avg = get_write_ptr(cb_avg);
    fill(avg, tile_bytes / 4, 0);
    fill(avg, 2, 0x3E803E80u);  // 0.25 in row 0, columns 0-3
    ca.push_back(1);
    noc_async_read_barrier();
    const int32_t p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(stage + 64)[user];
    cr.reserve_back(cols_t);
    const uint32_t raw = get_write_ptr(cb_raw);
    if (p >= 0 && (p & 3) == 3) {
        const uint32_t entry = uint32_t(p) / 64;
        const uint32_t first = (entry * 4) & ~31u;
        noc_async_read(table.get_noc_addr(user) + first, stage, 32);
        noc_async_read_barrier();
        const uint32_t block = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage)[entry - first / 4];
        const uint32_t off = 2 * face_bytes + ((uint32_t(p) - 3) & 15) * 32;  // ring rows of the group's tokens
        for (uint32_t c = 0; c < cols_t; ++c) {
            const uint64_t src = cache.get_noc_addr(block * cols_t + c) + off;
            noc_async_read(src, raw + c * tile_bytes, 128);
            noc_async_read(src + face_bytes, raw + c * tile_bytes + face_bytes, 128);
        }
    } else {
        fill(raw, cols_t * tile_bytes / 4, 0);
    }
    ccos.reserve_back(cols_t);
    csin.reserve_back(cols_t);
    for (uint32_t which = 0; which < 2; ++which) {
        volatile tt_l1_ptr uint32_t* row =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rope_l1 + which * rope_bytes);
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            which == 0 ? get_write_ptr(cb_cos) : get_write_ptr(cb_sin));
        for (uint32_t c = 0; c < cols_t; ++c, row += 16, dst += tile_bytes / 4) {
            for (uint32_t j = 0; j < 8; ++j) {
                dst[j] = row[j];
                dst[128 + j] = row[8 + j];
            }
        }
    }
    noc_async_read_barrier();
    cg.push_back(cols_t);
    cr.push_back(cols_t);
    ccos.push_back(cols_t);
    csin.push_back(cols_t);
}
