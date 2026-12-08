// QSA indexer heads, reader: per row ("user") of a decode step, the indexer's query heads (tensor 0: HQ heads of
// COLS_T column tiles at column tile COL_BASE of the projection) or its raw key (tensor 2: one head right after
// them) into rows 0.. of COLS_T bf16 tiles; for the query also the q norm's gamma tiles and the user's cos / sin row
// (row `user` of the step's [32, COLS_T * 32] row-major tables) into row 0 of the tiles the decode RoPE reads.
// Then compute_qkv_heads_norm_rope.cpp (RAW_V) normalizes and rotates the query and passes the raw key through.
// compile-time args: [cb_x, cb_g, cb_cos, cb_sin, cb_scaler, cols_t, hq, col_base] + accessors (x, gq, cos, sin)
// runtime args: [x, gq, cos, sin, user, t0, t_count]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "rows.hpp"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t gq_addr = get_arg_val<uint32_t>(1);
    const uint32_t cos_addr = get_arg_val<uint32_t>(2);
    const uint32_t sin_addr = get_arg_val<uint32_t>(3);
    const uint32_t user = get_arg_val<uint32_t>(4);
    const uint32_t t0 = get_arg_val<uint32_t>(5);
    const uint32_t t_count = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_g = get_compile_time_arg_val(1);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(4);
    constexpr uint32_t cols_t = get_compile_time_arg_val(5);
    constexpr uint32_t hq = get_compile_time_arg_val(6);
    constexpr uint32_t col_base = get_compile_time_arg_val(7);
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto gq_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<gq_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t face_bytes = 512;
    constexpr uint32_t rope_bytes = cols_t * 64;  // one bf16 row of the head dim

    const auto s_x = TensorAccessor(x_args, x_addr, BF16_TILE);
    const auto s_gq = TensorAccessor(gq_args, gq_addr, tile_bytes);
    const auto s_cos = TensorAccessor(cos_args, cos_addr, rope_bytes);
    const auto s_sin = TensorAccessor(sin_args, sin_addr, rope_bytes);
    CircularBuffer cs(cb_scaler);
    cs.reserve_back(4);
    const uint32_t scaler_addr = get_write_ptr(cb_scaler);
    const uint32_t stage_addr = scaler_addr + tile_bytes;  // the cos / sin rows (never pushed)
    CircularBuffer cx(cb_x), cg(cb_g), ccos(cb_cos), csin(cb_sin);
    for (uint32_t t = t0; t < t0 + t_count; ++t) {
        const uint32_t heads = t == 0 ? hq : 1;
        const uint32_t base = col_base + (t == 0 ? 0 : hq * cols_t);
        cx.reserve_back(cols_t);
        const uint32_t dst_base = get_write_ptr(cb_x);
        if (t == 0) {
            cg.reserve_back(cols_t);
            const uint32_t a_g = get_write_ptr(cb_g);
            for (uint32_t c = 0; c < cols_t; ++c) {
                noc_async_read(s_gq.get_noc_addr(c), a_g + c * tile_bytes, tile_bytes);
            }
            noc_async_read(s_cos.get_noc_addr(user), stage_addr, rope_bytes);
            noc_async_read(s_sin.get_noc_addr(user), stage_addr + rope_bytes, rope_bytes);
        }
        for (uint32_t h = 0; h < heads; ++h) {
            const uint32_t dst_off = (h >> 4) * 2 * face_bytes + (h & 15) * 32;
            for (uint32_t col = 0; col < cols_t; ++col) {
                const uint64_t src = s_x.get_noc_addr(base + h * cols_t + col);
                const uint32_t dst = dst_base + col * tile_bytes + dst_off;
                noc_async_read(src + face_row(user, 0, 2), dst, 32);
                noc_async_read(src + face_row(user, 1, 2), dst + face_bytes, 32);
            }
        }
        if (t == t0) {  // the unit scaler of the row reduce, while the reads fly
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scaler_addr);
            for (uint32_t i = 0; i < tile_bytes / 4; ++i) {
                p[i] = 0;
            }
            for (uint32_t f = 0; f < 4; ++f) {
                for (uint32_t j = 0; j < 8; ++j) {
                    p[f * 128 + j] = 0x3F803F80u;
                }
            }
            cs.push_back(1);
        }
        noc_async_read_barrier();
        cx.push_back(cols_t);
        if (t == 0) {
            cg.push_back(cols_t);
            ccos.reserve_back(cols_t);
            csin.reserve_back(cols_t);
            for (uint32_t which = 0; which < 2; ++which) {
                volatile tt_l1_ptr uint32_t* row =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage_addr + which * rope_bytes);
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    which == 0 ? get_write_ptr(cb_cos) : get_write_ptr(cb_sin));
                for (uint32_t c = 0; c < cols_t; ++c, row += 16, dst += tile_bytes / 4) {
                    for (uint32_t j = 0; j < 8; ++j) {
                        dst[j] = row[j];            // columns 0-15
                        dst[128 + j] = row[8 + j];  // columns 16-31
                    }
                }
            }
            ccos.push_back(cols_t);
            csin.push_back(cols_t);
        }
    }
}
