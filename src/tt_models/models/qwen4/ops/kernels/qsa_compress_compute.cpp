// QSA compression, compute: the mean of the four raw keys in rows 0-3 (the averaging tile times the raw tiles,
// row 0), rounded to bf16, then the k norm with gamma and the RoPE of the row's cos / sin row, as
// compute_qkv_heads_norm_rope.cpp does for a key.
// compile-time args: [cb_raw, cb_avg, cb_x, cb_out, cb_g, cb_cos, cb_sin, cb_scaler, cb_sq, cb_inv, cb_n,
//                     cols_t, half_t, eps_bits, inv_d_bits]
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "../../../../common/ops/kernels/norm_rope_stages.hpp"

constexpr uint32_t CB_RAW = get_compile_time_arg_val(0);
constexpr uint32_t CB_AVG = get_compile_time_arg_val(1);
constexpr uint32_t CB_X = get_compile_time_arg_val(2);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
constexpr uint32_t CB_G = get_compile_time_arg_val(4);
constexpr uint32_t CB_COS = get_compile_time_arg_val(5);
constexpr uint32_t CB_SIN = get_compile_time_arg_val(6);
constexpr uint32_t CB_SCALER = get_compile_time_arg_val(7);
constexpr uint32_t CB_SQ = get_compile_time_arg_val(8);
constexpr uint32_t CB_INV = get_compile_time_arg_val(9);
constexpr uint32_t CB_N = get_compile_time_arg_val(10);
constexpr uint32_t COLS_T = get_compile_time_arg_val(11);
constexpr uint32_t HALF_T = get_compile_time_arg_val(12);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(13);
constexpr uint32_t INV_D_BITS = get_compile_time_arg_val(14);

constexpr auto row_rsqrt = norm_rope::row_rsqrt<CB_SQ, CB_INV, CB_SCALER, COLS_T, INV_D_BITS, EPS_BITS>;
constexpr auto normalize = norm_rope::normalize<CB_INV, COLS_T>;
constexpr auto rope = norm_rope::rope<CB_N, CB_COS, CB_SIN, COLS_T, HALF_T, /*ROW_BCAST=*/true>;

void kernel_main() {
    compute_kernel_hw_startup(CB_AVG, CB_RAW, CB_X);
    CircularBuffer craw(CB_RAW), cavg(CB_AVG), cx(CB_X), cs(CB_SCALER), cg(CB_G), ccos(CB_COS), csin(CB_SIN);
    cavg.wait_front(1);
    craw.wait_front(COLS_T);
    reconfig_data_format(CB_RAW, CB_AVG);  // srcA = the raw keys, srcB = the averaging tile
    matmul_init(CB_AVG, CB_RAW);
    pack_reconfig_data_format(CB_X);
    cx.reserve_back(COLS_T);
    for (uint32_t c = 0; c < COLS_T; ++c) {
        tile_regs_acquire();
        matmul_tiles(CB_AVG, CB_RAW, 0, c, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_X, c);
        tile_regs_release();
    }
    cx.push_back(COLS_T);
    craw.pop_front(COLS_T);
    cavg.pop_front(1);
    cx.wait_front(COLS_T);
    row_rsqrt(CB_X);
    normalize(CB_X, CB_G, true, CB_N);
    rope(CB_OUT);
    cg.pop_front(COLS_T);
    ccos.pop_front(COLS_T);
    csin.pop_front(COLS_T);
    cx.pop_front(COLS_T);
    cs.pop_front(1);
}
