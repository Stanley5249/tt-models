// Causal conv of prefill, compute: out[t] = silu(sum_s tap[3 - s] * x[t - s]) for a unit of row tiles
// of one channel tile column (see causal_conv.cpp). Each input tile is scaled by the four taps (Y_j),
// then the shifts are matmuls with 0/1 matrices that accumulate in dest:
//   out_r = sum_s D_s @ Y_{3-s}(r) + sum_{s>0} U_s @ Y_{3-s}(r - 1)
// D_s moves row t - s to row t; U_s brings rows 32 + t - s of the tile above, and V_s rows 3 + t - s
// of the history tile, whose rows 0..2 are the three inputs before the first row.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t CB_X = 0;
constexpr uint32_t CB_TAP = 1;
constexpr uint32_t CB_SHIFT = 2;  // D_0..D_3, U_1..U_3, V_1..V_3
// the scaled tiles of the row tiles, alternately: indexed reads must not wrap around a ring
constexpr uint32_t CB_YA = 3;
constexpr uint32_t CB_YB = 4;
constexpr uint32_t CB_OUT = 16;
constexpr uint32_t TAPS = 4;
constexpr uint32_t D = 0, U = 4, V = 7;

// Y_j = x * tap_j for the front tile of CB_X, into cb.
FORCE_INLINE void scale(uint32_t cb) {
    cb_wait_front(CB_X, 1);
    reconfig_full_operand(CB_X, CB_TAP);
    mul_init(CB_X, CB_TAP);
    pack_reconfig_data_format(cb);
    cb_reserve_back(cb, TAPS);
    tile_regs_acquire();
    for (uint32_t j = 0; j < TAPS; ++j) {
        mul_tiles(CB_X, CB_TAP, 0, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < TAPS; ++j) {
        pack_tile(j, cb);
    }
    tile_regs_release();
    cb_push_back(cb, TAPS);
    cb_pop_front(CB_X, 1);
}

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(4);
    compute_kernel_hw_startup(CB_X, CB_TAP, CB_YA);
    cb_wait_front(CB_SHIFT, 3 * TAPS - 2);
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t r0 = get_arg_val<uint32_t>(6 + 3 * u);
        const uint32_t r1 = get_arg_val<uint32_t>(7 + 3 * u);
        cb_wait_front(CB_TAP, TAPS);
        scale(CB_YA);  // the tile before the unit
        for (uint32_t r = r0; r < r1; ++r) {
            const bool even = (r - r0) % 2 == 0;
            const uint32_t prev = even ? CB_YA : CB_YB, cur = even ? CB_YB : CB_YA;
            scale(cur);
            cb_wait_front(prev, TAPS);
            cb_wait_front(cur, TAPS);
            const uint32_t above = r == 0 ? V : U;
            reconfig_full_operand(cur, CB_SHIFT);  // srcA = Y, srcB = the shift
            matmul_init(CB_SHIFT, cur);
            tile_regs_acquire();
            for (uint32_t s = 0; s < TAPS; ++s) {
                const uint32_t j = TAPS - 1 - s;
                matmul_tiles(CB_SHIFT, cur, D + s, j, 0);
                if (s > 0) {
                    matmul_tiles(CB_SHIFT, prev, above + s - 1, j, 0);
                }
            }
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            pack_reconfig_data_format(CB_OUT);
            cb_reserve_back(CB_OUT, 1);
            tile_regs_wait();
            pack_tile(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
            cb_pop_front(prev, TAPS);
        }
        cb_pop_front((r1 - r0) % 2 ? CB_YB : CB_YA, TAPS);
        cb_pop_front(CB_TAP, TAPS);
    }
}
