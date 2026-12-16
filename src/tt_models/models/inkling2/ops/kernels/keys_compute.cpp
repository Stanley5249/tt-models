// The convolution of a head's keys or values, and their norm (see heads.hpp).
// compile-time args: heads.hpp's. runtime args: the numbers of push_scale
#include "heads_compute.hpp"

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_TAPS, CB_Y);
    cb_wait_front(CB_TAPS, DT * TAPS);
    cb_wait_front(CB_X, DT * TAPS);
    cb_reserve_back(CB_Y, DT);
    tile_regs_acquire();
    mul_bcast_rows_init(CB_X, CB_TAPS);
    for (uint32_t i = 0; i < DT * TAPS; ++i) {
        mul_tiles_bcast_rows(CB_X, CB_TAPS, i, i, i / TAPS);  // adds to what dest holds
    }
    if (FLAG) {
        cb_wait_front(CB_CHANGE, TAPS);
        mul_bcast_cols_init(CB_X, CB_CHANGE);
        for (uint32_t i = 0; i < DT * TAPS; ++i) {
            mul_tiles_bcast_cols(CB_X, CB_CHANGE, i, i % TAPS, i / TAPS);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < DT; ++t) {
        pack_tile(t, CB_Y);
    }
    tile_regs_release();
    cb_push_back(CB_Y, DT);
    cb_wait_front(CB_Y, DT);
    push_square(CB_Y, 0, DT);
    push_scale(0);
    push_scaled(CB_Y, 0, DT, false);
}
