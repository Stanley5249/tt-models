// residual + the sum over the lags of x times the taps (see window.hpp).
// compile-time args: [EACH, RESIDUAL], at most 4 width tiles, and whether there is a residual
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "convolve.hpp"

constexpr uint32_t EACH = get_compile_time_arg_val(0);
constexpr uint32_t RESIDUAL = get_compile_time_arg_val(1);

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_TAPS, CB_OUT);
    cb_wait_front(CB_RESIDUAL, EACH);
    cb_reserve_back(CB_OUT, EACH);
    tile_regs_acquire();
    copy_init(CB_RESIDUAL);
    for (uint32_t i = 0; i < EACH * RESIDUAL; ++i) {
        copy_tile(CB_RESIDUAL, i, i);
    }
    cb_wait_front(CB_TAPS, EACH * TAPS);
    cb_wait_front(CB_X, EACH * TAPS);
    mul_bcast_rows_init(CB_X, CB_TAPS);
    for (uint32_t i = 0; i < EACH * TAPS; ++i) {
        // A multiplication adds to what dest holds.
        mul_tiles_bcast_rows(CB_X, CB_TAPS, i, i, i / TAPS);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < EACH; ++i) {
        pack_tile(i, CB_OUT);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, EACH);
}
