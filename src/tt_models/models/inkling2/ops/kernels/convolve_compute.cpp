// y = the sum over the lags of x times the taps, plus x times the change of the taps of its row (see convolve.hpp).
// compile-time args: [T, CHANGE]. runtime args: [width tiles]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "convolve.hpp"

constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t CHANGE = get_compile_time_arg_val(1);

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_X, CB_TAPS, CB_OUT);
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(CB_X, T * TAPS);
        cb_wait_front(CB_TAPS, TAPS);
        if (CHANGE) {
            cb_wait_front(CB_CHANGE, T * TAPS);
        }
        cb_reserve_back(CB_OUT, T);
        for (uint32_t t = 0; t < T; ++t) {
            tile_regs_acquire();
            mul_bcast_rows_init(CB_X, CB_TAPS);
            for (uint32_t lag = 0; lag < TAPS; ++lag) {
                // A multiplication adds to what dest holds.
                mul_tiles_bcast_rows(CB_X, CB_TAPS, t * TAPS + lag, lag, 0);
            }
            if (CHANGE) {
                mul_bcast_cols_init(CB_X, CB_CHANGE);
                for (uint32_t lag = 0; lag < TAPS; ++lag) {
                    mul_tiles_bcast_cols(CB_X, CB_CHANGE, t * TAPS + lag, t * TAPS + lag, 0);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_OUT);
            tile_regs_release();
        }
        cb_push_back(CB_OUT, T);
        cb_pop_front(CB_X, T * TAPS);
        cb_pop_front(CB_TAPS, TAPS);
        if (CHANGE) {
            cb_pop_front(CB_CHANGE, T * TAPS);
        }
    }
}
