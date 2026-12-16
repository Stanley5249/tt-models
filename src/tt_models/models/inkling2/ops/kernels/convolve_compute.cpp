// y = the sum over the lags of x times a tap per channel.
// runtime args: [tiles]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"

constexpr uint32_t CB_X = 0, CB_TAPS = 1, CB_OUT = 16, TAPS = 4;

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_X, CB_TAPS, CB_OUT);
    cb_wait_front(CB_X, count * TAPS);
    cb_wait_front(CB_TAPS, count * TAPS);
    cb_reserve_back(CB_OUT, count);
    mul_bcast_rows_init(CB_X, CB_TAPS);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        for (uint32_t lag = 0; lag < TAPS; ++lag) {
            // A multiplication adds to what dest holds.
            mul_tiles_bcast_rows(CB_X, CB_TAPS, i * TAPS + lag, i * TAPS + lag, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
    }
    cb_push_back(CB_OUT, count);
}
