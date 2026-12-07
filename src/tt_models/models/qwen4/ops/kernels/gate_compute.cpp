// Gate: out = x * sigmoid(g), tile by tile.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "rows.hpp"
#include "sfpu_rows.hpp"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(1, 0, 2);
    cb_wait_front(0, count);
    cb_wait_front(1, count);
    cb_reserve_back(2, count);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        reconfig_data_format_srca(1);
        copy_init(1);
        copy_tile(1, i, 0);
        sigmoid_tile_init();
        sigmoid_rows<TILE_H>(0);
        reconfig_data_format_srca(0);
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(0);
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(0, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 2);
        tile_regs_release();
    }
    cb_push_back(2, count);
    cb_pop_front(0, count);
    cb_pop_front(1, count);
}
