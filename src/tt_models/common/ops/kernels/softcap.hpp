// The gated activation of Inkling 2: a tanh(g / a) sigmoid(g) b tanh(u / b).
//
// The weights carry the caps: the matmul gives g / GATE_CAP and u / b, and the down projection is
// scaled by a b. `gate` and `up` are dest tiles, `spare` is a free one. The product ends up in `gate`.
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

ALWI void softcap_product(uint32_t gate, uint32_t up, uint32_t spare) {
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(gate, spare);
    tanh_tile_init();
    tanh_tile(gate);
    tanh_tile(up);
    binop_with_scalar_tile_init();
    mul_unary_tile(spare, GATE_CAP);
    sigmoid_tile_init();
    sigmoid_tile(spare);
    mul_binary_tile_init();
    mul_binary_tile(gate, spare, gate);
    mul_binary_tile(gate, up, gate);
}
