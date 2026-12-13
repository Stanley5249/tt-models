// matmul_block with its own math fidelity, so one kernel can stream LoFi matmuls and run HiFi3 norms.
#pragma once
#include "api/compute/matmul.h"

template <MathFidelity FIDELITY>
ALWI void matmul_block_init_fid(
    uint32_t in0_cb, uint32_t in1_cb, uint32_t transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    state_configure(in1_cb, in0_cb, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init<FIDELITY, MM_THROTTLE>(in0_cb, in1_cb, transpose, ct_dim, rt_dim)));
}

template <MathFidelity FIDELITY>
ALWI void matmul_block_fid(
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t in0_tile,
    uint32_t in1_tile,
    uint32_t idst,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    state_configure(in1_cb, in0_cb, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul(in0_cb, in1_cb, in0_tile, in1_tile, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul<FIDELITY, MM_THROTTLE>(idst, ct_dim, rt_dim)));
}
