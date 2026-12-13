// Gated DeltaNet compute of one value head (see gdn.hpp).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "../../../../common/ops/kernels/matmul_fidelity.hpp"
#include "sfpu_rows.hpp"
#include "gdn.hpp"

constexpr uint32_t ONE = 0x3F800000u;
constexpr uint32_t TWENTY = 0x41A00000u;
constexpr uint32_t L2_EPS = 0x358637BDu;    // 1e-6
constexpr uint32_t Q_SCALE = 0x3DB504F3u;   // 1 / sqrt(128)
constexpr VectorMode RM = rows_mode<T>();  // the live rows of short tiles
constexpr VectorMode SM = rows_mode<STACK>();  // the live rows of stacked token tiles
constexpr uint32_t NEG_TEN = 0xC1200000u;  // -10
constexpr MathFidelity FID = MathFidelity::HiFi3;
constexpr uint32_t INV_DIM = 0x3C000000u;   // 1 / 128

// Tile-shape changes need the full operand and pack reconfiguration.
FORCE_INLINE void pack_to(uint32_t cb) { pack_reconfig_data_format<true>(cb); }

template <MathFidelity F>
FORCE_INLINE void matmul_init(uint32_t in0, uint32_t in1) {
    reconfig_full_operand(in1, in0);  // srcA = in1, srcB = in0
    matmul_block_init_fid<F>(in0, in1, 0, 1, 1, 1);
}

template <MathFidelity F>
FORCE_INLINE void matmul(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    matmul_block_fid<F>(in0, in1, t0, t1, dst, 1, 1, 1);
}

FORCE_INLINE void copy_from(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
}

// conv over the history and the new rows, then silu
FORCE_INLINE void convolve() {
    cb_wait_front(CB_XS, CH * TAPS);
    cb_wait_front(CB_CW, CH * TAPS);
    pack_to(CB_QKV);
    cb_reserve_back(CB_QKV, CH);
    for (uint32_t c0 = 0; c0 < CH; c0 += 8) {
        const uint32_t n = CH - c0 < 8 ? CH - c0 : 8;
        reconfig_full_operand(CB_XS, CB_CW);
        mul_init(CB_XS, CB_CW);
        tile_regs_acquire();
        for (uint32_t dc = 0; dc < n; ++dc) {
            for (uint32_t tau = 0; tau < TAPS; ++tau) {
                const uint32_t i = (c0 + dc) * TAPS + tau;
                mul_tiles(CB_XS, CB_CW, i, i, dc);  // accumulates in dest
            }
        }
        silu_tile_init();
        for (uint32_t dc = 0; dc < n; ++dc) {
            silu_rows<T>(dc);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t dc = 0; dc < n; ++dc) {
            pack_tile(dc, CB_QKV);
        }
        tile_regs_release();
    }
    cb_push_back(CB_QKV, CH);
    cb_pop_front(CB_XS, CH * TAPS);
    cb_pop_front(CB_CW, CH * TAPS);
}

// Packs rsqrt(scale * row sum of CB_SQ tile i + eps) * post of the `n` tiles to CB_INV, in column 0.
FORCE_INLINE void inverse_norms(uint32_t n, uint32_t scale, uint32_t eps, uint32_t post0) {
    cb_wait_front(CB_SQ, n);
    matmul_init<MathFidelity::HiFi3>(CB_SQ, CB_ONES);
    pack_to(CB_INV);
    cb_reserve_back(CB_INV, n);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        matmul<MathFidelity::HiFi3>(CB_SQ, CB_ONES, i, 0, i);
    }
    binop_with_scalar_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        if (scale != ONE) {
            mul_unary_tile(i, scale, RM);
        }
        add_unary_tile(i, eps, RM);
    }
    rsqrt_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        rsqrt_rows<T>(i);
    }
    if (post0 != ONE) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, post0, RM);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i, CB_INV);
    }
    tile_regs_release();
    cb_push_back(CB_INV, n);
    cb_pop_front(CB_SQ, n);
}

// Elementwise sums of squares of `groups` runs of D_T tiles of `cb` into CB_SQ.
FORCE_INLINE void squares(uint32_t cb, uint32_t groups) {
    reconfig_full_operand(cb, cb);
    mul_init(cb, cb);
    pack_to(CB_SQ);
    cb_reserve_back(CB_SQ, groups);
    tile_regs_acquire();
    for (uint32_t s = 0; s < groups; ++s) {
        for (uint32_t j = 0; j < D_T; ++j) {
            mul_tiles(cb, cb, s * D_T + j, s * D_T + j, s);  // accumulates in dest
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t s = 0; s < groups; ++s) {
        pack_tile(s, CB_SQ);
    }
    tile_regs_release();
    cb_push_back(CB_SQ, groups);
}

// q = l2norm(q) / sqrt(128), k = l2norm(k), v as is
FORCE_INLINE void normalize() {
    cb_wait_front(CB_QKV, CH);
    cb_wait_front(CB_ONES, 1);
    squares(CB_QKV, 2);
    inverse_norms(2, ONE, L2_EPS, Q_SCALE);
    cb_wait_front(CB_INV, 2);
    pack_to(CB_QKVN);
    cb_reserve_back(CB_QKVN, CH);
    reconfig_full_operand(CB_QKV, CB_INV);
    mul_bcast_cols_init(CB_QKV, CB_INV);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 2 * D_T; ++c) {
        mul_tiles_bcast_cols(CB_QKV, CB_INV, c, c / D_T, c);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 2 * D_T; ++c) {
        pack_tile(c, CB_QKVN);
    }
    tile_regs_release();
    copy_from(CB_QKV);
    tile_regs_acquire();
    for (uint32_t j = 0; j < D_T; ++j) {
        copy_tile(CB_QKV, 2 * D_T + j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < D_T; ++j) {
        pack_tile(j, CB_QKVN);
    }
    tile_regs_release();
    cb_push_back(CB_QKVN, CH);
    cb_pop_front(CB_QKV, CH);
    cb_pop_front(CB_INV, 2);
}

// g = max(-exp(A_log) * softplus(a + dt_bias), -10) and beta = sigmoid(b) of every token and head
FORCE_INLINE void gates() {
    cb_wait_front(CB_AB, 1);
    cb_wait_front(CB_C, 2 + D_T);
    pack_to(CB_EGB);
    cb_reserve_back(CB_EGB, 2);
    tile_regs_acquire();
    copy_from(CB_AB);
    copy_tile(CB_AB, 0, 0);
    copy_tile(CB_AB, 0, 2);
    copy_from(CB_C);
    copy_tile(CB_C, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0, RM);
    softplus_tile_init();
    softplus_rows<T>(0, ONE, ONE, TWENTY);
    copy_from(CB_C);
    copy_tile(CB_C, 1, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0, RM);
    unary_max_tile_init();
    max_rows<T>(0, NEG_TEN);
    sigmoid_tile_init();
    sigmoid_rows<T>(2);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_EGB);
    pack_tile(2, CB_EGB);
    tile_regs_release();
    cb_push_back(CB_EGB, 2);
    cb_pop_front(CB_AB, 1);
}

// Packs dest tile 0 to the next tile of the scratch CB_LA and returns its index.
uint32_t la_next = 0;
FORCE_INLINE uint32_t pack_la() {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_LA, 1);
    pack_tile(0, CB_LA);
    tile_regs_release();
    cb_push_back(CB_LA, 1);
    cb_wait_front(CB_LA, la_next + 1);
    return la_next++;
}

// S <- G'_{a-1} (S + K'^T D'), from the exact copy; the writer stores it.
FORCE_INLINE void fold() {
    cb_wait_front(CB_META, 1);
    const uint32_t a = read_tile_value(CB_META, 0, 0);
    cb_wait_front(CB_SX, S_T);
    cb_wait_front(CB_KTP, D_T);
    cb_wait_front(CB_PREV, D_T + 1);
    const uint32_t gam = a > 0 ? read_tile_value(CB_PREV, D_T, full_f32_word(a - 1, 0)) : ONE;
    pack_to(CB_S);
    cb_reserve_back(CB_S, S_T);
    for (uint32_t j0 = 0; j0 < D_T; j0 += 2) {
        tile_regs_acquire();
        copy_from(CB_SX);
        for (uint32_t dj = 0; dj < 2; ++dj) {
            for (uint32_t i = 0; i < D_T; ++i) {
                copy_tile(CB_SX, i * D_T + j0 + dj, dj * D_T + i);
            }
        }
        if (a > 0) {
            matmul_init<FID>(CB_KTP, CB_PREV);
            for (uint32_t dj = 0; dj < 2; ++dj) {
                for (uint32_t i = 0; i < D_T; ++i) {
                    matmul<FID>(CB_KTP, CB_PREV, i, j0 + dj, dj * D_T + i);
                }
            }
        }
        if (gam != ONE) {
            binop_with_scalar_tile_init();
            for (uint32_t d = 0; d < 2 * D_T; ++d) {
                mul_unary_tile(d, gam);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t dj = 0; dj < 2; ++dj) {
            for (uint32_t i = 0; i < D_T; ++i) {
                pack_tile<true>(dj * D_T + i, CB_S, i * D_T + j0 + dj);
            }
        }
        tile_regs_release();
    }
    cb_push_back(CB_S, S_T);
    cb_reserve_back(CB_SIG, 1);
    cb_push_back(CB_SIG, 1);
    cb_pop_front(CB_SX, S_T);
    cb_pop_front(CB_KTP, D_T);
    cb_pop_front(CB_PREV, D_T + 1);
    cb_pop_front(CB_META, 1);
}

// The step's tokens as one chunk (see gdn.hpp); leaves [G o; D] in CB_D.
FORCE_INLINE void chunk() {
    cb_wait_front(CB_GB, 2);
    cb_wait_front(CB_K, K_TILES);
    // W = exp([c; -c]) * [1; beta] and E = exp([c; 0])
    pack_to(CB_GAMS);
    cb_reserve_back(CB_GAMS, 2);
    cb_reserve_back(CB_GW, 1);
    matmul_init<FID>(CB_K, CB_GB);
    tile_regs_acquire();
    matmul<FID>(CB_K, CB_GB, K_L2S, 0, 0);
    matmul<FID>(CB_K, CB_GB, K_L2T, 0, 1);
    exp_tile_init<false>();
    exp_rows<STACK>(0);
    exp_rows<STACK>(1);
    copy_from(CB_GB);
    copy_tile(CB_GB, 1, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0, SM);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_GAMS);
    pack_tile(1, CB_GAMS);
    pack_tile(1, CB_GW);
    tile_regs_release();
    cb_push_back(CB_GAMS, 2);
    cb_push_back(CB_GW, 1);

    // [q; beta k]
    cb_wait_front(CB_TOKF, 2 * D_T);
    cb_reserve_back(CB_QKB, D_T);
    reconfig_full_operand(CB_TOKF, CB_GB);
    mul_bcast_cols_init(CB_TOKF, CB_GB);
    tile_regs_acquire();
    for (uint32_t j = 0; j < D_T; ++j) {
        mul_tiles_bcast_cols(CB_TOKF, CB_GB, j, 1, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < D_T; ++j) {
        pack_tile(j, CB_QKB);
    }
    tile_regs_release();
    cb_push_back(CB_QKB, D_T);

    // [q; k]^T, for the writer and for this kernel
    pack_to(CB_KT);
    cb_reserve_back(CB_KT, D_T);
    cb_reserve_back(CB_KTC, D_T);
    reconfig_full_operand_srca(CB_TOKF);
    transpose_init(CB_TOKF);
    tile_regs_acquire();
    for (uint32_t i = 0; i < D_T; ++i) {
        transpose_tile(CB_TOKF, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < D_T; ++i) {
        pack_tile(i, CB_KT);
    }
    for (uint32_t i = 0; i < D_T; ++i) {
        pack_tile(i, CB_KTC);
    }
    tile_regs_release();
    cb_push_back(CB_KT, D_T);
    cb_push_back(CB_KTC, D_T);

    // R = [q; beta k] S + [0; -v] W
    cb_wait_front(CB_S, S_T);
    cb_wait_front(CB_QKB, D_T);
    cb_wait_front(CB_GAMS, 2);
    pack_to(CB_R);
    cb_reserve_back(CB_R, D_T);
    matmul_init<FID>(CB_QKB, CB_S);
    tile_regs_acquire();
    for (uint32_t j = 0; j < D_T; ++j) {
        for (uint32_t i = 0; i < D_T; ++i) {
            matmul<FID>(CB_QKB, CB_S, i, i * D_T + j, j);
        }
    }
    reconfig_full_operand(CB_TOKF, CB_GAMS);
    mul_bcast_cols_init(CB_TOKF, CB_GAMS, true);
    for (uint32_t j = 0; j < D_T; ++j) {
        mul_tiles_bcast_cols(CB_TOKF, CB_GAMS, D_T + j, 0, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < D_T; ++j) {
        pack_tile(j, CB_R);
    }
    tile_regs_release();
    cb_push_back(CB_R, D_T);

    // -X = mask * ([q; beta k] [q; k]^T), and its powers
    cb_wait_front(CB_KTC, D_T);
    pack_to(CB_LA);
    matmul_init<FID>(CB_QKB, CB_KTC);
    tile_regs_acquire();
    for (uint32_t i = 0; i < D_T; ++i) {
        matmul<FID>(CB_QKB, CB_KTC, i, i, 0);
    }
    const uint32_t raw = pack_la();
    reconfig_full_operand(CB_LA, CB_K);
    mul_init(CB_LA, CB_K);
    tile_regs_acquire();
    mul_tiles(CB_LA, CB_K, raw, K_MS, 0);
    uint32_t power[FACTORS];
    power[0] = pack_la();
    for (uint32_t f = 1; f < FACTORS; ++f) {
        matmul_init<FID>(CB_LA, CB_LA);
        tile_regs_acquire();
        matmul<FID>(CB_LA, CB_LA, power[f - 1], power[f - 1], 0);
        power[f] = pack_la();
    }

    // V = (I - X)(I + X^2)... diag(1, -1), from the right
    copy_from(CB_K);
    tile_regs_acquire();
    copy_tile(CB_K, K_SG, 0);
    matmul_init<FID>(CB_LA, CB_K);
    matmul<FID>(CB_LA, CB_K, power[FACTORS - 1], K_SG, 0);
    uint32_t v = pack_la();
    for (uint32_t f = FACTORS - 1; f-- > 0;) {
        copy_from(CB_LA);
        tile_regs_acquire();
        copy_tile(CB_LA, v, 0);
        matmul_init<FID>(CB_LA, CB_LA);
        matmul<FID>(CB_LA, CB_LA, power[f], v, 0);
        v = pack_la();
    }
    // rows 0..T-1 scaled by G
    reconfig_full_operand(CB_LA, CB_GAMS);
    mul_bcast_cols_init(CB_LA, CB_GAMS);
    tile_regs_acquire();
    mul_tiles_bcast_cols(CB_LA, CB_GAMS, v, 1, 0);
    v = pack_la();

    // [G o; D] = V R
    cb_wait_front(CB_R, D_T);
    cb_reserve_back(CB_D, D_T);
    matmul_init<FID>(CB_LA, CB_R);
    tile_regs_acquire();
    for (uint32_t j = 0; j < D_T; ++j) {
        matmul<FID>(CB_LA, CB_R, v, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < D_T; ++j) {
        pack_tile(j, CB_D);
    }
    tile_regs_release();
    cb_push_back(CB_D, D_T);

    cb_pop_front(CB_GB, 2);
    cb_pop_front(CB_K, K_TILES);
    cb_pop_front(CB_TOKF, 2 * D_T);
    cb_pop_front(CB_GAMS, 2);
    cb_pop_front(CB_QKB, D_T);
    cb_pop_front(CB_KTC, D_T);
    cb_pop_front(CB_R, D_T);
    cb_pop_front(CB_S, S_T);
    cb_pop_front(CB_LA, la_next);
}

// o * rsqrt(mean(o^2) + eps) * norm_weight * sigmoid(z)
FORCE_INLINE void gated_norm(uint32_t eps) {
    cb_wait_front(CB_O, D_T);
    squares(CB_O, 1);
    inverse_norms(1, INV_DIM, eps, ONE);
    cb_wait_front(CB_INV, 1);
    cb_wait_front(CB_Z, D_T);
    pack_to(CB_OUT);
    cb_reserve_back(CB_OUT, D_T);
    tile_regs_acquire();
    reconfig_full_operand(CB_O, CB_INV);
    mul_bcast_cols_init(CB_O, CB_INV);
    for (uint32_t j = 0; j < D_T; ++j) {
        mul_tiles_bcast_cols(CB_O, CB_INV, j, 0, j);
    }
    copy_from(CB_C);
    for (uint32_t j = 0; j < D_T; ++j) {
        copy_tile(CB_C, 2 + j, D_T + j);
    }
    mul_binary_tile_init();
    for (uint32_t j = 0; j < D_T; ++j) {
        mul_binary_tile(j, D_T + j, j, RM);
    }
    copy_from(CB_Z);
    for (uint32_t j = 0; j < D_T; ++j) {
        copy_tile(CB_Z, j, D_T + j);
    }
    sigmoid_tile_init();
    for (uint32_t j = 0; j < D_T; ++j) {
        sigmoid_rows<T>(D_T + j);
    }
    mul_binary_tile_init();
    for (uint32_t j = 0; j < D_T; ++j) {
        mul_binary_tile(j, D_T + j, j, RM);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < D_T; ++j) {
        pack_tile(j, CB_OUT);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, D_T);
    cb_pop_front(CB_O, D_T);
    cb_pop_front(CB_INV, 1);
    cb_pop_front(CB_Z, D_T);
    cb_pop_front(CB_C, 2 + D_T);
    cb_pop_front(CB_ONES, 1);
}

void kernel_main() {
    const uint32_t eps = get_arg_val<uint32_t>(1);
    const uint32_t lane0 = get_arg_val<uint32_t>(2);
    const uint32_t lane_step = get_arg_val<uint32_t>(3);
    compute_kernel_hw_startup(CB_XS, CB_CW, CB_QKV);
    for (uint32_t lane = lane0; lane < LANES; lane += lane_step) {
        cb_wait_front(CB_META, 1);
        if (!read_tile_value(CB_META, 0, 2)) {
            cb_pop_front(CB_META, 1);
            continue;
        }
        convolve();
        normalize();
        gates();
        fold();
        la_next = 0;
        chunk();
        gated_norm(eps);
    }
}
