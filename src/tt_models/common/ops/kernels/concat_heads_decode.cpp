// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// ConcatHeadsDecode: per work unit (column tile c, head group g: heads g*hg .. min(H, (g+1)*hg)) read the B input
// tiles (b, c) (page b*cols + c), build the group's output tiles (h, c): row b <- row h of input tile b, rows >= B
// zero, and write them to page h*cols + c. Unit id = c * groups + g.
// A tile row r lives in faces (r/16)*2 (columns 0-15) and +1 (columns 16-31) at word offset (r%16)*8.
// Adapted for this model: the output is a `row_tiles` tensor (TILE_H rows per tile, B == TILE_H below 32).
// One core handles one unit. With GATE_FIRST, its compute kernel gates the assembled tiles before the write.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "rows.hpp"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t u = get_arg_val<uint32_t>(2);
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t cols = get_compile_time_arg_val(2);
    constexpr uint32_t hg = get_compile_time_arg_val(3);
    constexpr uint32_t groups = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile_bytes = 2048;
    const auto s_x = TensorAccessor(x_args, x_addr, tile_bytes);
    const auto s_out = TensorAccessor(out_args, out_addr, BF16_TILE);
    const uint32_t in_base = get_write_ptr(3);
    const uint32_t out_base = get_write_ptr(0);
    volatile tt_l1_ptr uint32_t* ob = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_base);
    // rows >= B of every output tile are zero: clear the padding rows of the hg staging tiles once (the copies
    // below rewrite rows < B of every tile)
    for (uint32_t t = 0; t < hg; ++t) {
        volatile tt_l1_ptr uint32_t* ot = ob + t * (BF16_TILE / 4);
        for (uint32_t b = B; b < TILE_H; ++b) {
            for (uint32_t j = 0; j < 8; ++j) {
                ot[face_row(b, 0, 2) / 4 + j] = 0;
                ot[face_row(b, 1, 2) / 4 + j] = 0;
            }
        }
    }
    const uint32_t c = u / groups;
    const uint32_t h0 = (u % groups) * hg, h1 = h0 + hg < H ? h0 + hg : H;
    for (uint32_t b = 0; b < B; ++b) {
        noc_async_read(s_x.get_noc_addr(b * cols + c), in_base + b * tile_bytes, tile_bytes);
    }
#ifdef GATE_FIRST
    constexpr auto gate_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto gate = TensorAccessor(gate_args, get_arg_val<uint32_t>(3), BF16_TILE);
    const uint32_t count = h1 - h0;
    cb_reserve_back(0, count);
    cb_reserve_back(1, count);
    for (uint32_t h = h0; h < h1; ++h) {
        noc_async_read(gate.get_noc_addr(GATE_FIRST + h * cols + c), get_write_ptr(1) + (h - h0) * BF16_TILE, BF16_TILE);
    }
#endif
    noc_async_read_barrier();
    for (uint32_t h = h0; h < h1; ++h) {
        volatile tt_l1_ptr uint32_t* ot = ob + (h - h0) * (BF16_TILE / 4);
        const uint32_t src_face = (h >> 4) * 2, src_word = (h & 15) * 8;
        for (uint32_t b = 0; b < B; ++b) {
            volatile tt_l1_ptr uint32_t* it =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(in_base + b * tile_bytes);
            for (uint32_t j = 0; j < 8; ++j) {
                ot[face_row(b, 0, 2) / 4 + j] = it[src_face * 128 + src_word + j];
                ot[face_row(b, 1, 2) / 4 + j] = it[(src_face + 1) * 128 + src_word + j];
            }
        }
    }
#ifdef GATE_FIRST
    cb_push_back(0, count);
    cb_push_back(1, count);
    cb_wait_front(2, count);
    const uint32_t result = get_read_ptr(2);
#else
    const uint32_t result = out_base;
#endif
    for (uint32_t h = h0; h < h1; ++h) {
        noc_async_write(result + (h - h0) * BF16_TILE, s_out.get_noc_addr(h * cols + c), BF16_TILE);
    }
    noc_async_write_barrier();
#ifdef GATE_FIRST
    cb_pop_front(2, count);
#endif
}
