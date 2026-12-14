// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(1);
    const uint32_t c0 = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_x = 0, cb_g = 2, cb_scaler = 6, cb_recv = 9, cb_stage = 11;
    constexpr uint32_t per = get_compile_time_arg_val(0);
    constexpr uint32_t N = get_compile_time_arg_val(1);
    constexpr uint32_t RT = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();
    constexpr auto gamma_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t f32_tile_words = 1024;

    CircularBuffer cx(cb_x), cg(cb_g), cs(cb_scaler), crecv(cb_recv);
    // the receive tiles: zero (columns >= N and the padding must read as zero), filled after the exchange
    crecv.reserve_back(RT);
    volatile tt_l1_ptr uint32_t* recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_recv));
    for (uint32_t i = 0; i < RT * f32_tile_words; ++i) {
        recv[i] = 0;
    }
    auto read_tiles = [&](auto& acc, CircularBuffer& cb) {
        cb.reserve_back(per);
        const uint32_t base = get_write_ptr(cb.get_cb_id());
        for (uint32_t c = 0; c < per; ++c) {
            noc_async_read(acc.get_noc_addr(c0 + c), base + c * tile_bytes, tile_bytes);
        }
    };
    const auto x = TensorAccessor(x_args, x_addr, tile_bytes);
    const auto gamma = TensorAccessor(gamma_args, gamma_addr, tile_bytes);
    read_tiles(x, cx);
    read_tiles(gamma, cg);
    // unit scaler for the FPU row reduce: bf16 1.0 in the first row of every face, zeros elsewhere
    cs.reserve_back(1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < tile_bytes / 4; ++i) {
            p[i] = 0;
        }
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t j = 0; j < 8; ++j) {
                p[f * 128 + j] = 0x3F803F80u;
            }
        }
    }
    cs.push_back(1);
    noc_async_read_barrier();
    cx.push_back(per);
    cg.push_back(per);
    // the N partial-sum blocks -> columns of the receive tiles
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait_min(sem, N);
    noc_semaphore_set(sem, 0);
    volatile tt_l1_ptr uint32_t* stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_stage));
    for (uint32_t j = 0; j < N; ++j) {
        const uint32_t jt = j >> 5, jc = j & 31;
        volatile tt_l1_ptr uint32_t* blk = stage + j * 32;
        volatile tt_l1_ptr uint32_t* tile = recv + jt * f32_tile_words;
        for (uint32_t r = 0; r < 32; ++r) {
            tile[((r >> 4) * 2 + (jc >> 4)) * 256 + (r & 15) * 16 + (jc & 15)] = blk[r];
        }
    }
    crecv.push_back(RT);
}
