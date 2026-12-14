// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_part = 8, cb_stage = 11, cb_send = 12, cb_out = 16;
    constexpr uint32_t per = get_compile_time_arg_val(0);
    constexpr uint32_t N = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t block_bytes = 128;

    CircularBuffer cp(cb_part);
    cp.wait_front(1);
    volatile tt_l1_ptr uint32_t* part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_part));
    const uint32_t send_addr = get_write_ptr(cb_send);
    volatile tt_l1_ptr uint32_t* send = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(send_addr);
    // Send column 0 of the partial tile to slot me on every core.
    for (uint32_t r = 0; r < 32; ++r) {
        send[r] = part[((r >> 4) * 2) * 256 + (r & 15) * 16];
    }
    const uint32_t stage_base = get_write_ptr(cb_stage);  // same L1 address on every core
    const uint32_t sem_addr = get_semaphore(0);
    for (uint32_t j = 0; j < N; ++j) {
        const uint32_t nx = get_arg_val<uint32_t>(2 + 2 * j), ny = get_arg_val<uint32_t>(3 + 2 * j);
        noc_async_write(send_addr, get_noc_addr(nx, ny, stage_base + me * block_bytes), block_bytes);
    }
    noc_async_write_barrier();
    for (uint32_t j = 0; j < N; ++j) {
        const uint32_t nx = get_arg_val<uint32_t>(2 + 2 * j), ny = get_arg_val<uint32_t>(3 + 2 * j);
        noc_semaphore_inc(get_noc_addr(nx, ny, sem_addr), 1);
    }
    noc_async_atomic_barrier();
    cp.pop_front(1);

    CircularBuffer co(cb_out);
    co.wait_front(per);
    const uint32_t src = get_read_ptr(cb_out);
    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);
    for (uint32_t c = 0; c < per; ++c) {
        noc_async_write(src + c * tile_bytes, out.get_noc_addr(me * per + c), tile_bytes);
    }
    noc_async_write_barrier();
    co.pop_front(per);
}
