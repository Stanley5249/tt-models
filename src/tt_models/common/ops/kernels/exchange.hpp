// Exchange of the workers' partial outputs with the other chip, fused into a streaming program.
//
// Every worker holds DC fp32 column tiles (TILE_H rows) of a partial output. The gateway core gathers
// the tiles of all workers and sends them in a few fabric packets to the gateway of the other chip,
// which hands every worker the tiles of its counterpart. The compute kernel then adds both partials in
// fp32, so both chips get the same bits.
//
// With EXCHANGE_DIRECT (the number of packets per worker), the gateway reads the partials from the workers
// itself and writes every packet straight into the counterpart worker on the other chip, so no gateway buffer
// holds all partials. Large batches need that L1.
#pragma once
#include <cstdint>
#include "rows.hpp"

constexpr uint32_t CB_PART = 10;    // fp32 partial for the writer to send
constexpr uint32_t CB_REMOTE = 11;  // fp32 partial of the other chip, written by the gateway
constexpr uint32_t CB_TX = 12;      // gateway: partials of all workers
constexpr uint32_t CB_RX = 13;      // gateway: partials that arrived
constexpr uint32_t SEM_GATHER = 6;  // gateway: workers whose partial is ready (a bit per worker with EXCHANGE_DIRECT)
constexpr uint32_t SEM_REMOTE = 7;  // worker: the counterpart's partial has arrived

#if !defined(UCK_CHLKC_UNPACK) && !defined(UCK_CHLKC_MATH) && !defined(UCK_CHLKC_PACK)
// Worker q: waits for the partial in CB_PART, swaps it with the counterpart on the other chip, and
// publishes the counterpart's partial in CB_REMOTE.
FORCE_INLINE void exchange_partials(uint32_t q, uint32_t cols, uint32_t gate_x, uint32_t gate_y) {
    const uint32_t bytes = cols * F32_TILE;
    cb_reserve_back(CB_REMOTE, cols);
    cb_wait_front(CB_PART, cols);
#ifdef EXCHANGE_DIRECT
    // the gateway reads the partial from here, at the same address on every core
    noc_semaphore_inc(get_noc_addr(gate_x, gate_y, get_semaphore(SEM_GATHER)), 1u << q);
    noc_async_atomic_barrier();
    volatile tt_l1_ptr uint32_t* received =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REMOTE));
    noc_semaphore_wait(received, EXCHANGE_DIRECT);
    noc_semaphore_set(received, 0);
    cb_pop_front(CB_PART, cols);
    cb_push_back(CB_REMOTE, cols);
    return;
#endif
    const uint32_t tx = get_write_ptr(CB_TX);  // the same address on every core
    noc_async_write(get_read_ptr(CB_PART), get_noc_addr(gate_x, gate_y, tx + q * bytes), bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(gate_x, gate_y, get_semaphore(SEM_GATHER)), 1);
    cb_pop_front(CB_PART, cols);
    volatile tt_l1_ptr uint32_t* arrived =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REMOTE));
    noc_semaphore_wait(arrived, 1);
    noc_semaphore_set(arrived, 0);
    cb_push_back(CB_REMOTE, cols);
}
#endif
