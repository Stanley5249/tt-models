// RMSNorm rounds that run inside a streaming program, after the exchange between the chips.
//
// Every worker holds DC column tiles of a tensor y of H_T columns. In a norm round it sends the
// per-token sum of squares of its columns to the hub; the hub adds all of them and multicasts
// inv = 1 / sqrt(mean(y^2) + eps); the workers then compute
//
//     out[o] = (y * inv * gamma[o] [+ residual]) [* scalar]
//
// The TAIL define selects what follows the projection of a program:
//   1 attention  z = residual + norm(y) g0;  then norm(z) g1, norm(z) g2, norm(z)
//   2 MLP        norm(y) g0
//   4 start      norm(y) g0
//   3 experts    t = norm(y) g0 + mlp;  z = (residual + norm(t) g1) * scalar;  norm(z) g2
#pragma once
#include <cstdint>
#include "exchange.hpp"

constexpr uint32_t CB_SQ = 14;   // worker: fp32 sum of squares of its columns, not yet reduced over columns
constexpr uint32_t CB_INV = 15;  // worker: fp32 inverse RMS in column 0
constexpr uint32_t CB_Z = 17;    // worker: bf16 output that feeds the next round
constexpr uint32_t CB_G = 18;    // worker: gamma tiles in order of use
constexpr uint32_t CB_RES = 19;  // worker: residual tiles in order of use
constexpr uint32_t CB_Y = 20;    // worker: fp32 y of the first round
constexpr uint32_t CB_SQIN = 21;  // hub: one CB_SQ tile per worker
constexpr uint32_t CB_SUM = 22;   // hub
constexpr uint32_t CB_ONES = 23;    // hub: 32-row tile with ones in column 0, which sums a row by matmul
constexpr uint32_t CB_INVOUT = 24;  // hub
constexpr uint32_t SEM_SQ = 8;   // hub: workers whose sums have arrived
constexpr uint32_t SEM_INV = 9;  // workers: rounds whose inverse has arrived

#ifndef TAIL
#define TAIL 0
#endif

struct Round {
    uint32_t outs;     // number of outputs
    uint32_t gammas;   // how many of them (the first ones) have a gamma
    bool residual;
    bool scalar;
    bool write;        // outputs go to tensors
    bool feed;         // output 0 is the input of the next round
};

#if TAIL == 1
constexpr uint32_t ROUNDS = 2;
constexpr Round ROUND[ROUNDS] = {{1, 1, true, false, true, true}, {3, 2, false, false, true, false}};
#elif TAIL == 2
constexpr uint32_t ROUNDS = 1;
constexpr Round ROUND[ROUNDS] = {{1, 1, false, false, true, false}};
#elif TAIL == 3
constexpr uint32_t ROUNDS = 3;
constexpr Round ROUND[ROUNDS] = {
    {1, 1, true, false, false, true}, {1, 1, true, true, true, true}, {1, 1, false, false, true, false}};
#elif TAIL == 4
constexpr uint32_t ROUNDS = 1;
constexpr Round ROUND[ROUNDS] = {{1, 1, false, false, true, false}};
#else
constexpr uint32_t ROUNDS = 0;
constexpr Round ROUND[1] = {{0, 0, false, false, false, false}};
#endif

constexpr uint32_t tail_gammas() {
    uint32_t n = 0;
    for (uint32_t r = 0; r < ROUNDS; ++r) {
        n += ROUND[r].gammas;
    }
    return n;
}
constexpr uint32_t tail_residuals() {
    uint32_t n = 0;
    for (uint32_t r = 0; r < ROUNDS; ++r) {
        n += ROUND[r].residual;
    }
    return n;
}
constexpr uint32_t tail_outputs() {
    uint32_t n = 0;
    for (uint32_t r = 0; r < ROUNDS; ++r) {
        n += ROUND[r].write ? ROUND[r].outs : 0;
    }
    return n;
}

#if !defined(UCK_CHLKC_UNPACK) && !defined(UCK_CHLKC_MATH) && !defined(UCK_CHLKC_PACK)
// Worker writer. Runtime args from `arg` on: gamma addresses, residual addresses, output addresses.
// All of these tensors are bf16 TILE interleaved [1, 1, 32, W] in L1 or DRAM; `TA` is the index of their
// accessor compile-time args (gammas, residuals, outputs share one accessor each).
template <uint32_t TA>
struct TailWriter {
    static constexpr auto g_args = TensorAccessorArgs<TA>();
    static constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    static constexpr auto o_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();

    uint32_t arg;
    uint32_t q;
    uint32_t cols;

    // Reads tile `page` of a gamma tensor: 32-row tiles with equal rows, of which TILE_H are needed.
    template <typename Accessor>
    static void read_gamma(const Accessor& s, uint32_t page, uint32_t dst) {
        const uint64_t src = s.get_noc_addr(page);
#if TILE_H == 32
        noc_async_read(src, dst, BF16_TILE);
#else
        noc_async_read(src, dst, 32 * TILE_H);
        noc_async_read(src + 512, dst + 32 * TILE_H, 32 * TILE_H);
#endif
    }

    // Starts reading the gammas and residuals of this worker's columns; `run` waits for them.
    void load() const {
        const uint32_t first = q * cols;
        constexpr uint32_t ng = tail_gammas(), nr = tail_residuals();
        cb_reserve_back(CB_G, ng * cols);
        uint32_t p = get_write_ptr(CB_G);
        for (uint32_t i = 0; i < ng; ++i) {
            const auto s = TensorAccessor(g_args, get_arg_val<uint32_t>(arg + i), 2048);
            for (uint32_t c = 0; c < cols; ++c, p += BF16_TILE) {
                read_gamma(s, first + c, p);
            }
        }
        if constexpr (nr > 0) {
            cb_reserve_back(CB_RES, nr * cols);
            p = get_write_ptr(CB_RES);
            for (uint32_t i = 0; i < nr; ++i) {
                const auto s = TensorAccessor(r_args, get_arg_val<uint32_t>(arg + ng + i), BF16_TILE);
                for (uint32_t c = 0; c < cols; ++c, p += BF16_TILE) {
                    noc_async_read(s.get_noc_addr(first + c), p, BF16_TILE);
                }
            }
        }
    }

    // Serves the rounds of the compute kernel and writes the outputs.
    void run(uint32_t hub_x, uint32_t hub_y, uint32_t cb_out) const {
        constexpr uint32_t ng = tail_gammas(), nr = tail_residuals();
        const uint32_t first = q * cols;
        noc_async_read_barrier();
        cb_push_back(CB_G, ng * cols);
        if constexpr (nr > 0) {
            cb_push_back(CB_RES, nr * cols);
        }
        const uint32_t sqin = get_write_ptr(CB_SQIN);  // the same address on every core
        const uint64_t hub_sem = get_noc_addr(hub_x, hub_y, get_semaphore(SEM_SQ));
        volatile tt_l1_ptr uint32_t* inv_ready =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_INV));
        uint32_t out = arg + ng + nr;
        for (uint32_t r = 0; r < ROUNDS; ++r) {
            cb_reserve_back(CB_INV, 1);
            cb_wait_front(CB_SQ, 1);
            const uint32_t src = get_read_ptr(CB_SQ);
            const uint32_t slot = sqin + q * F32_TILE;
            noc_async_write(src, get_noc_addr(hub_x, hub_y, slot), F32_TILE);
            noc_async_write_barrier();
            noc_semaphore_inc(hub_sem, 1);
            cb_pop_front(CB_SQ, 1);
            noc_semaphore_wait_min(inv_ready, r + 1);
            cb_push_back(CB_INV, 1);
            if (ROUND[r].write) {
                for (uint32_t o = 0; o < ROUND[r].outs; ++o, ++out) {
                    const auto s = TensorAccessor(o_args, get_arg_val<uint32_t>(out), BF16_TILE);
                    cb_wait_front(cb_out, cols);
                    uint32_t p = get_read_ptr(cb_out);
                    for (uint32_t c = 0; c < cols; ++c, p += BF16_TILE) {
                        noc_async_write(p, s.get_noc_addr(first + c), BF16_TILE);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, cols);
                }
            }
        }
        noc_async_write_barrier();
    }
};

// Hub: turns the workers' sums into inverses, round by round. The multicast rectangle is the whole grid.
FORCE_INLINE void serve_norm_rounds(
    uint32_t workers, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t dests) {
    if constexpr (ROUNDS == 0) {
        return;
    }
    cb_reserve_back(CB_ONES, 1);
    volatile tt_l1_ptr uint16_t* ones = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(CB_ONES));
    for (uint32_t i = 0; i < 1024; ++i) {
        ones[i] = 0;
    }
    for (uint32_t r = 0; r < 32; ++r) {
        ones[(r >> 4) * 512 + (r & 15) * 16] = 0x3F80;
    }
    cb_push_back(CB_ONES, 1);
    volatile tt_l1_ptr uint32_t* arrived =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SQ));
    const uint32_t sem_inv = get_semaphore(SEM_INV);
    const uint32_t inv = get_write_ptr(CB_INV);  // the same address on every core
    for (uint32_t r = 0; r < ROUNDS; ++r) {
        cb_reserve_back(CB_SQIN, workers);
        noc_semaphore_wait(arrived, workers);
        noc_semaphore_set(arrived, 0);
        cb_push_back(CB_SQIN, workers);
        cb_wait_front(CB_INVOUT, 1);
        noc_async_write_multicast(
            get_read_ptr(CB_INVOUT), get_noc_multicast_addr(x0, y0, x1, y1, inv), F32_TILE, dests);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_inv) = r + 1;
        noc_semaphore_set_multicast(sem_inv, get_noc_multicast_addr(x0, y0, x1, y1, sem_inv), dests);
        noc_async_writes_flushed();
        cb_pop_front(CB_INVOUT, 1);
    }
    noc_async_write_barrier();
}
#endif
