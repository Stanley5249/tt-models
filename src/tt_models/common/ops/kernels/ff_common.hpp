// Compile-time arguments and the expert schedule shared by the feed-forward kernels.
#pragma once
#include <cstdint>
#include "rows.hpp"

constexpr uint32_t CB_X = 0;      // [1, H_T] input, multicast by the hub
constexpr uint32_t CB_GU = 1;     // gate/up units of this worker
constexpr uint32_t CB_RW = 2;     // routing weight tiles of a unit's expert
constexpr uint32_t CB_CTL = 3;    // per batch: (units of this worker, experts), experts 0 ends
constexpr uint32_t CB_H = 4;      // this worker's intermediates on their way to the hub
constexpr uint32_t CB_HM = 5;     // [SLOTS][1, K] all intermediates of a batch, multicast by the hub
constexpr uint32_t CB_D = 6;      // [K, DC] down blocks of a batch
constexpr uint32_t CB_ACC = 7;    // [1, DC] fp32 running output
constexpr uint32_t CB_ROUTE = 8;  // [TILE_H, E] dense bf16 routing weights
constexpr uint32_t CB_LIST = 9;   // reader to writer: the number of selected experts, then their ids
constexpr uint32_t CB_OUT = 16;

constexpr uint32_t SEM_X = 0;    // workers: x has arrived
constexpr uint32_t SEM_CNT = 1;  // hub: h units received in slot 0, see `sem_count`
constexpr uint32_t SEM_H = 2;    // workers: number of h batches multicast
constexpr uint32_t SEM_ACK = 3;  // hub: how often a down worker finished a batch

// Batch b uses slot b % SLOTS of CB_HM. With more than one, a batch is computed while the hub still collects or
// sends those before it.
#ifndef SLOTS
#define SLOTS 1
#endif
constexpr uint32_t sem_count(uint32_t slot) { return slot == 0 ? SEM_CNT : 7 + slot; }

// x is one tile row of TILE_H tokens.
constexpr uint32_t H_T = get_compile_time_arg_val(0);
constexpr uint32_t I_T = get_compile_time_arg_val(1);
constexpr uint32_t E = get_compile_time_arg_val(2);
constexpr uint32_t BATCH = get_compile_time_arg_val(3);   // experts per batch
constexpr uint32_t STRIDE = get_compile_time_arg_val(4);  // workers, which are also the down block slots per expert
constexpr uint32_t DOWN_WORKERS = get_compile_time_arg_val(5);
constexpr uint32_t DC = get_compile_time_arg_val(6);  // output column tiles per down worker
constexpr uint32_t BANKS = get_compile_time_arg_val(7);
constexpr uint32_t PER_BANK = get_compile_time_arg_val(8);
constexpr uint32_t W_TILE = get_compile_time_arg_val(9);
constexpr bool ROUTED = get_compile_time_arg_val(10) == 1;
constexpr uint32_t HUB_X = get_compile_time_arg_val(11);
constexpr uint32_t HUB_Y = get_compile_time_arg_val(12);
constexpr uint32_t GATE_X = get_compile_time_arg_val(13);  // the exchange with the other chip
constexpr uint32_t GATE_Y = get_compile_time_arg_val(14);
constexpr uint32_t NEXT_CT = 15;
constexpr uint32_t GU_T = 2 * H_T;
constexpr uint32_t D_T = I_T * DC;
constexpr uint32_t TB = BF16_TILE;

// Expert ids in the list of selected experts: a byte while they fit.
template <bool WIDE>
struct ExpertIdOf {
    using type = uint8_t;
};
template <>
struct ExpertIdOf<true> {
    using type = uint16_t;
};
using ExpertId = typename ExpertIdOf<(E > 256)>::type;

#if !defined(UCK_CHLKC_UNPACK) && !defined(UCK_CHLKC_MATH) && !defined(UCK_CHLKC_PACK)
// bf16 bits of the routing weight of token t for expert e
FORCE_INLINE uint16_t route_weight(volatile tt_l1_ptr uint16_t* r, uint32_t t, uint32_t e) { return r[t * E + e]; }

// Lists the experts that any token selected, in ascending order. With ROUTE_LIST, entry ROUTE_LIST of a
// token's routing row is the number of its selected experts and the entries after it their ids, so
// the union takes a few loads instead of one per expert and token (an L1 load costs about 20 cycles).
FORCE_INLINE uint32_t selected_experts(volatile tt_l1_ptr uint16_t* route, ExpertId* list) {
    if constexpr (!ROUTED) {
        for (uint32_t e = 0; e < E; ++e) {
            list[e] = e;
        }
        return E;
    }
    uint32_t n = 0;
#ifdef ROUTE_LIST
    constexpr uint32_t WORDS = (E + 31) / 32;
    uint32_t bits[WORDS] = {};
    for (uint32_t t = 0; t < TILE_H; ++t) {
        volatile tt_l1_ptr uint16_t* row = route + t * E + ROUTE_LIST;
        const uint32_t k = row[0];
        for (uint32_t i = 1; i <= k; ++i) {
            const uint32_t e = row[i];
            bits[e >> 5] |= 1u << (e & 31);
        }
    }
    for (uint32_t w = 0; w < WORDS; ++w) {
        for (uint32_t m = bits[w]; m != 0; m &= m - 1) {
            list[n++] = w * 32 + __builtin_ctz(m);
        }
    }
    return n;
#endif
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t t = 0; t < TILE_H; ++t) {
            if (route_weight(route, t, e) != 0) {
                list[n++] = e;
                break;
            }
        }
    }
    return n;
}

// Reads the routing rows of the TILE_H tokens into CB_ROUTE (scratch, never pushed).
template <typename Accessor>
FORCE_INLINE volatile tt_l1_ptr uint16_t* read_routing(const Accessor& s) {
    const uint32_t base = get_write_ptr(CB_ROUTE);
    if constexpr (ROUTED) {
        for (uint32_t t = 0; t < TILE_H; ++t) {
            noc_async_read(s.get_noc_addr(t), base + t * 2 * E, 2 * E);
        }
        noc_async_read_barrier();
    }
    return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
}

// Units of a selected expert are numbered u = e * I_T + c and live in bank u % BANKS.
// Calls f(c, u) for the units worker `w` of `bank` owns; `seen` counts the bank's units so far.
// The workers of a bank take turns. With TILT_UNITS, where only the first of two reads down blocks
// (worker q = w * BANKS + bank reads them while q < DOWN_WORKERS), the second takes two units of three:
// for routed experts of Qwen4, a down worker's blocks are about as many bytes as a third of the units.
template <typename F>
FORCE_INLINE void for_my_units(uint32_t e, uint32_t bank, uint32_t w, uint32_t& seen, F&& f) {
    const uint32_t first = e * I_T;
#ifdef TILT_UNITS
    constexpr bool CAN_TILT = ROUTED && PER_BANK == 2;
#else
    constexpr bool CAN_TILT = false;
#endif
    const bool tilted = CAN_TILT && BANKS + bank >= DOWN_WORKERS;
    for (uint32_t c = (bank + BANKS - first % BANKS) % BANKS; c < I_T; c += BANKS) {
        const uint32_t i = seen++;
        const uint32_t owner = tilted ? (i % 3 == 0 ? 0 : 1) : i % PER_BANK;
        if (owner == w) {
            f(c, first + c);
        }
    }
}
#endif
