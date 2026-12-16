// Worker: streams its gate/up units and its down blocks from its DRAM bank, batch by batch.
#include "api/dataflow/dataflow_api.h"
#include "ff_common.hpp"
#include "ring.hpp"

constexpr auto r_args = TensorAccessorArgs<NEXT_CT>();

#ifdef EARLY_E
// The dense MLP runs before the experts, and its weights come from the prefetcher. So once the router next to
// it has chosen the experts, this worker reads the down blocks of their first batch to where the experts'
// program looks for them.
constexpr auto early_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();

FORCE_INLINE void read_early_blocks(uint32_t bank, uint32_t q, uint32_t arg) {
    const auto s_r = TensorAccessor(early_args, get_arg_val<uint32_t>(arg + 3), 2 * EARLY_E);
    const uint32_t d_addr = get_arg_val<uint32_t>(arg + 4);
    uint32_t to = get_arg_val<uint32_t>(arg + 5);
    volatile tt_l1_ptr uint32_t* routed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROUTED));
    noc_semaphore_wait(routed, get_arg_val<uint32_t>(arg + 6));
    noc_semaphore_set(routed, 0);
    const DramClaim claim(arg);
    const uint32_t route = get_write_ptr(CB_ROUTE);
    for (uint32_t t = 0; t < TILE_H; ++t) {
        noc_async_read(s_r.get_noc_addr(t), route + t * 2 * EARLY_E, 2 * EARLY_E);
    }
    noc_async_read_barrier();
    uint32_t n = 0;
    for (uint32_t e = 0; e < EARLY_E && n < EARLY_BLOCKS; ++e) {
        for (uint32_t t = 0; t < TILE_H; ++t) {
            if (reinterpret_cast<volatile tt_l1_ptr uint16_t*>(route)[t * EARLY_E + e] != 0) {
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, d_addr + (e * STRIDE + q) / BANKS * EARLY_BYTES),
                    to + n++ * EARLY_BYTES,
                    EARLY_BYTES);
                break;
            }
        }
    }
    noc_async_read_barrier();
}
#endif

void kernel_main() {
    const uint32_t route_addr = get_arg_val<uint32_t>(0);
    const uint32_t gu_addr = get_arg_val<uint32_t>(1);
    const uint32_t d_addr = get_arg_val<uint32_t>(2);
    const uint32_t bank = get_arg_val<uint32_t>(3);
    const uint32_t w = get_arg_val<uint32_t>(4);
    const uint32_t q = get_arg_val<uint32_t>(5);
    const auto s_r = TensorAccessor(r_args, route_addr, 2 * E);

#ifdef CLAIM_DRAM
    const DramClaim claim(6);
#endif
    volatile tt_l1_ptr uint16_t* route = read_routing(s_r);
    if constexpr (ROUTED) {
        // routing weight tiles start as zeros; only the rows of real tokens are written later
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        constexpr uint32_t bytes = 4 * TB;
        for (uint32_t i = 0; i < bytes; i += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, get_write_ptr(CB_RW) + i, bytes - i < MEM_ZEROS_SIZE ? bytes - i : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
    }
    cb_reserve_back(CB_LIST, 1);
    volatile tt_l1_ptr ExpertId* page = reinterpret_cast<volatile tt_l1_ptr ExpertId*>(get_write_ptr(CB_LIST));
    ExpertId list[E];
    const uint32_t n = selected_experts(route, list);
    page[0] = n;
    for (uint32_t i = 0; i < n; ++i) {
        page[1 + i] = list[i];
    }
    cb_push_back(CB_LIST, 1);
    const uint32_t gu_bytes = GU_T * W_TILE;
    const uint32_t d_bytes = D_T * W_TILE;
    uint32_t seen = 0;
#ifdef PREFETCHED
    static_assert(!ROUTED);
    Ring ring = make_ring(8);
#endif
    for (uint32_t b = 0; b < n; b += BATCH) {
        const uint32_t nb = n - b < BATCH ? n - b : BATCH;
        uint32_t mine = 0, probe = seen;
        for (uint32_t i = b; i < b + nb; ++i) {
            for_my_units(list[i], bank, w, probe, [&](uint32_t, uint32_t) { ++mine; });
        }
        cb_reserve_back(CB_CTL, 1);
        volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_CTL));
        ctl[0] = mine;
        ctl[1] = nb;
        cb_push_back(CB_CTL, 1);
#ifdef PREFETCHED
        ring.feed(CB_GU, get_arg_val<uint32_t>(6));
        ring.feed(CB_D, get_arg_val<uint32_t>(7));
#else
        for (uint32_t i = b; i < b + nb; ++i) {
            const uint32_t e = list[i];
            for_my_units(e, bank, w, seen, [&](uint32_t, uint32_t u) {
                cb_reserve_back(CB_GU, GU_T);
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, gu_addr + (u / BANKS) * gu_bytes),
                    get_write_ptr(CB_GU),
                    gu_bytes);
                if constexpr (ROUTED) {
                    cb_reserve_back(CB_RW, 1);
                    volatile tt_l1_ptr uint32_t* rw =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_RW));
                    for (uint32_t t = 0; t < TILE_H; ++t) {
                        const uint32_t v = route_weight(route, t, e);
                        const uint32_t vv = (v << 16) | v;
                        for (uint32_t f = 0; f < 2; ++f) {
                            volatile tt_l1_ptr uint32_t* p =
                                rw + face_row(t, f, 2) / 4;
                            for (uint32_t j = 0; j < 8; ++j) {
                                p[j] = vv;
                            }
                        }
                    }
                    cb_push_back(CB_RW, 1);
                }
                noc_async_read_barrier();
                cb_push_back(CB_GU, GU_T);
            });
        }
        if (q < DOWN_WORKERS) {
            cb_reserve_back(CB_D, nb * D_T);
            uint32_t p = get_write_ptr(CB_D);
#ifdef READ_EARLY  // the program before this one has read the first blocks
            const uint32_t there = b > 0 ? 0 : nb < READ_EARLY ? nb : READ_EARLY;
            cb_push_back(CB_D, there * D_T);
            p += there * d_bytes;
#else
            constexpr uint32_t there = 0;
#endif
            for (uint32_t i = b + there; i < b + nb; ++i, p += d_bytes) {
#ifdef COMPACT_DOWN
                const uint32_t shard = list[i] * DOWN_WORKERS + q;
                const uint32_t down_bank = shard % BANKS;
#else
                const uint32_t shard = list[i] * STRIDE + q;
                const uint32_t down_bank = bank;
#endif
                noc_async_read_set_trid(1 + i - b);
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(down_bank, d_addr + (shard / BANKS) * d_bytes), p, d_bytes);
            }
            // the blocks are used one by one, as they arrive
            for (uint32_t i = there; i < nb; ++i) {
                noc_async_read_barrier_with_trid(1 + i);
                cb_push_back(CB_D, D_T);
            }
            noc_async_read_set_trid(0);
        }
#endif
    }
    cb_reserve_back(CB_CTL, 1);
    volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_CTL));
    ctl[0] = 0;
    ctl[1] = 0;
    cb_push_back(CB_CTL, 1);
#ifdef EARLY_E
    if (q < DOWN_WORKERS) {
        read_early_blocks(bank, q, 14);
    }
#endif
}
