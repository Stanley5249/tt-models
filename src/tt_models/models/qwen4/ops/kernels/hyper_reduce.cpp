// Reducer: builds the selectors, collects the workers' stacked rows, then multicasts its result
// (inverse norms or a low-rank tile) or writes the injection weights.
#include "api/dataflow/dataflow_api.h"
#include "hyper.hpp"

constexpr uint32_t X0 = get_compile_time_arg_val(NEXT_CT);
constexpr uint32_t Y0 = get_compile_time_arg_val(NEXT_CT + 1);
constexpr uint32_t X1 = get_compile_time_arg_val(NEXT_CT + 2);
constexpr uint32_t Y1 = get_compile_time_arg_val(NEXT_CT + 3);
constexpr uint32_t DESTS = get_compile_time_arg_val(NEXT_CT + 4);
constexpr auto wo_args = TensorAccessorArgs<NEXT_CT + 5>();

void kernel_main() {
    const uint32_t wo_addr = get_arg_val<uint32_t>(0);

    // selector k adds stacked row 32 k + r to token (32 k + r) % T
    cb_reserve_back(CB_RSEL, STACK_T);
    {
        uint32_t p = get_write_ptr(CB_RSEL);
        zero_l1(p, STACK_T * BF16_TILE);
        for (uint32_t k = 0; k < STACK_T; ++k, p += BF16_TILE) {
            volatile tt_l1_ptr uint16_t* sel = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t t = (32 * k + r) % TILE_H;
                sel[face_row(t, r >> 4, 2) / 2 + (r & 15)] = 0x3F80;
            }
        }
    }
    cb_push_back(CB_RSEL, STACK_T);
    // const s moves column s to column 0
    cb_reserve_back(CB_CONST, S);
    const uint32_t consts = get_write_ptr(CB_CONST);
    zero_l1(consts, S * FULL_BF16_TILE);
    for (uint32_t s = 0; s < S; ++s) {
        set_full_one(consts + s * FULL_BF16_TILE, s, 0);
    }
    cb_push_back(CB_CONST, S);

    // the sums of squares, then the inverse norms to every core
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_RIN));
    cb_reserve_back(CB_RIN, STACK_T);
    noc_semaphore_wait(arrived, W);
    cb_push_back(CB_RIN, STACK_T);
    cb_wait_front(CB_RINV, S);
    noc_async_write_multicast(
        get_read_ptr(CB_RINV), get_noc_multicast_addr(X0, Y0, X1, Y1, get_write_ptr(CB_INV)), S * F32_TILE, DESTS);
    noc_async_write_barrier();
    noc_semaphore_inc_multicast(get_noc_multicast_addr(X0, Y0, X1, Y1, get_semaphore(SEM_INV)), 1, DESTS);
    cb_pop_front(CB_RINV, S);

    // u, then the low-rank tiles to every core
    cb_reserve_back(CB_RU, WD_COLS * STACK_T);
    noc_semaphore_wait(arrived, 2 * W);
    cb_push_back(CB_RU, WD_COLS * STACK_T);
    cb_wait_front(CB_RLOW, LOW_T);
    noc_async_write_multicast(
        get_read_ptr(CB_RLOW), get_noc_multicast_addr(X0, Y0, X1, Y1, get_write_ptr(CB_LOW)), LOW_T * BF16_TILE, DESTS);
    noc_async_write_barrier();
    noc_semaphore_inc_multicast(get_noc_multicast_addr(X0, Y0, X1, Y1, get_semaphore(SEM_LOW)), 1, DESTS);
    cb_pop_front(CB_RLOW, LOW_T);
    if constexpr (COMBINE) {
        const auto wo = TensorAccessor(wo_args, wo_addr, BF16_TILE);
        cb_wait_front(CB_RW, S);
        uint32_t p = get_read_ptr(CB_RW);
        for (uint32_t s = 0; s < S; ++s, p += BF16_TILE) {
            noc_async_write(p, wo.get_noc_addr(s), BF16_TILE);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_RW, S);
    }
    noc_async_atomic_barrier();
}
