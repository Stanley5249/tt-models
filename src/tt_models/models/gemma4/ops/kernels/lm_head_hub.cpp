// LM head hub: multicasts the input row, then merges the workers' best tokens.
#include "api/dataflow/dataflow_api.h"
#include "hub_input.hpp"
#include "linear_common.hpp"

constexpr uint32_t X0 = get_compile_time_arg_val(NEXT_CT);
constexpr uint32_t Y0 = get_compile_time_arg_val(NEXT_CT + 1);
constexpr uint32_t X1 = get_compile_time_arg_val(NEXT_CT + 2);
constexpr uint32_t Y1 = get_compile_time_arg_val(NEXT_CT + 3);
constexpr uint32_t DESTS = get_compile_time_arg_val(NEXT_CT + 4);
constexpr uint32_t BATCH = get_compile_time_arg_val(NEXT_CT + 5);
constexpr auto x_args = TensorAccessorArgs<NEXT_CT + 6>();
constexpr auto b_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr uint32_t CB_BEST = 2;
constexpr uint32_t SEM_DONE = 1;
constexpr uint32_t SLOT = 256;

FORCE_INLINE int32_t fkey(uint32_t bits) { return (bits & 0x80000000u) ? int32_t(0x80000000u - bits) : int32_t(bits); }

void kernel_main() {
#ifdef ALL_BEST  // the result holds the workers' pairs after the best ones
    constexpr uint32_t PAGE = (1 + STRIDE) * SLOT;
#else
    constexpr uint32_t PAGE = SLOT;
#endif
    const auto s_b = TensorAccessor(b_args, get_arg_val<uint32_t>(1), PAGE);
    const uint32_t x = get_write_ptr(CB_X);
    const uint32_t src = local_input<BF16_TILE>(x_args, get_arg_val<uint32_t>(0), x, K_T);
    noc_async_write_multicast(src, get_noc_multicast_addr(X0, Y0, X1, Y1, x), K_T * BF16_TILE, DESTS);
    const uint32_t sem = get_semaphore(SEM_X);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = 1;
    noc_semaphore_set_multicast(sem, get_noc_multicast_addr(X0, Y0, X1, Y1, sem), DESTS);
    noc_async_write_barrier();

    volatile tt_l1_ptr uint32_t* done =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_DONE));
    noc_semaphore_wait(done, STRIDE);
    const uint32_t base = get_write_ptr(CB_BEST);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    for (uint32_t b = 0; b < BATCH; ++b) {
        uint32_t top = 0;
        int32_t m = int32_t(0x80000000u);
        for (uint32_t q = 0; q < STRIDE; ++q) {
            volatile tt_l1_ptr uint32_t* slot = out + (1 + q) * (SLOT / 4);
            const int32_t k = fkey(slot[2 * b]);
            // ties go to the lowest token id, as a host argmax does
            if (q == 0 || k > m || (k == m && slot[2 * b + 1] < out[(1 + top) * (SLOT / 4) + 2 * b + 1])) {
                m = k;
                top = q;
            }
        }
        out[2 * b] = out[(1 + top) * (SLOT / 4) + 2 * b];
        out[2 * b + 1] = out[(1 + top) * (SLOT / 4) + 2 * b + 1];
    }
    noc_async_write(base, s_b.get_noc_addr(0), PAGE);
    noc_async_write_barrier();
}
