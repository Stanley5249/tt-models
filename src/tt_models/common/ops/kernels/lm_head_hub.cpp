// LM head hub: multicasts the input row, then merges the workers' best tokens.
#include "linear_hub.hpp"

constexpr uint32_t BATCH = get_compile_time_arg_val(NEXT_CT + 5);
constexpr auto x_args = TensorAccessorArgs<NEXT_CT + 6>();
constexpr auto b_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr uint32_t CB_BEST = 2;
constexpr uint32_t SEM_DONE = 1;
constexpr uint32_t SLOT = 256;

FORCE_INLINE int32_t fkey(uint32_t bits) { return (bits & 0x80000000u) ? int32_t(0x80000000u - bits) : int32_t(bits); }

void kernel_main() {
    const auto s_b = TensorAccessor(b_args, get_arg_val<uint32_t>(1), SLOT);
    multicast_input(x_args);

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
    noc_async_write(base, s_b.get_noc_addr(0), SLOT);
    noc_async_write_barrier();
}
