// Hub: multicasts the input row to the whole grid.
#include "linear_hub.hpp"
#include "tail.hpp"

constexpr auto x_args = TensorAccessorArgs<NEXT_CT + 5>();

void kernel_main() {
    const uint32_t sem = multicast_input(x_args);
#ifdef GUESS_INPUTS
    // The guessers of ops/guess.py get the input of the layer, which lies on this core. Runtime arguments: its
    // address there, the semaphore that counts inputs, the cores, then its address here.
    const uint32_t input = get_arg_val<uint32_t>(3 + GUESS_INPUTS);
    for (uint32_t i = 0; i < GUESS_INPUTS; ++i) {
        const uint32_t at = get_arg_val<uint32_t>(3 + i);
        noc_async_write(input, get_noc_addr(at >> 16, at & 0xFFFF, get_arg_val<uint32_t>(1)), GUESS_INPUT_TILES * BF16_TILE);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < GUESS_INPUTS; ++i) {
        const uint32_t at = get_arg_val<uint32_t>(3 + i);
        noc_semaphore_inc(get_noc_addr(at >> 16, at & 0xFFFF, get_arg_val<uint32_t>(2)), 1);
    }
    noc_async_atomic_barrier();
#endif
    serve_norm_rounds((N_T + COLS - 1) / COLS, X0, Y0, X1, Y1, DESTS);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = 0;
}
