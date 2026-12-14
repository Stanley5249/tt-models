// Hub: multicasts the input row to the whole grid.
#include "linear_hub.hpp"
#include "tail.hpp"

constexpr auto x_args = TensorAccessorArgs<NEXT_CT + 5>();

void kernel_main() {
    const uint32_t sem = multicast_input(x_args);
    serve_norm_rounds((N_T + COLS - 1) / COLS, X0, Y0, X1, Y1, DESTS);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = 0;
}
