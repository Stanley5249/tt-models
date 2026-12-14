// Sampling head hub: multicasts the input row.
#include "linear_hub.hpp"

constexpr auto x_args = TensorAccessorArgs<NEXT_CT + 5>();

void kernel_main() {
    multicast_input(x_args);
}
