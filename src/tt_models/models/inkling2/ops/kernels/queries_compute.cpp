// Limits the rows of a head's queries and r, and scales them (see heads.hpp).
// compile-time args: heads.hpp's. runtime args: the numbers of push_scale for the queries, and those for r
#include "heads_compute.hpp"

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_X, CB_SQUARE);
    cb_wait_front(CB_X, DT + 1);
    push_square(CB_X, 0, DT);
    push_scale(0);
    push_scaled(CB_X, 0, DT, FLAG);
    push_square(CB_X, DT, 1);
    push_scale(4);
    push_scaled(CB_X, DT, 1, FLAG);
}
