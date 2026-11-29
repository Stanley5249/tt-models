// Start of a decode step: the norm round of the first layer on the embedding rows.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "tail_compute.hpp"

void kernel_main() {
    compute_kernel_hw_startup(CB_Z, CB_Z, CB_SQ);
    norm_round<0>(CB_Z, 16, get_compile_time_arg_val(0), 0);
}
