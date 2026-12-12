// Worker: passes its prefetched weights to the compute kernel.
#include "api/dataflow/dataflow_api.h"
#include "ring.hpp"

void kernel_main() {
    Ring ring = make_ring(1);
    ring.feed(1, get_arg_val<uint32_t>(0));  // CB_W
    noc_async_atomic_barrier();
}
