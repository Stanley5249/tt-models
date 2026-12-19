// Writes a head's scaled queries and r (see heads.hpp).
// compile-time args: heads.hpp's + accessor (out). runtime args: [out, first page of the queries, page of r]
#include "api/dataflow/dataflow_api.h"
#include "heads.hpp"

constexpr auto args = TensorAccessorArgs<3>();

void kernel_main() {
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), SHORT);
    const uint32_t page = get_arg_val<uint32_t>(1);
    cb_wait_front(CB_OUT, DT + 1);
    for (uint32_t d = 0; d <= DT; ++d) {
        noc_async_write(
            get_read_ptr(CB_OUT) + d * SHORT, out.get_noc_addr(d < DT ? page + d : get_arg_val<uint32_t>(2)), SHORT);
    }
    noc_async_write_barrier();
}
