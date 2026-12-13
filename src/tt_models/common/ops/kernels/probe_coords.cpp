// Writes the physical NoC 0 coordinates of this core into its shard of the output tensor.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t id = NOC_CMD_BUF_READ_REG(0, 0, NOC_NODE_ID);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    out[0] = id & NOC_NODE_ID_MASK;
    out[1] = (id >> NOC_ADDR_NODE_ID_BITS) & NOC_NODE_ID_MASK;
}
