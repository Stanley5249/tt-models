// mix_gate writer: the CJ mixed tiles of every unit into mixed [1, 1, T, H].
#include "api/dataflow/dataflow_api.h"
#include "mix_prefill.hpp"

constexpr uint32_t H_T = get_compile_time_arg_val(0);
constexpr uint32_t CJ = get_compile_time_arg_val(2);
constexpr auto out_args = TensorAccessorArgs<3>();

void kernel_main() {
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), TB);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    for (uint32_t k = first; k < first + count; ++k) {
        cb_wait_front(CB_MIX, CJ);
        uint32_t src = get_read_ptr(CB_MIX);
        for (uint32_t i = 0; i < CJ; ++i, src += TB) {
            noc_async_write(src, out.get_noc_addr(k * CJ + i), TB);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_MIX, CJ);
    }
    noc_async_write_barrier();
}
