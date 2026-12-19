// Worker: hands the multicast input to the compute kernel and writes the output column tiles.
#include "api/dataflow/dataflow_api.h"
#include "exchange.hpp"
#include "linear_common.hpp"
#include "tail.hpp"

constexpr auto out_args = TensorAccessorArgs<NEXT_CT>();
constexpr uint32_t HUB_X = get_compile_time_arg_val(out_args.next_compile_time_args_offset());
constexpr uint32_t HUB_Y = get_compile_time_arg_val(out_args.next_compile_time_args_offset() + 1);
constexpr uint32_t TAIL_CT = out_args.next_compile_time_args_offset() + 2;

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t q = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const auto s_out = TensorAccessor(out_args, out_addr, OUT_TILE);
    volatile tt_l1_ptr uint32_t* x_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X));
#if TAIL > 0
    const TailWriter<TAIL_CT> tail{3, q, COLS};
    tail.load();
#endif
    cb_reserve_back(CB_X, INPUTS * K_T);
#if INPUTS > 1
    noc_semaphore_wait_min(x_ready, get_arg_val<uint32_t>(3) + 1);  // the input that this worker's block takes
#else
    noc_semaphore_wait(x_ready, 1);
#endif
    cb_push_back(CB_X, INPUTS * K_T);
    if constexpr (EXCHANGE) {
        exchange_partials(q, COLS, GATE_X, GATE_Y);
    }
#if TAIL > 0
    tail.run(HUB_X, HUB_Y, CB_OUT);
#else
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t first = (q + i * STRIDE) * COLS;
        cb_wait_front(CB_OUT, COLS);
        uint32_t p = get_read_ptr(CB_OUT);
        for (uint32_t c = 0; c < COLS; ++c, p += OUT_TILE) {
            if (first + c < N_T) {
                noc_async_write(p, s_out.get_noc_addr(first + c), OUT_TILE);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, COLS);
    }
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
