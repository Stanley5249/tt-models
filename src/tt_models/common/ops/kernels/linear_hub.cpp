// Hub: multicasts the input row to the whole grid.
#include "api/dataflow/dataflow_api.h"
#include "hub_input.hpp"
#include "linear_common.hpp"
#include "tail.hpp"

constexpr uint32_t X0 = get_compile_time_arg_val(NEXT_CT);
constexpr uint32_t Y0 = get_compile_time_arg_val(NEXT_CT + 1);
constexpr uint32_t X1 = get_compile_time_arg_val(NEXT_CT + 2);
constexpr uint32_t Y1 = get_compile_time_arg_val(NEXT_CT + 3);
constexpr uint32_t DESTS = get_compile_time_arg_val(NEXT_CT + 4);
constexpr auto x_args = TensorAccessorArgs<NEXT_CT + 5>();

void kernel_main() {
    const uint32_t x = get_write_ptr(CB_X);
    const uint32_t src = local_input<BF16_TILE>(x_args, get_arg_val<uint32_t>(0), x, K_T);
    noc_async_write_multicast(src, get_noc_multicast_addr(X0, Y0, X1, Y1, x), K_T * BF16_TILE, DESTS);
    const uint32_t sem = get_semaphore(SEM_X);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = 1;
    noc_semaphore_set_multicast(sem, get_noc_multicast_addr(X0, Y0, X1, Y1, sem), DESTS);
    noc_async_write_barrier();
    serve_norm_rounds((N_T + COLS - 1) / COLS, X0, Y0, X1, Y1, DESTS);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = 0;
}
