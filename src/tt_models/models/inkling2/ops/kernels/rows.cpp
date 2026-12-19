// Converts the first ROWS rows of a tile row between tiles of 32 rows and tiles of ROWS rows, the pages
// of `program.row_tiles`.
// compile-time args: [ROWS, columns, 1 to shorten the tiles or 0 to fill up whole ones, 1 to
// start at row 16] + accessors (x, out)
// runtime args: [x, out]
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"

constexpr uint32_t ROWS = get_compile_time_arg_val(0);
constexpr uint32_t COLS = get_compile_time_arg_val(1);
constexpr bool SHORTEN = get_compile_time_arg_val(2) == 1;
constexpr auto x_args = TensorAccessorArgs<4>();
constexpr auto o_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr uint32_t FIRST = get_compile_time_arg_val(3) * 2 * FACE16;
constexpr uint32_t WHOLE = 2048, SHORT = ROWS * 64, HALF = ROWS * 32;
static_assert(ROWS <= 16, "a short tile has one pair of faces");

void kernel_main() {
    const auto s_x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), SHORTEN ? WHOLE : SHORT);
    const auto s_o = TensorAccessor(o_args, get_arg_val<uint32_t>(1), SHORTEN ? SHORT : WHOLE);
    const uint32_t l1 = get_write_ptr(0);
    for (uint32_t c = 0; c < COLS; ++c) {
        const uint64_t from = s_x.get_noc_addr(c) + FIRST;
        if constexpr (SHORTEN) {
            noc_async_read(from, l1 + c * SHORT, HALF);
            noc_async_read(from + FACE16, l1 + c * SHORT + HALF, HALF);
        } else {
            noc_async_read(from, l1 + c * SHORT, SHORT);
        }
    }
    noc_async_read_barrier();
    for (uint32_t c = 0; c < COLS; ++c) {
        const uint64_t to = s_o.get_noc_addr(c);
        if constexpr (SHORTEN) {
            noc_async_write(l1 + c * SHORT, to, SHORT);
        } else {
            noc_async_write(l1 + c * SHORT, to, HALF);
            noc_async_write(l1 + c * SHORT + HALF, to + FACE16, HALF);
        }
    }
    noc_async_write_barrier();
}
