#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TILES = get_compile_time_arg_val(2);
constexpr uint32_t COLUMNS = get_compile_time_arg_val(3);
constexpr uint32_t BLOCK_COLUMNS = get_compile_time_arg_val(4);
constexpr uint32_t GATE_COLUMNS = get_compile_time_arg_val(5);
constexpr uint32_t GATE_TILE = get_compile_time_arg_val(6);
constexpr uint32_t ROWS = get_compile_time_arg_val(7);
constexpr uint32_t TILE_BYTES = 2048;
constexpr auto residual_args = TensorAccessorArgs<8>();
constexpr auto block_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
constexpr auto gate_args = TensorAccessorArgs<block_args.next_compile_time_args_offset()>();

void kernel_main() {
    const auto residual = TensorAccessor(residual_args, get_common_arg_val<uint32_t>(0), TILE_BYTES);
    const auto block = TensorAccessor(block_args, get_common_arg_val<uint32_t>(1), TILE_BYTES);
    const auto gates = TensorAccessor(gate_args, get_common_arg_val<uint32_t>(2), TILE_BYTES);
    const uint32_t first = get_absolute_logical_y() * get_compile_time_arg_val(0) + get_absolute_logical_x();
    constexpr uint32_t stride = get_compile_time_arg_val(1);
    cb_reserve_back(3, 1);
    const uint32_t raw_addr = get_write_ptr(3);
    const auto* raw = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(raw_addr);
    uint32_t cached_row = TILES;
    for (uint32_t page = first; page < TILES; page += stride) {
        const uint32_t row = page / COLUMNS;
        const uint32_t col = page % COLUMNS;
        const uint32_t stream = col / BLOCK_COLUMNS;
        cb_reserve_back(0, 1);
        cb_reserve_back(1, 1);
        cb_reserve_back(2, 1);
        noc_async_read(residual.get_noc_addr(page), get_write_ptr(0), TILE_BYTES);
        noc_async_read(
            block.get_noc_addr(row * BLOCK_COLUMNS + col % BLOCK_COLUMNS), get_write_ptr(1), TILE_BYTES);
        if (row != cached_row) {
            noc_async_read(gates.get_noc_addr(row * GATE_COLUMNS + GATE_TILE), raw_addr, TILE_BYTES);
            cached_row = row;
        }
        noc_async_read_barrier();

        // Place the gate for this stream in the first column of each live row.
        auto* gate = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(2));
        const uint32_t live = ROWS - row * 32 < 32 ? ROWS - row * 32 : 32;
        for (uint32_t r = 0; r < live; ++r) {
            const uint32_t left = (r / 16) * 512 + (r % 16) * 16;
            gate[left] = gate[left + 256] = raw[left + stream];
        }
        cb_push_back(0, 1);
        cb_push_back(1, 1);
        cb_push_back(2, 1);
    }
}
