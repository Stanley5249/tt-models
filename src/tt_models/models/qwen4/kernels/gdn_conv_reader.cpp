#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TILES = get_compile_time_arg_val(2);
constexpr uint32_t TOKENS = get_compile_time_arg_val(3);
constexpr uint32_t TAPS = get_compile_time_arg_val(4);
constexpr uint32_t TILE_BYTES = 2048;

// Both live rows are in the top two faces of a [32,32] tile.
void copy_row(void* dst, uint32_t row, const void* src) {
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    const auto* in = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t face = 0; face < 2; ++face) {
        for (uint32_t i = 0; i < 8; ++i) {
            out[face * 128 + row * 8 + i] = in[face * 128 + i];
        }
    }
}

template <uint32_t I, uint32_t Offset>
void read_taps(uint32_t col, uint32_t sample, uint32_t weight) {
    constexpr auto x_args = TensorAccessorArgs<Offset>();
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(I), TILE_BYTES);
    const uint32_t dst = I < TAPS ? sample : weight;
    noc_async_read(x.get_noc_addr(col), dst + (I % TAPS) * TILE_BYTES, TILE_BYTES);
    if constexpr (I + 1 < TAPS * 2) {
        read_taps<I + 1, x_args.next_compile_time_args_offset()>(col, sample, weight);
    }
}

void kernel_main() {
    const uint32_t first = get_absolute_logical_y() * get_compile_time_arg_val(0) + get_absolute_logical_x();
    constexpr uint32_t stride = get_compile_time_arg_val(1);
    for (uint32_t col = first; col < TILES; col += stride) {
        cb_reserve_back(0, TAPS);
        cb_reserve_back(1, TAPS);
        const uint32_t sample = get_write_ptr(0);
        const uint32_t weight = get_write_ptr(1);
        read_taps<0, 5>(col, sample, weight);
        noc_async_read_barrier();
        if constexpr (TOKENS == 2) {
            for (uint32_t tap = 0; tap < TAPS - 1; ++tap) {
                copy_row(
                    reinterpret_cast<void*>(sample + tap * TILE_BYTES),
                    1,
                    reinterpret_cast<const void*>(sample + (tap + 1) * TILE_BYTES));
            }
            for (uint32_t tap = 0; tap < TAPS; ++tap) {
                auto* w = reinterpret_cast<void*>(weight + tap * TILE_BYTES);
                copy_row(w, 1, w);
            }
        }
        cb_push_back(0, TAPS);
        cb_push_back(1, TAPS);
    }
}
