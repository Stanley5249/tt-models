// Start of a decode step: worker q gathers its columns of the users' embedding rows into a row of tiles,
// writes them as the residual stream, and takes part in the norm round of the first layer.
// With FROM_TILES (one row): the row comes from row `token` of a tile tensor, and only the norm is an output.
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"
#include "exchange.hpp"
#include "tail.hpp"

constexpr uint32_t COLS = get_compile_time_arg_val(0);
constexpr uint32_t EMBED_PAGE = get_compile_time_arg_val(1);
constexpr uint32_t HUB_X = get_compile_time_arg_val(2);
constexpr uint32_t HUB_Y = get_compile_time_arg_val(3);
constexpr auto t_args = TensorAccessorArgs<4>();
constexpr auto e_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto x_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
constexpr uint32_t TAIL_CT = x_args.next_compile_time_args_offset();
constexpr uint32_t CB_SCRATCH = 0;
constexpr uint32_t CB_OUT = 16;

void kernel_main() {
    const uint32_t q = get_arg_val<uint32_t>(3);
    const auto s_t = TensorAccessor(t_args, get_arg_val<uint32_t>(0), 4 * TILE_H);
    const auto s_e = TensorAccessor(e_args, get_arg_val<uint32_t>(1), EMBED_PAGE);
    const auto s_x = TensorAccessor(x_args, get_arg_val<uint32_t>(2), BF16_TILE);
    const TailWriter<TAIL_CT> tail{4, q, COLS};
    tail.load();

    cb_reserve_back(CB_Z, COLS);
    const uint32_t z = get_write_ptr(CB_Z);
#ifdef FROM_TILES
    const uint32_t row = get_arg_val<uint32_t>(0);
    const uint32_t page = (row >> 5) * get_arg_val<uint32_t>(2) + q * COLS;
    const uint32_t half = (((row & 31) >> 4) * 2 * 16 + (row & 15)) * 32;
    for (uint32_t c = 0; c < COLS; ++c) {
        const uint64_t src = s_e.get_noc_addr(page + c);
        noc_async_read(src + half, z + c * BF16_TILE, 32);
        noc_async_read(src + half + 512, z + c * BF16_TILE + 32, 32);
    }
    noc_async_read_barrier();
#else
    // EMBED_SPLIT: this chip holds the columns of workers own .. own + owned - 1 of the table
    const uint32_t own = get_arg_val<uint32_t>(4 + TAIL_ARGS), owned = get_arg_val<uint32_t>(5 + TAIL_ARGS);
    const uint32_t packets = get_arg_val<uint32_t>(6 + TAIL_ARGS);
    const uint32_t gate_x = get_arg_val<uint32_t>(7 + TAIL_ARGS), gate_y = get_arg_val<uint32_t>(8 + TAIL_ARGS);
    if (q < own || q >= own + owned) {  // the other chip sends the rows
        volatile tt_l1_ptr uint32_t* received =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REMOTE));
        noc_semaphore_wait(received, packets);
        noc_semaphore_set(received, 0);
    } else {
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    noc_async_read(s_t.get_noc_addr(0), scratch, 4 * TILE_H);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* token = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    constexpr uint32_t chunk = COLS * 64;  // bytes of one row in this worker's columns
    const uint32_t rows = scratch + 4 * 32;
    for (uint32_t b = 0; b < TILE_H; ++b) {
        noc_async_read(s_e.get_noc_addr(token[b]) + (q - own) * chunk, rows + b * chunk, chunk);
    }
    noc_async_read_barrier();
    for (uint32_t b = 0; b < TILE_H; ++b) {
        volatile tt_l1_ptr uint32_t* line = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows + b * chunk);
        for (uint32_t c = 0; c < COLS; ++c) {
            for (uint32_t f = 0; f < 2; ++f) {
                volatile tt_l1_ptr uint32_t* dst =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z + c * BF16_TILE + face_row(b, f, 2));
                for (uint32_t j = 0; j < 8; ++j) {
                    dst[j] = *line++;
                }
            }
        }
    }
    noc_semaphore_inc(get_noc_addr(gate_x, gate_y, get_semaphore(SEM_GATHER)), 1u << (q - own));
    }
    for (uint32_t c = 0; c < COLS; ++c) {
        noc_async_write(z + c * BF16_TILE, s_x.get_noc_addr(q * COLS + c), BF16_TILE);
    }
    noc_async_writes_flushed();
#endif
    cb_push_back(CB_Z, COLS);
    tail.run(HUB_X, HUB_Y, CB_OUT);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
