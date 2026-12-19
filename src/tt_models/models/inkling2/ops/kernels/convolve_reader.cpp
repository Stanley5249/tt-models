// Reads a width tile of the input, puts the earlier inputs of every row next to it, and writes the new inputs to the
// state (see convolve.hpp).
// compile-time args: [WIDTH, PARTS, T, LANES, CHANGE] + accessors (x, state, taps, parts, change)
// runtime args: [x, state, taps, parts, change, first width tile, count]
#include "api/dataflow/dataflow_api.h"
#include "convolve.hpp"
#include "rows.hpp"

constexpr uint32_t WIDTH = get_compile_time_arg_val(0);
constexpr uint32_t PARTS = get_compile_time_arg_val(1);
constexpr uint32_t T = get_compile_time_arg_val(2);
constexpr uint32_t LANES = get_compile_time_arg_val(3);
constexpr uint32_t CHANGE = get_compile_time_arg_val(4);
constexpr auto x_args = TensorAccessorArgs<5>();
constexpr auto s_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto p_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto c_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
constexpr uint32_t BF16 = 2048;
constexpr uint32_t KEPT = 16;  // latest positions of a pass that the state needs: a step may take back some
constexpr uint32_t HEAD = 4;   // width tiles that share a change

using Words = volatile tt_l1_ptr uint32_t*;

FORCE_INLINE void copy32(uint32_t from, uint32_t to) {
    for (uint32_t w = 0; w < 8; ++w) {
        reinterpret_cast<Words>(to)[w] = reinterpret_cast<Words>(from)[w];
    }
}

FORCE_INLINE void fill32(uint32_t to, uint32_t value) {
    for (uint32_t w = 0; w < 8; ++w) {
        reinterpret_cast<Words>(to)[w] = value;
    }
}

void kernel_main() {
    const auto s_x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), BF16);
    const auto s_state = TensorAccessor(s_args, get_arg_val<uint32_t>(1), BF16);
    const auto s_taps = TensorAccessor(t_args, get_arg_val<uint32_t>(2), BF16);
    const auto s_parts = TensorAccessor(p_args, get_arg_val<uint32_t>(3));
    const auto s_change = TensorAccessor(c_args, get_arg_val<uint32_t>(4), BF16);
    const uint32_t first = get_arg_val<uint32_t>(5), count = get_arg_val<uint32_t>(6);
    const uint32_t parts_at = get_write_ptr(CB_PARTS);
    noc_async_read(s_parts.get_noc_addr(0), parts_at, PARTS * sizeof(Part));
    noc_async_read_barrier();
    volatile tt_l1_ptr Part* parts = reinterpret_cast<volatile tt_l1_ptr Part*>(parts_at);

    // Where the state keeps a position: the tile row and the row in it.
    const auto lane_row = [&](uint32_t lane, uint32_t position) { return lane * 32 + position % 32; };
    const auto snapshot_row = [&](uint32_t snapshot, uint32_t position) { return (LANES * 8 + snapshot) * 4 + position % 4; };
    const uint32_t raw = get_write_ptr(CB_RAW), raw_change = raw + T * BF16, kept = raw_change + T * BF16;
    const uint32_t saved = kept + PARTS * LAGS * 64;

    for (uint32_t c = first; c < first + count; ++c) {
        const auto state_at = [&](uint32_t row, uint32_t side) {
            return s_state.get_noc_addr(row / 32 * WIDTH + c, row16(row % 32) + side * FACE16);
        };
        cb_reserve_back(CB_X, T * TAPS);
        cb_reserve_back(CB_TAPS, TAPS);
        const uint32_t to = get_write_ptr(CB_X);
        for (uint32_t t = 0; t < T; ++t) {
            noc_async_read(s_x.get_noc_addr(t * WIDTH + c), raw + t * BF16, BF16);
        }
        for (uint32_t lag = 0; lag < TAPS; ++lag) {
            noc_async_read(s_taps.get_noc_addr(lag * WIDTH + c), get_write_ptr(CB_TAPS) + lag * BF16, BF16);
        }
        const bool changes = CHANGE && (c % HEAD == 0 || c == first);
        if (changes) {
            for (uint32_t t = 0; t < T; ++t) {
                noc_async_read(s_change.get_noc_addr(t), raw_change + t * BF16, BF16);
            }
        }
        // The LAGS inputs before every sequence's first row, two halves of 32 bytes each.
        for (uint32_t i = 0; i < PARTS; ++i) {
            volatile tt_l1_ptr Part& part = parts[i];
            if (part.count == 0 || part.position * 32 + part.to != part.start) {
                continue;  // it continues the part before it
            }
            for (uint32_t lag = 1; lag < TAPS && lag <= part.start; ++lag) {
                const uint32_t position = part.start - lag;
                const uint32_t row =
                    part.resume >= 0 ? snapshot_row(part.resume, position) : lane_row(part.lane, position);
                for (uint32_t side = 0; side < 2; ++side) {
                    noc_async_read(state_at(row, side), kept + ((i * LAGS + lag - 1) * 2 + side) * 32, 32);
                }
            }
            for (uint32_t lag = 1; part.save >= 0 && lag < TAPS; ++lag) {
                const uint32_t position = part.save_at - lag;
                for (uint32_t side = 0; side < 2 && position < part.start; ++side) {
                    const uint32_t to = saved + ((i * LAGS + lag - 1) * 2 + side) * 32;
                    noc_async_read(state_at(lane_row(part.lane, position), side), to, 32);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_TAPS, TAPS);

        // Where the input of a position lies, or 0 before the sequence.
        uint32_t span = 0;  // the part that starts the current sequence
        const auto find = [&](volatile tt_l1_ptr Part& part, uint32_t row, uint32_t position, uint32_t back) -> uint32_t {
            if (back > position) {
                return 0;
            }
            if (position - back >= part.start) {
                return raw + (row - back) / 32 * BF16 + row16((row - back) % 32);
            }
            return kept + (span * LAGS + part.start - (position - back) - 1) * 64;
        };
        for (uint32_t i = 0; i < PARTS; ++i) {
            volatile tt_l1_ptr Part& part = parts[i];
            const uint32_t n = part.count;
            if (n == 0) {
                continue;
            }
            const uint32_t begin = part.position * 32 + part.to;
            if (begin == part.start) {
                span = i;
                // A lane that resumes keeps the inputs of the snapshot as its own.
                for (uint32_t lag = 1; part.resume >= 0 && lag < TAPS && lag <= part.start; ++lag) {
                    const uint32_t from = kept + (i * LAGS + lag - 1) * 64, row = lane_row(part.lane, part.start - lag);
                    for (uint32_t side = 0; side < 2; ++side) {
                        noc_async_write(from + side * 32, state_at(row, side), 32);
                    }
                }
            }
            for (uint32_t lag = 0; lag < TAPS; ++lag) {
                for (uint32_t j = 0; j < n;) {
                    const uint32_t row = part.tile * 32 + part.from + j, position = begin + j;
                    const uint32_t target = to + (row / 32 * TAPS + lag) * BF16 + row16(row % 32);
                    if (position - part.start < lag) {
                        // The input is in the state, or before the sequence.
                        const uint32_t from = find(part, row, position, lag);
                        for (uint32_t side = 0; side < 2; ++side) {
                            if (from == 0) {
                                fill32(target + side * FACE16, 0);
                            } else {
                                copy32(from + side * 32, target + side * FACE16);
                            }
                        }
                        ++j;
                        continue;
                    }
                    // The NoC copies rows that lie together in a face. A RISC-V takes ten times as long.
                    const uint32_t from = row - lag, here = 16 - row % 16, there = 16 - from % 16;
                    uint32_t run = here < there ? here : there;
                    run = run < n - j ? run : n - j;
                    const uint32_t source = raw + from / 32 * BF16 + row16(from % 32);
                    for (uint32_t side = 0; side < 2; ++side) {
                        noc_async_read(get_noc_addr(source + side * FACE16), target + side * FACE16, run * 32);
                    }
                    j += run;
                }
            }
            for (uint32_t j = n > KEPT ? n - KEPT : 0; j < n; ++j) {
                const uint32_t position = begin + j, row = part.tile * 32 + part.from + j;
                if (position + KEPT >= part.end) {
                    const uint32_t from = raw + row / 32 * BF16 + row16(row % 32);
                    for (uint32_t side = 0; side < 2; ++side) {
                        noc_async_write(from + side * FACE16, state_at(lane_row(part.lane, position), side), 32);
                    }
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_X, T * TAPS);

        if (CHANGE) {
            cb_reserve_back(CB_CHANGE, T * TAPS);
            const uint32_t change = get_write_ptr(CB_CHANGE);
            for (uint32_t i = 0; i < PARTS; ++i) {
                volatile tt_l1_ptr Part& part = parts[i];
                for (uint32_t j = 0; j < part.count; ++j) {
                    const uint32_t tile = part.tile, row = part.from + j;
                    for (uint32_t lag = 0; lag < TAPS; ++lag) {
                        const uint32_t column = c / HEAD * TAPS + lag;
                        const uint32_t one = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
                            raw_change + tile * BF16 + row16(row) + (column >> 4) * FACE16)[column & 15];
                        const uint32_t target = change + (tile * TAPS + lag) * BF16 + row16(row);
                        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(target) = one;  // the first column
                    }
                }
            }
            cb_push_back(CB_CHANGE, T * TAPS);
        }

        // Snapshots of the inputs before `save_at`, which the state or this pass holds.
        for (uint32_t i = 0; i < PARTS; ++i) {
            volatile tt_l1_ptr Part& part = parts[i];
            if (part.count == 0 || part.save < 0) {
                continue;
            }
            const uint32_t begin = part.position * 32 + part.to;
            for (uint32_t lag = 1; lag < TAPS; ++lag) {
                const uint32_t position = part.save_at - lag;
                uint32_t from, half;
                if (position >= part.start) {
                    const uint32_t row = part.tile * 32 + part.from + position - begin;
                    from = raw + row / 32 * BF16 + row16(row % 32);
                    half = FACE16;
                } else {
                    from = saved + (i * LAGS + lag - 1) * 64;
                    half = 32;
                }
                for (uint32_t side = 0; side < 2; ++side) {
                    noc_async_write(from + side * half, state_at(snapshot_row(part.save, position), side), 32);
                }
            }
        }
        noc_async_write_barrier();
    }
}
