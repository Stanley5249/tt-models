// The inputs of a convolution in a decode step, for tiles of the ROWS live rows (convolve.hpp explains the state).
//
// The rows of a face lie one after another, so the input of every row `lag` tokens earlier is the same memory moved
// down by `lag` rows. The NoC moves whole runs of rows. Only the first rows of a lane need inputs of earlier steps.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "convolve.hpp"
#include "rows.hpp"

constexpr uint32_t ROW = 32;  // bytes of half a row

template <uint32_t ROWS, uint32_t PARTS, uint32_t LANES, uint32_t WIDTH, typename State>
class Window {
    static constexpr uint32_t HALF = ROWS * ROW;
    using Words = volatile tt_l1_ptr uint32_t*;

    const State& state;
    volatile tt_l1_ptr Part* parts;

    static uint32_t lane_row(uint32_t lane, uint32_t position) { return lane * 32 + position % 32; }
    static uint32_t snapshot_row(uint32_t snapshot, uint32_t position) {
        return (LANES * 8 + snapshot) * 4 + position % 4;
    }
    uint64_t at(uint32_t column, uint32_t row, uint32_t side) const {
        return state.get_noc_addr(row / 32 * WIDTH + column, row16(row % 32) + side * FACE16);
    }
    // Row `row` of the half `side` in tile `lag` of a window.
    static uint32_t place(uint32_t to, uint32_t lag, uint32_t row, uint32_t side) {
        return to + (lag * 2 + side) * HALF + row * ROW;
    }
    static void copy(uint32_t from, uint32_t to) {
        for (uint32_t w = 0; w < ROW / 4; ++w) {
            reinterpret_cast<Words>(to)[w] = from == 0 ? 0 : reinterpret_cast<Words>(from)[w];
        }
    }

public:
    static constexpr uint32_t TILE = 2 * HALF;                  // bytes of a tile
    static constexpr uint32_t SCRATCH = 2 * PARTS * LAGS * 64;  // per width tile: earlier inputs

    Window(const State& s, uint32_t records) : state(s), parts(reinterpret_cast<volatile tt_l1_ptr Part*>(records)) {}

    // Starts to read the tiles of every lag to `to`, and the earlier inputs to `kept`.
    template <typename Input>
    void request(const Input& x, uint32_t page, uint32_t column, uint32_t to, uint32_t kept) const {
        for (uint32_t i = 0; i < PARTS; ++i, kept += 2 * LAGS * 64) {
            volatile tt_l1_ptr Part& part = parts[i];
            const uint32_t n = part.count, from = part.from, start = part.start;
            for (uint32_t side = 0; side < 2; ++side) {
                for (uint32_t lag = 0; lag < TAPS && lag < n; ++lag) {
                    noc_async_read(
                        x.get_noc_addr(page, side * HALF + from * ROW), place(to, lag, from + lag, side), (n - lag) * ROW);
                }
                for (uint32_t lag = 1; n != 0 && lag < TAPS && lag <= start; ++lag) {
                    const uint32_t p = start - lag;
                    const uint32_t row = part.resume >= 0 ? snapshot_row(part.resume, p) : lane_row(part.lane, p);
                    noc_async_read(at(column, row, side), kept + ((lag - 1) * 2 + side) * ROW, ROW);
                }
                for (uint32_t lag = 1; n != 0 && part.save >= 0 && lag < TAPS; ++lag) {
                    const uint32_t p = part.save_at - lag;
                    if (p < start) {
                        const uint32_t l1 = kept + ((LAGS + lag - 1) * 2 + side) * ROW;
                        noc_async_read(at(column, lane_row(part.lane, p), side), l1, ROW);
                    }
                }
            }
        }
    }

    // After the reads: completes the tiles, and starts to write what later steps need.
    void finish(uint32_t column, uint32_t to, uint32_t kept) const {
        for (uint32_t i = 0; i < PARTS; ++i, kept += 2 * LAGS * 64) {
            volatile tt_l1_ptr Part& part = parts[i];
            const uint32_t n = part.count, from = part.from, start = part.start;
            if (n == 0) {
                continue;
            }
            for (uint32_t side = 0; side < 2; ++side) {
                for (uint32_t lag = 1; lag < TAPS; ++lag) {
                    for (uint32_t j = 0; j < lag && j < n; ++j) {
                        const uint32_t back = lag - j;
                        copy(back <= start ? kept + ((back - 1) * 2 + side) * ROW : 0, place(to, lag, from + j, side));
                    }
                }
                // A lane that resumes keeps the inputs of the snapshot as its own.
                for (uint32_t lag = 1; part.resume >= 0 && lag < TAPS && lag <= start; ++lag) {
                    const uint32_t l1 = kept + ((lag - 1) * 2 + side) * ROW;
                    noc_async_write(l1, at(column, lane_row(part.lane, start - lag), side), ROW);
                }
                for (uint32_t j = 0; j < n;) {
                    const uint32_t row = lane_row(part.lane, start + j), face = 16 - row % 16;
                    const uint32_t run = n - j < face ? n - j : face;
                    noc_async_write(place(to, 0, from + j, side), at(column, row, side), run * ROW);
                    j += run;
                }
                for (uint32_t lag = 1; part.save >= 0 && lag < TAPS; ++lag) {
                    const uint32_t p = part.save_at - lag;
                    const uint32_t l1 = p >= start ? place(to, 0, from + p - start, side)
                                                   : kept + ((LAGS + lag - 1) * 2 + side) * ROW;
                    noc_async_write(l1, at(column, snapshot_row(part.save, p), side), ROW);
                }
            }
        }
    }
};

// Starts to read the factors of a width tile, which are the first row of a stored tile per lag.
template <uint32_t ROWS, uint32_t WIDTH, typename Taps>
void request_taps(const Taps& taps, uint32_t column, uint32_t to) {
    for (uint32_t lag = 0; lag < TAPS; ++lag) {
        for (uint32_t side = 0; side < 2; ++side) {
            noc_async_read(
                taps.get_noc_addr(lag * WIDTH + column, side * FACE16), to + (lag * 2 + side) * ROWS * ROW, ROW);
        }
    }
}
