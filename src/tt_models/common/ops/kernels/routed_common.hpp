// Compile-time arguments and job list of the compacted expert program.
#pragma once
#include <cstdint>

constexpr uint32_t CB_X = 0;     // [2, H_T] gathered input rows of a job, tilized
constexpr uint32_t CB_GU = 1;    // gate/up units
constexpr uint32_t CB_RW = 2;    // [2] routing weights of a job's tokens, on every column
constexpr uint32_t CB_CTL = 3;   // (tile rows, expert) of the next job, 0 rows end
constexpr uint32_t CB_H = 4;     // [2, I_T] weighted intermediates
constexpr uint32_t CB_D = 5;     // down blocks
constexpr uint32_t CB_JOBS = 6;  // the job list, built by the reader
constexpr uint32_t CB_TODO = 8;  // reader to writer: index of the next job, or NO_JOB
constexpr uint32_t CB_XRM = 7;   // [1, H_T] 32 of these rows as gathered, row-major
constexpr uint32_t CB_OUT = 16;  // [2, H_T] output rows of a job, row-major

constexpr uint32_t H_T = get_compile_time_arg_val(0);
constexpr uint32_t I_T = get_compile_time_arg_val(1);
constexpr uint32_t E = get_compile_time_arg_val(2);
constexpr uint32_t DC = get_compile_time_arg_val(3);
constexpr uint32_t STRIDE = get_compile_time_arg_val(4);  // down block slots per expert
constexpr uint32_t BANKS = get_compile_time_arg_val(5);
constexpr uint32_t W_TILE = get_compile_time_arg_val(6);
constexpr uint32_t TOKENS = get_compile_time_arg_val(7);
constexpr uint32_t TOP_K = get_compile_time_arg_val(8);
constexpr uint32_t SHIFT = get_compile_time_arg_val(9);  // empty down blocks before the first expert
constexpr uint32_t NEXT_CT = 10;
constexpr uint32_t NO_JOB = 0xFFFFFFFF;
constexpr uint32_t GU_T = 2 * H_T;
constexpr uint32_t D_T = I_T * DC;
constexpr uint32_t BLOCKS = H_T / DC;
constexpr uint32_t TB = 2048;
constexpr uint32_t ROW = H_T * 64;  // bytes of a row-major bf16 token row
constexpr uint32_t G = TOKENS / 32;        // tile rows of the input
constexpr uint32_t JOB_TOKENS = 64;        // two tile rows
constexpr uint32_t MAX_JOBS = E + TOKENS * TOP_K / JOB_TOKENS + 1;

// Job list memory: routing pages | per-expert counts | jobs | entries (all tokens of expert 0, 1, ...)
struct Entry {
    uint16_t place;   // token * 16 + rank of the expert among the token's experts
    uint16_t weight;  // bf16
};
static_assert(TOKENS <= 4096 && TOP_K <= 16);
// The units and blocks of an expert are visited from different starting points by different jobs, so the
// cores do not all queue at the same DRAM bank.
constexpr uint32_t first_unit(uint32_t expert) { return (expert * 5) % I_T; }
constexpr uint32_t first_block(uint32_t expert) { return (expert * 7) % BLOCKS; }
struct Job {
    uint16_t expert;
    uint16_t tokens;
    uint32_t first;  // entry
};
constexpr uint32_t ROUTE_PAGE = 32 * TOP_K * 4;  // per tile row: 32 x (ids, weights)
constexpr uint32_t OFF_COUNT = G * ROUTE_PAGE;
constexpr uint32_t OFF_JOBS = OFF_COUNT + 4 * E + 32;
constexpr uint32_t OFF_ENTRIES = OFF_JOBS + 32 + MAX_JOBS * sizeof(Job);
constexpr uint32_t JOBS_BYTES = OFF_ENTRIES + TOKENS * TOP_K * sizeof(Entry);
