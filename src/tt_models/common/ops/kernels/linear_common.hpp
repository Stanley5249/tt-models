// Compile-time arguments shared by the DRAM linear kernels.
#pragma once
#include <cstdint>
#include "rows.hpp"

#ifndef INPUTS
#define INPUTS 1
#endif

constexpr uint32_t CB_X = 0;  // [INPUTS][K_T] inputs, multicast by the hub. Every block multiplies one of them.
constexpr uint32_t CB_W = 1;  // weight blocks [K_T, COLS]
constexpr uint32_t CB_OUT = 16;
constexpr uint32_t SEM_X = 0;

constexpr uint32_t K_T = get_compile_time_arg_val(0);
constexpr uint32_t N_T = get_compile_time_arg_val(1);
constexpr uint32_t COLS = get_compile_time_arg_val(2);
constexpr uint32_t CHUNK = get_compile_time_arg_val(3);  // K rows per weight read
constexpr uint32_t BANKS = get_compile_time_arg_val(4);
constexpr uint32_t STRIDE = get_compile_time_arg_val(5);
constexpr uint32_t W_TILE = get_compile_time_arg_val(6);
constexpr uint32_t OUT_TILE = get_compile_time_arg_val(7);
constexpr bool EXCHANGE = get_compile_time_arg_val(8) == 1;  // add the partial output of the other chip
constexpr uint32_t GATE_X = get_compile_time_arg_val(9);
constexpr uint32_t GATE_Y = get_compile_time_arg_val(10);
constexpr uint32_t NEXT_CT = 11;
constexpr uint32_t CB_ACC = 7;  // fp32 partial output, kept for the final addition
constexpr uint32_t BLOCK_T = K_T * COLS;
constexpr uint32_t CHUNK_T = CHUNK * COLS;
