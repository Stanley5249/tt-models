// QSA sparse prefill attention, loader: the reduce scalers, each unit's query tiles, the key and value tiles of the
// planner's chunks straight from the paged caches, and the unit's output.
//
// q [1, HEADS, T, 256] and the output [1, 1, T, HEADS * 256] are bf16 tiles; the caches [blocks, 1, 64, 256] hold
// key tile t of the sequence (positions 32 t ..) in block table[t / 2], tile row t % 2.
// compile-time args: [SK, PAGE, QT, TABLE_BYTES, V_PAGE] + accessors (q, k, v, table, out)
// runtime args: [q, k, v, table, out, first unit, unit step, units]
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "qsa_attend.hpp"

using namespace qsa_attend;

constexpr uint32_t SK = get_compile_time_arg_val(0);
constexpr uint32_t PAGE = get_compile_time_arg_val(1);  // a K tile
constexpr uint32_t QT = get_compile_time_arg_val(2);  // tile rows of the pass
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(3);
constexpr uint32_t V_PAGE = get_compile_time_arg_val(4);  // a V tile
constexpr auto q_args = TensorAccessorArgs<5>();
constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr uint32_t ONE2 = 0x3F803F80u;  // two bf16 1.0

void kernel_main() {
    const auto q = TensorAccessor(q_args, get_arg_val<uint32_t>(0), BF16_TILE);
    const auto k = TensorAccessor(k_args, get_arg_val<uint32_t>(1), PAGE);
    const auto v = TensorAccessor(v_args, get_arg_val<uint32_t>(2), V_PAGE);
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(3), TABLE_BYTES);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(4), BF16_TILE);
    const uint32_t unit0 = get_arg_val<uint32_t>(5);
    const uint32_t step = get_arg_val<uint32_t>(6);
    const uint32_t units = get_arg_val<uint32_t>(7);

    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        CB_IDENTITY,
        ckernel::PoolType::MAX,
        ckernel::ReduceDim::REDUCE_ROW,
        dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>();
    generate_bcast_col_scalar(CircularBuffer(CB_COL_IDENTITY), ONE2);
    if (units == 0) {
        return;
    }

    const uint32_t blocks_addr = get_write_ptr(CB_LOAD);
    noc_async_read(table.get_noc_addr(0), blocks_addr, TABLE_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* blocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(blocks_addr);

    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t tr = unit0 + u * step;
        cb_reserve_back(CB_Q, ROW_TILES);
        const uint32_t qbuf = get_write_ptr(CB_Q);
        for (uint32_t h = 0; h < HEADS; ++h) {
            for (uint32_t d = 0; d < DT; ++d) {
                noc_async_read(q.get_noc_addr((h * QT + tr) * DT + d), qbuf + (h * DT + d) * BF16_TILE, BF16_TILE);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, ROW_TILES);

        cb_wait_front(CB_IDS, 1);
        const uint32_t chunks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_IDS))[0];
        cb_pop_front(CB_IDS, 1);
        for (uint32_t c = 0; c < chunks; ++c) {
            cb_wait_front(CB_IDS, 1);
            volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_IDS));
            cb_reserve_back(CB_K, SK * DT);
            cb_reserve_back(CB_V, SK * DT);
            const uint32_t kbuf = get_write_ptr(CB_K), vbuf = get_write_ptr(CB_V);
            for (uint32_t j = 0; j < SK; ++j) {
                const uint32_t t = ids[j];
                const uint32_t src = blocks[t / BLOCK_TILES] * (BLOCK_TILES * DT) + (t % BLOCK_TILES) * DT;
                for (uint32_t d = 0; d < DT; ++d) {
                    noc_async_read(k.get_noc_addr(src + d), kbuf + (d * SK + j) * PAGE, PAGE);  // transposed
                    noc_async_read(v.get_noc_addr(src + d), vbuf + (j * DT + d) * V_PAGE, V_PAGE);
                }
            }
            noc_async_read_barrier();
            cb_pop_front(CB_IDS, 1);
            cb_push_back(CB_K, SK * DT);
            cb_push_back(CB_V, SK * DT);
        }

        cb_wait_front(CB_OUT, ROW_TILES);
        const uint32_t obuf = get_read_ptr(CB_OUT);
        for (uint32_t i = 0; i < ROW_TILES; ++i) {
            noc_async_write(obuf + i * BF16_TILE, out.get_noc_addr(tr * ROW_TILES + i), BF16_TILE);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, ROW_TILES);
    }
}
