// QSA decode scores, reader: the queries and head sums once, then per lane the indexer keys of the cache blocks with
// visible groups that this core scores (blocks j, j + NCORES, ...). Before a lane's blocks it sends their count.
// A lane's blocks are those up to the group of its rows' largest position, so the work follows the context, not the
// longest sequence the step's buffers allow.
// compile-time args: [QT, LANES, PER_LANE, TABLE_BYTES, POS_BYTES, NCORES, K_PAGE] + accessors (q, cache, table, pos,
// hsum); K_PAGE: the bytes of a cache tile, 2048 (BF16) or 1088 (BFP8)
// runtime args: [q, cache, table, pos, hsum, j]
#include "api/dataflow/dataflow_api.h"
#include "qsa_score.hpp"

constexpr uint32_t QT = get_compile_time_arg_val(0);  // tile rows of the queries
constexpr uint32_t LANES = get_compile_time_arg_val(1);
constexpr uint32_t PER_LANE = get_compile_time_arg_val(2);
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(3);
constexpr uint32_t POS_BYTES = get_compile_time_arg_val(4);
constexpr uint32_t NCORES = get_compile_time_arg_val(5);
constexpr uint32_t K_PAGE = get_compile_time_arg_val(6);
constexpr auto q_args = TensorAccessorArgs<7>();
constexpr auto cache_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
constexpr auto pos_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr auto hsum_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t table_addr = get_arg_val<uint32_t>(2);
    const uint32_t pos_addr = get_arg_val<uint32_t>(3);
    const uint32_t hsum_addr = get_arg_val<uint32_t>(4);
    const uint32_t j = get_arg_val<uint32_t>(5);
    const auto q = TensorAccessor(q_args, q_addr, qsa_score::BF16_TILE);
    const auto cache = TensorAccessor(cache_args, cache_addr, K_PAGE);
    const auto table = TensorAccessor(table_args, table_addr, TABLE_BYTES);
    const auto pos = TensorAccessor(pos_args, pos_addr, POS_BYTES);
    const auto hsum = TensorAccessor(hsum_args, hsum_addr, qsa_score::BF16_TILE);

    const uint32_t scratch = get_write_ptr(qsa_score::CB_SCRATCH);
    const uint32_t table_l1 = scratch + qsa_score::up32(POS_BYTES);
    noc_async_read(pos.get_noc_addr(0), scratch, POS_BYTES);
    cb_reserve_back(qsa_score::CB_Q, QT * qsa_score::KT);
    const uint32_t q_l1 = get_write_ptr(qsa_score::CB_Q);
    for (uint32_t t = 0; t < QT * qsa_score::KT; ++t) {
        noc_async_read(q.get_noc_addr(t), q_l1 + t * qsa_score::BF16_TILE, qsa_score::BF16_TILE);
    }
    cb_reserve_back(qsa_score::CB_H, QT);
    const uint32_t h_l1 = get_write_ptr(qsa_score::CB_H);
    for (uint32_t t = 0; t < QT; ++t) {
        noc_async_read(hsum.get_noc_addr(t), h_l1 + t * qsa_score::BF16_TILE, qsa_score::BF16_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(qsa_score::CB_Q, QT * qsa_score::KT);
    cb_push_back(qsa_score::CB_H, QT);
    volatile tt_l1_ptr int32_t* p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scratch);
    volatile tt_l1_ptr uint32_t* blocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_l1);

    for (uint32_t b = 0; b < LANES; ++b) {
        const uint32_t nb = qsa_score::lane_blocks<PER_LANE>(p, b);
        const uint32_t count = nb > j ? (nb - j + NCORES - 1) / NCORES : 0;
        cb_reserve_back(qsa_score::CB_CTL, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(qsa_score::CB_CTL)) = count;
        cb_push_back(qsa_score::CB_CTL, 1);
        if (count == 0) {
            continue;
        }
        noc_async_read(table.get_noc_addr(b * PER_LANE), table_l1, TABLE_BYTES);
        noc_async_read_barrier();
        for (uint32_t i = j; i < nb; i += NCORES) {
            // the block's 16 keys are one half (two faces) of each tile of its tile row; the other half of the
            // CB tiles keeps whatever it holds, whose scores the select ignores
            // (in BFP8, the exponents of those two faces, then their values)
            const uint32_t first = (blocks[i] >> 1) * qsa_score::KT;
            const uint32_t odd = blocks[i] & 1;
            cb_reserve_back(qsa_score::CB_K, qsa_score::KT);
            const uint32_t k_l1 = get_write_ptr(qsa_score::CB_K);
            for (uint32_t c = 0; c < qsa_score::KT; ++c) {
                const uint64_t tile = cache.get_noc_addr(first + c);
                if constexpr (K_PAGE == qsa_score::BF16_TILE) {
                    noc_async_read(tile + odd * (K_PAGE / 2), k_l1 + c * K_PAGE, K_PAGE / 2);
                } else {
                    noc_async_read(tile + odd * 32, k_l1 + c * K_PAGE, 32);
                    noc_async_read(tile + 64 + odd * 512, k_l1 + c * K_PAGE + 64, 512);
                }
            }
            noc_async_read_barrier();
            cb_push_back(qsa_score::CB_K, qsa_score::KT);
        }
    }
}
