// Compacted experts, writer: gathers the input rows of this core's jobs and scatters the output rows.
// Both tensors are row-major with one page per row. The s-th expert of token t writes row t of layer s of
// the staging tensor [TOP_K, TOKENS], so no two experts ever write the same place.
#include "api/dataflow/dataflow_api.h"
#include "routed_common.hpp"

constexpr auto x_args = TensorAccessorArgs<NEXT_CT>();
constexpr auto s_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

void kernel_main() {
    const auto s_x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), ROW);
    const auto s_s = TensorAccessor(s_args, get_arg_val<uint32_t>(1), ROW);

    // rows without a token keep old input rows; they must be finite, so start from zeros
    cb_reserve_back(CB_XRM, H_T);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t i = 0; i < H_T * TB; i += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, get_write_ptr(CB_XRM) + i, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    cb_wait_front(CB_JOBS, 1);
    const uint32_t base = get_read_ptr(CB_JOBS);
    tt_l1_ptr Job* jobs = reinterpret_cast<tt_l1_ptr Job*>(base + OFF_JOBS + 32);
    tt_l1_ptr Entry* entries = reinterpret_cast<tt_l1_ptr Entry*>(base + OFF_ENTRIES);
    while (true) {
        cb_wait_front(CB_TODO, 1);
        const uint32_t j = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_TODO));
        cb_pop_front(CB_TODO, 1);
        if (j == NO_JOB) {
            break;
        }
        const uint32_t n = jobs[j].tokens;
        tt_l1_ptr Entry* entry = entries + jobs[j].first;
        for (uint32_t r0 = 0; r0 < n; r0 += 32) {
            cb_reserve_back(CB_XRM, H_T);
            const uint32_t x = get_write_ptr(CB_XRM);
            for (uint32_t r = r0; r < n && r < r0 + 32; ++r) {
                noc_async_read(s_x.get_noc_addr(entry[r].place >> 4), x + (r - r0) * ROW, ROW);
            }
            noc_async_read_barrier();
            cb_push_back(CB_XRM, H_T);
        }

        cb_wait_front(CB_OUT, 2 * H_T);
        const uint32_t out = get_read_ptr(CB_OUT);
        for (uint32_t r = 0; r < n; ++r) {
            noc_async_write(out + r * ROW, s_s.get_noc_addr((entry[r].place & 15) * TOKENS + (entry[r].place >> 4)), ROW);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, 2 * H_T);
    }
    noc_async_write_barrier();
}
