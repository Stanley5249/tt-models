// Row shift: rows src0 .. src0 + count of each batch of src [B, RS, W] into rows dst0 .. dst0 + count of dst [B, RD, W],
// zeros in dst's other rows; both row-major in DRAM, a page per row. The offsets are runtime args, so one program
// serves every offset, which ttnn's slice, pad and concat take as attributes.
//
// Each core writes the dst rows from .. to - 1 (in batch-major order), STAGE rows at a time.
// compile-time args: [ROW_BYTES, RS, RD, STAGE] + accessors (src, dst)
// runtime args: [src, dst, src0, dst0, count, from, to]
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ROW_BYTES = get_compile_time_arg_val(0);
constexpr uint32_t RS = get_compile_time_arg_val(1);
constexpr uint32_t RD = get_compile_time_arg_val(2);
constexpr uint32_t STAGE = get_compile_time_arg_val(3);
constexpr auto src_args = TensorAccessorArgs<4>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
constexpr uint32_t CB = 0;
constexpr uint32_t ALIGNED = (ROW_BYTES + 31) & ~31u;

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t src0 = get_arg_val<uint32_t>(2);
    const uint32_t dst0 = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const uint32_t from = get_arg_val<uint32_t>(5);
    const uint32_t to = get_arg_val<uint32_t>(6);
    const auto src = TensorAccessor(src_args, src_addr, ROW_BYTES);
    const auto dst = TensorAccessor(dst_args, dst_addr, ROW_BYTES);

    // L1: a row of zeros, then STAGE rows
    const uint32_t zeros = get_write_ptr(CB);
    const uint32_t stage = zeros + ALIGNED;
    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zeros);
    for (uint32_t i = 0; i < ALIGNED / 4; ++i) {
        z[i] = 0;
    }
    for (uint32_t p0 = from; p0 < to; p0 += STAGE) {
        const uint32_t p1 = p0 + STAGE < to ? p0 + STAGE : to;
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t r = p % RD;
            if (r >= dst0 && r < dst0 + count) {
                noc_async_read(src.get_noc_addr(p / RD * RS + r - dst0 + src0), stage + (p - p0) * ALIGNED, ROW_BYTES);
            }
        }
        noc_async_read_barrier();
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t r = p % RD;
            const bool copy = r >= dst0 && r < dst0 + count;
            noc_async_write(copy ? stage + (p - p0) * ALIGNED : zeros, dst.get_noc_addr(p), ROW_BYTES);
        }
        noc_async_write_barrier();
    }
}
