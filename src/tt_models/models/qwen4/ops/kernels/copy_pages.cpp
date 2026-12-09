// Copy: the `pages` pages of `page_bytes` of src to dst, through a stage of STAGE_PAGES pages. Any layouts the
// accessors handle, so a step's final mix in L1 goes to DRAM on one core of the split grid.
// compile-time args: accessors (src, dst)
// runtime args: [src, dst, pages, page_bytes]
#include "api/dataflow/dataflow_api.h"

constexpr auto src_args = TensorAccessorArgs<0>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
constexpr uint32_t CB = 0;
constexpr uint32_t STAGE_PAGES = 8;

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t pages = get_arg_val<uint32_t>(2);
    const uint32_t page_bytes = get_arg_val<uint32_t>(3);
    const auto src = TensorAccessor(src_args, src_addr, page_bytes);
    const auto dst = TensorAccessor(dst_args, dst_addr, page_bytes);
    const uint32_t stage = get_write_ptr(CB);
    for (uint32_t p0 = 0; p0 < pages; p0 += STAGE_PAGES) {
        const uint32_t p1 = p0 + STAGE_PAGES < pages ? p0 + STAGE_PAGES : pages;
        noc_async_write_barrier();  // the stage is free again
        for (uint32_t p = p0; p < p1; ++p) {
            noc_async_read(src.get_noc_addr(p), stage + (p - p0) * page_bytes, page_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t p = p0; p < p1; ++p) {
            noc_async_write(stage + (p - p0) * page_bytes, dst.get_noc_addr(p), page_bytes);
        }
    }
    noc_async_write_barrier();
}
