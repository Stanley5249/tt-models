// Pick rows: row b of dst, a `row_tiles` tensor of LANES rows, takes row idx[b] of src, a `row_tiles`
// tensor of R rows, in every page. A page holds a [rows, 32] tile as 2 faces of rows x 16 bf16.
// compile-time args: R, LANES, accessors (src, dst, idx)
// runtime args: [src, dst, idx, pages]
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t R = get_compile_time_arg_val(0);
constexpr uint32_t LANES = get_compile_time_arg_val(1);
constexpr auto src_args = TensorAccessorArgs<2>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
constexpr auto idx_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
constexpr uint32_t CB = 0;
constexpr uint32_t ROW = 32;  // bytes of a face row
constexpr uint32_t IDX_PAGE = 128;  // uint32 [32]
constexpr uint32_t OUT_PAGE = 2 * LANES * ROW;
constexpr uint32_t BATCH = 16;  // pages per read barrier

void kernel_main() {
    const uint32_t pages = get_arg_val<uint32_t>(3);
    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0), 2 * R * ROW);
    const auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(1), OUT_PAGE);
    const auto idx = TensorAccessor(idx_args, get_arg_val<uint32_t>(2), IDX_PAGE);
    const uint32_t stage = get_write_ptr(CB);
    noc_async_read(idx.get_noc_addr(0), stage, IDX_PAGE);
    noc_async_read_barrier();
    uint32_t from[LANES];
    volatile tt_l1_ptr uint32_t* rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
    for (uint32_t b = 0; b < LANES; ++b) {
        from[b] = rows[b] * ROW;
    }
    const uint32_t out = stage + IDX_PAGE;
    for (uint32_t p0 = 0; p0 < pages; p0 += BATCH) {
        const uint32_t p1 = p0 + BATCH < pages ? p0 + BATCH : pages;
        noc_async_write_barrier();  // the stage is free again
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t at = out + (p - p0) * OUT_PAGE;
            for (uint32_t f = 0; f < 2; ++f) {
                for (uint32_t b = 0; b < LANES; ++b) {
                    noc_async_read(src.get_noc_addr(p, f * R * ROW + from[b]), at + (f * LANES + b) * ROW, ROW);
                }
            }
        }
        noc_async_read_barrier();
        for (uint32_t p = p0; p < p1; ++p) {
            noc_async_write(out + (p - p0) * OUT_PAGE, dst.get_noc_addr(p), OUT_PAGE);
        }
    }
    noc_async_write_barrier();
}
