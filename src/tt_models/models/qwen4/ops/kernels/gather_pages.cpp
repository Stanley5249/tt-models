// Page gather: page dst[i] of the output is page src[i] of the source, for i in [first, first + count).
// The reader (READER defined) reads the source pages into CB_DATA in batches; the writer writes them.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t PAGE = get_compile_time_arg_val(0);  // bytes
constexpr uint32_t BATCH = get_compile_time_arg_val(1);
constexpr uint32_t CB_DATA = 0;
constexpr uint32_t CB_SRC_IDS = 1;
constexpr uint32_t CB_DST_IDS = 2;

// The index tensor is one page: the source page of every i, then (from DST_OFFSET) its destination.
// Each kernel reads its part of it into a buffer of its own.
FORCE_INLINE volatile tt_l1_ptr uint32_t* read_ids(uint32_t buffer, uint64_t index, uint32_t first, uint32_t count) {
    // DRAM reads start on 32-byte boundaries
    const uint32_t start = (first * 4) & ~31u;
    const uint32_t skip = first * 4 - start;
    const uint32_t l1 = get_write_ptr(buffer);
    noc_async_read(index + start, l1, (skip + count * 4 + 31) & ~31u);
    noc_async_read_barrier();
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + skip);
}

#ifdef READER
constexpr auto src_args = TensorAccessorArgs<2>();
constexpr auto index_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t index_addr = get_arg_val<uint32_t>(1);
    const uint32_t index_bytes = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const auto src = TensorAccessor(src_args, src_addr, PAGE);
    const auto index = TensorAccessor(index_args, index_addr, index_bytes);
    volatile tt_l1_ptr uint32_t* ids = read_ids(CB_SRC_IDS, index.get_noc_addr(0), first, count);
    for (uint32_t i = 0; i < count; i += BATCH) {
        const uint32_t n = count - i < BATCH ? count - i : BATCH;
        cb_reserve_back(CB_DATA, BATCH);
        uint32_t dst = get_write_ptr(CB_DATA);
        for (uint32_t j = 0; j < n; ++j, dst += PAGE) {
            noc_async_read(src.get_noc_addr(ids[i + j]), dst, PAGE);
        }
        noc_async_read_barrier();
        cb_push_back(CB_DATA, BATCH);
    }
}
#else
constexpr auto dst_args = TensorAccessorArgs<2>();
constexpr auto index_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t index_addr = get_arg_val<uint32_t>(1);
    const uint32_t index_bytes = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const auto dst = TensorAccessor(dst_args, dst_addr, PAGE);
    const auto index = TensorAccessor(index_args, index_addr, index_bytes);
    volatile tt_l1_ptr uint32_t* ids = read_ids(CB_DST_IDS, index.get_noc_addr(0), DST_OFFSET + first, count);
    for (uint32_t i = 0; i < count; i += BATCH) {
        const uint32_t n = count - i < BATCH ? count - i : BATCH;
        cb_wait_front(CB_DATA, BATCH);
        uint32_t src = get_read_ptr(CB_DATA);
        for (uint32_t j = 0; j < n; ++j, src += PAGE) {
            noc_async_write(src, dst.get_noc_addr(ids[i + j]), PAGE);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_DATA, BATCH);
    }
    noc_async_write_barrier();
}
#endif
