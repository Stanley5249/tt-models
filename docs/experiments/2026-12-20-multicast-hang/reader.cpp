// Reader: keeps reads from its DRAM bank and from the L1 of other cores in flight until the worker stops it.
#include "reads.hpp"

constexpr uint32_t BYTES = 4096;

void kernel_main() {
    const uint64_t from = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(0));
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t to = get_write_ptr(2);
    volatile tt_l1_ptr uint32_t* stop = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    while (true) {
        read_rows(to);
        for (uint32_t i = 0; i < 4; ++i) {
            noc_async_read(zeros, to + i * MEM_ZEROS_SIZE, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (*stop) {
            break;
        }
        noc_async_read(from, to, BYTES);
        noc_async_read(from + BYTES, to + BYTES, BYTES);
        noc_async_read_barrier();
    }
    *stop = 0;
}
