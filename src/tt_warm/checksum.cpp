// Adds up the 32-bit words of this core's share of some address ranges that all DRAM banks have. Every word counts as
// often as its place says, so words that trade places change the sum.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t chunk = get_compile_time_arg_val(1);
    constexpr uint32_t ranges = get_compile_time_arg_val(2);
    const uint32_t out = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t share = get_arg_val<uint32_t>(2);
    const uint32_t shares = get_arg_val<uint32_t>(3);

    // Two chunks: one is added up while the next one arrives.
    const uint32_t buffer = get_write_ptr(cb);
    uint32_t sum = 0, slot = 0, waiting = 0, place = 0;
    const auto add = [&sum](uint32_t at, uint32_t bytes, uint32_t place) {
        uint32_t s = 0, t = 0;  // t counts the last word once, the one before twice, and so on
        const volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
        const volatile tt_l1_ptr uint32_t* const end = p + bytes / 4;
        for (; p != end; p += 8) {  // every range is a multiple of 32 bytes
            const uint32_t a = p[0], b = p[1], c = p[2], d = p[3], e = p[4], f = p[5], g = p[6], h = p[7];
            t += (s += a);
            t += (s += b);
            t += (s += c);
            t += (s += d);
            t += (s += e);
            t += (s += f);
            t += (s += g);
            t += (s += h);
        }
        sum += (place + bytes / 4 + 1) * s - t;
    };
    for (uint32_t r = 0; r < ranges; r++) {
        const uint32_t start = get_arg_val<uint32_t>(4 + 2 * r);
        const uint32_t size = get_arg_val<uint32_t>(5 + 2 * r);
        for (uint32_t at = share * chunk; at < size; at += shares * chunk) {
            const uint32_t bytes = size - at < chunk ? size - at : chunk;
            noc_async_read_barrier();
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, start + at), buffer + slot * chunk, bytes);
            if (waiting != 0) {
                add(buffer + (slot ^ 1) * chunk, waiting, place);
            }
            waiting = bytes;
            place = (start + at) / 4;
            slot ^= 1;
        }
    }
    noc_async_read_barrier();
    if (waiting != 0) {
        add(buffer + (slot ^ 1) * chunk, waiting, place);
    }
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out) = sum;
}
