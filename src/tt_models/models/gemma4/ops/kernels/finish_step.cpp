// Picks every user's token from the chips' (value bits, token id) pairs, and advances the positions.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CHIPS = get_compile_time_arg_val(0);
constexpr uint32_t BATCH = get_compile_time_arg_val(1);
constexpr uint32_t PAGE = get_compile_time_arg_val(2);
constexpr auto g_args = TensorAccessorArgs<3>();
constexpr auto t_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
constexpr auto p_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto r_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

FORCE_INLINE int32_t fkey(uint32_t bits) { return (bits & 0x80000000u) ? int32_t(0x80000000u - bits) : int32_t(bits); }

void kernel_main() {
    constexpr uint32_t bytes = 4 * BATCH;
    const auto s_g = TensorAccessor(g_args, get_arg_val<uint32_t>(0), PAGE);
    const auto s_t = TensorAccessor(t_args, get_arg_val<uint32_t>(1), bytes);
    const auto s_p = TensorAccessor(p_args, get_arg_val<uint32_t>(2), bytes);
    const auto s_r = TensorAccessor(r_args, get_arg_val<uint32_t>(3), bytes);
    const uint32_t base = get_write_ptr(0);
    const uint32_t a_tok = base + CHIPS * PAGE, a_pos = a_tok + PAGE, a_rope = a_pos + PAGE;
    for (uint32_t c = 0; c < CHIPS; ++c) {
        noc_async_read(s_g.get_noc_addr(c), base + c * PAGE, PAGE);
    }
    noc_async_read(s_p.get_noc_addr(0), a_pos, bytes);
    noc_async_read(s_r.get_noc_addr(0), a_rope, bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_tok);
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a_pos);
    volatile tt_l1_ptr uint32_t* rope = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_rope);
    for (uint32_t b = 0; b < BATCH; ++b) {
        int32_t m = int32_t(0x80000000u);
        for (uint32_t c = 0; c < CHIPS; ++c) {
            volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + c * PAGE);
            const int32_t k = fkey(row[2 * b]);
            if (c == 0 || k > m) {
                m = k;
                tok[b] = row[2 * b + 1];
            }
        }
        if (pos[b] >= 0) {  // inactive rows keep position -1 and rope row 0
            pos[b] = pos[b] + 1;
            rope[b] = rope[b] + 1;
        }
    }
    noc_async_write(a_tok, s_t.get_noc_addr(0), bytes);
    noc_async_write(a_pos, s_p.get_noc_addr(0), bytes);
    noc_async_write(a_rope, s_r.get_noc_addr(0), bytes);
    noc_async_write_barrier();
}
