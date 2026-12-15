// Turns the compact routes of a decode step into a dense row of expert weights per user, zero for
// experts that the user did not select and for idle users.
// compile-time args: [USERS, E, K] + accessors (routes, parts, out)
// runtime args: [routes, parts, out]
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"

constexpr uint32_t USERS = get_compile_time_arg_val(0);
constexpr uint32_t E = get_compile_time_arg_val(1);
constexpr uint32_t K = get_compile_time_arg_val(2);
constexpr auto r_args = TensorAccessorArgs<3>();
constexpr auto p_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
constexpr auto o_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
constexpr uint32_t ROUTES = 32 * 4 * K, PARTS = USERS * sizeof(Part), ROW = 2 * E;

void kernel_main() {
    const auto s_r = TensorAccessor(r_args, get_arg_val<uint32_t>(0), ROUTES);
    const auto s_p = TensorAccessor(p_args, get_arg_val<uint32_t>(1), PARTS);
    const auto s_o = TensorAccessor(o_args, get_arg_val<uint32_t>(2), ROW);
    const uint32_t routes_at = get_write_ptr(0), parts_at = routes_at + ROUTES, out_at = parts_at + PARTS;
    noc_async_read(s_r.get_noc_addr(0), routes_at, ROUTES);
    noc_async_read(s_p.get_noc_addr(0), parts_at, PARTS);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* routes = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(routes_at);
    volatile tt_l1_ptr Part* parts = reinterpret_cast<volatile tt_l1_ptr Part*>(parts_at);
    for (uint32_t user = 0; user < USERS; ++user) {
        const uint32_t row = out_at + user * ROW;
        volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row);
        for (uint32_t e = 0; e < E; ++e) {
            out[e] = 0;
        }
        for (uint32_t s = 0; parts[user].count != 0 && s < K; ++s) {
            volatile tt_l1_ptr uint16_t* entry = routes + user * 2 * K;
            out[entry[s]] = entry[K + s];
        }
        noc_async_write(row, s_o.get_noc_addr(user), ROW);
    }
    noc_async_write_barrier();
}
