// Pair reduce sender: after both chips are ready, sends the packets into the adders' buffers on the
// other chip.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

constexpr uint32_t N = get_compile_time_arg_val(0);
constexpr uint32_t PACKET_TILES = get_compile_time_arg_val(1);
constexpr uint32_t PACKETS = get_compile_time_arg_val(2);
constexpr uint32_t ADDERS = get_compile_time_arg_val(3);
constexpr uint32_t CB_RECV = 2;
constexpr uint32_t TB = get_compile_time_arg_val(4);

void kernel_main() {
    const uint32_t ready_addr = get_arg_val<uint32_t>(0);
    const uint32_t count_addr = get_arg_val<uint32_t>(1);
    const uint32_t peer_x = get_arg_val<uint32_t>(2);
    const uint32_t peer_y = get_arg_val<uint32_t>(3);
    size_t arg = 4 + 2 * ADDERS;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    link.open_start();
    PacketHeaderPool::reset();
    auto* header = PacketHeaderPool::allocate_header();
    fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)header, 1);
    link.open_finish();

    header->to_noc_unicast_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(peer_x, peer_y, ready_addr, 0), 1});
    link.wait_for_empty_write_slot();
    link.send_payload_flush_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    noc_semaphore_wait(ready, 1);
    noc_semaphore_set(ready, 0);

    const uint32_t recv = get_write_ptr(CB_RECV);  // the same address on every core of both chips
    for (uint32_t j = 0; j < PACKETS; ++j) {
        const uint32_t tiles = N - j * PACKET_TILES < PACKET_TILES ? N - j * PACKET_TILES : PACKET_TILES;
        for (uint32_t a = 0; a < ADDERS; ++a) {
            const uint32_t x = get_arg_val<uint32_t>(4 + 2 * a), y = get_arg_val<uint32_t>(5 + 2 * a);
            cb_wait_front(0, PACKET_TILES);
            header->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    safe_get_noc_addr(x, y, recv + j * PACKET_TILES * TB, 0),
                    safe_get_noc_addr(x, y, count_addr, 0),
                    1,
                    true},
                tiles * TB);
            link.wait_for_empty_write_slot();
            link.send_payload_without_header_non_blocking_from_address(get_read_ptr(0), tiles * TB);
            // flushes, so the header and the payload slot can be reused
            link.send_payload_flush_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));
            cb_pop_front(0, PACKET_TILES);
        }
    }
    link.close();
    noc_async_full_barrier();
}
