// Gateway: gathers the workers' partials and sends them to the gateway of the other chip.
#include "api/dataflow/dataflow_api.h"
#include "exchange.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

constexpr uint32_t WORKERS = get_compile_time_arg_val(0);
constexpr uint32_t BYTES = get_compile_time_arg_val(1);   // of all workers
constexpr uint32_t PACKET = get_compile_time_arg_val(2);  // payload bytes per packet

void kernel_main() {
    const uint32_t ready_addr = get_arg_val<uint32_t>(0);
    const uint32_t count_addr = get_arg_val<uint32_t>(1);
    const uint32_t peer_x = get_arg_val<uint32_t>(2);
    const uint32_t peer_y = get_arg_val<uint32_t>(3);
    size_t arg = 4;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    link.open_start();
    PacketHeaderPool::reset();
    auto* header = PacketHeaderPool::allocate_header();
    fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)header, 1);
    link.open_finish();

    // tell the other gateway that the buffers here belong to this program now
    header->to_noc_unicast_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(peer_x, peer_y, ready_addr, 0), 1});
    link.wait_for_empty_write_slot();
    link.send_payload_flush_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));

    volatile tt_l1_ptr uint32_t* gathered =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GATHER));
    noc_semaphore_wait(gathered, WORKERS);
    noc_semaphore_set(gathered, 0);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    noc_semaphore_wait(ready, 1);
    noc_semaphore_set(ready, 0);

    const uint32_t tx = get_write_ptr(CB_TX), rx = get_write_ptr(CB_RX);
    for (uint32_t at = 0; at < BYTES; at += PACKET) {
        const uint32_t size = BYTES - at < PACKET ? BYTES - at : PACKET;
        header->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(peer_x, peer_y, rx + at, 0),
                safe_get_noc_addr(peer_x, peer_y, count_addr, 0),
                1,
                true},
            size);
        link.wait_for_empty_write_slot();
        link.send_payload_without_header_non_blocking_from_address(tx + at, size);
        link.send_payload_flush_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));
    }
    link.close();
    noc_async_full_barrier();
}
