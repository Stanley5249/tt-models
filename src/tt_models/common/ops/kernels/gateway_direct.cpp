// Gateway with EXCHANGE_DIRECT: reads every worker's partial and writes it, packet by packet, into the
// counterpart worker on the other chip, counting the packets in that worker's SEM_REMOTE. The partial lies at
// the start of circular buffer SRC_CB and goes to the start of DST_CB. Worker q adds 1 << q to SEM_GATHER when its
// partial is ready.
#include "api/dataflow/dataflow_api.h"
#include "exchange.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

constexpr uint32_t WORKERS = get_compile_time_arg_val(0);
constexpr uint32_t BYTES = get_compile_time_arg_val(1);   // of all workers
constexpr uint32_t PACKET = get_compile_time_arg_val(2);  // payload bytes per packet
constexpr uint32_t SRC_CB = get_compile_time_arg_val(3);
constexpr uint32_t DST_CB = get_compile_time_arg_val(4);
constexpr uint32_t CHUNK = BYTES / WORKERS;

void kernel_main() {
    const uint32_t ready_addr = get_arg_val<uint32_t>(0);
    size_t arg = 2 + 2 * WORKERS;  // after this chip's worker coordinates and those of the other chip
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    link.open_start();
    PacketHeaderPool::reset();
    auto* header = PacketHeaderPool::allocate_header();
    fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)header, 1);
    link.open_finish();
    const uint32_t peer_x = get_arg_val<uint32_t>(1) >> 16, peer_y = get_arg_val<uint32_t>(1) & 0xFFFF;

    // tell the other gateway that the workers here run this program
    header->to_noc_unicast_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(peer_x, peer_y, ready_addr, 0), 1});
    link.wait_for_empty_write_slot();
    link.send_payload_flush_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));

    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    noc_semaphore_wait(ready, 1);
    noc_semaphore_set(ready, 0);
    volatile tt_l1_ptr uint32_t* gathered =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GATHER));
    // every buffer is at the same address on every core of both chips
    const uint32_t part = get_write_ptr(SRC_CB), remote = get_write_ptr(DST_CB);
    const uint32_t stage = get_write_ptr(CB_TX), sem = get_semaphore(SEM_REMOTE);

    // The packets of a worker go out once its partial is ready, whatever the others do. While a packet leaves, the next
    // one is read.
    struct Packet {
        uint32_t q, at, size, buffer;
    };
    constexpr uint32_t ALL = (1u << WORKERS) - 1, PACKETS = (CHUNK + PACKET - 1) / PACKET;
    uint32_t left = ALL, slot = 0, worker = 0, at = CHUNK;
    const auto fetch = [&](Packet& packet) {
        if (at >= CHUNK) {
            invalidate_l1_cache();
            const uint32_t waiting = *gathered & left;
            if (waiting == 0) {
                return false;
            }
            worker = __builtin_ctz(waiting);
            left &= ~(1u << worker);
            at = 0;
        }
        packet = {worker, at, CHUNK - at < PACKET ? CHUNK - at : PACKET, stage + slot * PACKET};
        const uint32_t here = get_arg_val<uint32_t>(2 + worker);
        noc_async_read(get_noc_addr(here >> 16, here & 0xFFFF, part + at), packet.buffer, packet.size);
        at += PACKET;
        slot ^= 1;
        return true;
    };
    Packet now, next;
    bool staged = false;
    for (uint32_t sent = 0; sent < WORKERS * PACKETS; ++sent) {
        if (!staged) {
            while (!fetch(next)) {
            }
        }
        now = next;
        noc_async_read_barrier();
        const uint32_t there = get_arg_val<uint32_t>(2 + WORKERS + now.q);
        header->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(there >> 16, there & 0xFFFF, remote + now.at, 0),
                safe_get_noc_addr(there >> 16, there & 0xFFFF, sem, 0),
                1,
                true},
            now.size);
        staged = fetch(next);  // into the other buffer, which the link has read
        link.wait_for_empty_write_slot();
        link.send_payload_without_header_non_blocking_from_address(now.buffer, now.size);
        link.send_payload_flush_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));
        noc_async_writes_flushed();
    }
    noc_semaphore_set(gathered, 0);
    link.close();
    noc_async_full_barrier();
}
