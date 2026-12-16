// Prefetcher: reads the slots of one DRAM bank, with some reads in flight. With GUESS_K it also reads the gate/up units
// of the experts that a router guessed for each layer (ops/guess.py), which go before the slots.
#include "api/dataflow/dataflow_api.h"
#include "prefetch_common.hpp"
#ifdef GUESS_K
#include "held.hpp"
#endif

constexpr uint32_t DEPTH = 2;  // few, so that a claimed bank is soon free

#ifdef GUESS_K
struct GuessedReads {
    uint32_t bank;
    uint32_t arg;  // the semaphore that counts guesses, the words of a guess, then the weights of every layer
    volatile tt_l1_ptr uint32_t* asked;
    uint32_t served = 0;

    GuessedReads(uint32_t bank, uint32_t arg) :
        bank(bank), arg(arg), asked(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(arg))) {}

    void poll() {
        invalidate_l1_cache();
        if (served < GUESS_LAYERS && *asked > served) {
            serve();
        }
    }

    // Serves the rest of the step, and leaves the semaphore at zero for the next one.
    void finish() {
        while (served < GUESS_LAYERS) {
            poll();
        }
        noc_semaphore_set(asked, 0);
        send_number(END);
    }

private:
    static constexpr uint32_t FIRST_TRID = 1 + DEPTH;

    void send_number(uint32_t number) {
        cb_reserve_back(CB_NUMBER, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_NUMBER)) = number;
        cb_push_back(CB_NUMBER, 1);
    }

    void serve() {
        const Guess guess(arg + 1);
        const uint32_t weights = get_arg_val<uint32_t>(arg + 1 + (GUESS_K + 3) / 4 + served);
        const uint32_t limit = get_local_cb_interface(CB_UNITS).fifo_limit;
        const uint32_t size = get_local_cb_interface(CB_UNITS).fifo_size;
        uint32_t issued = 0, done = 0;
        const auto retire = [&]() {
            noc_async_read_barrier_with_trid(FIRST_TRID + done % DEPTH);
            send_number(done);
            cb_push_back(CB_UNITS, 1);
            ++done;
        };
        const auto read = [&](uint32_t from) {
            if (issued - done == DEPTH) {
                retire();
            }
            cb_reserve_back(CB_UNITS, issued - done + 1);
            uint32_t to = get_write_ptr(CB_UNITS) + (issued - done) * PART_BYTES;
            if (to >= limit) {
                to -= size;
            }
            noc_async_read_set_trid(FIRST_TRID + issued % DEPTH);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, from), to, PART_BYTES);
            ++issued;
        };
        for (uint32_t i = 0; i < GUESS_K; ++i) {
            for_units_in_bank(guess.id[i], bank, [&](uint32_t c) {
                const uint32_t from = weights + (guess.id[i] * HELD_UNITS + c) / BANKS * HELD_BYTES;
                for (uint32_t p = 0; p < HELD_PARTS; ++p) {
                    read(from + p * PART_BYTES);
                }
            });
        }
        while (issued != done) {
            retire();
        }
        ++served;
    }
};
#endif

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* busy =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(1));
#ifdef GUESS_K
    GuessedReads guessed(bank, 2 + 2 * ITEMS);
    const auto poll = [&]() { guessed.poll(); };
#else
    const auto poll = []() {};
#endif
    uint32_t issued = 0, done = 0;
    auto retire = [&]() {
        noc_async_read_barrier_with_trid(1 + done % DEPTH);
        cb_push_back(CB_SLOTS, SLOT);
        ++done;
    };
    const uint32_t limit = get_local_cb_interface(CB_SLOTS).fifo_limit;
    const uint32_t size = get_local_cb_interface(CB_SLOTS).fifo_size;
    for_each_slot(bank, 2, [&](uint32_t, uint32_t addr, uint32_t tiles) {
        poll();
        while (issued - done == DEPTH || !cb_pages_reservable_at_back(CB_SLOTS, (issued - done + 1) * SLOT)) {
            if (issued != done) {
                retire();
            }
            poll();
        }
        while (*busy != 0) {
            if (issued != done) {
                retire();
            }
            poll();  // also because the claim may wait for guessed units
            invalidate_l1_cache();
        }
        uint32_t dst = get_write_ptr(CB_SLOTS) + (issued - done) * SLOT_BYTES;
        if (dst >= limit) {
            dst -= size;
        }
        noc_async_read_set_trid(1 + issued % DEPTH);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, addr), dst, tiles * W_TILE);
        ++issued;
    });
    while (issued != done) {
        retire();
    }
#ifdef GUESS_K
    guessed.finish();
#endif
    noc_async_read_set_trid(0);
}
