// Gate/up units that the prefetcher brought for guessed experts (ops/guess.py).
//
// A worker holds HELD_SLOTS units in L1. The units that a bank has of the guessed experts, in the order of the guess, go
// to the workers of the bank in turn. Once the routing is known, the units that nobody guessed take slots of wrong
// guesses. So every worker and the prefetcher know from the two lists alone which unit lies where.
#pragma once
#include <cstdint>

// The guess as it was sent: expert ids, a byte each, in GUESS_WORDS words at addresses of their own.
struct Guess {
    uint8_t id[GUESS_K];

    // Runtime arguments from `arg` on: the addresses of the words.
    explicit Guess(uint32_t arg) {
        for (uint32_t i = 0; i < GUESS_K; i += 4) {
            const uint32_t word = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(arg + i / 4));
            for (uint32_t j = i; j < i + 4 && j < GUESS_K; ++j) {
                id[j] = word >> 8 * (j - i);
            }
        }
    }
};

// Calls f(c) for the units c of expert e that lie in `bank`: unit e * UNITS + c is in bank (e * UNITS + c) % BANKS.
template <typename F>
FORCE_INLINE void for_units_in_bank(uint32_t e, uint32_t bank, F&& f) {
    for (uint32_t c = (bank + BANKS - e * HELD_UNITS % BANKS) % BANKS; c < HELD_UNITS; c += BANKS) {
        f(c);
    }
}

struct HeldUnit {
    uint8_t rank;  // of the expert in the list of selected experts
    uint8_t unit;  // c
    uint8_t slot;
};

struct HeldUnits {
    HeldUnit units[HELD_SLOTS];
    uint32_t hits = 0;     // the first units, which the prefetcher brings
    uint32_t count = 0;    // all units of this worker
    uint32_t guessed = 0;  // units that the prefetcher brings to this worker, right or wrong

    // `list`: the n selected experts. The bank's workers never need more than their slots, because there are
    // HELD_SLOTS * WORKERS of them and at most HELD_EXPERTS units.
    template <typename Id>
    HeldUnits(const Guess& guess, const Id* list, uint32_t n, uint32_t bank, uint32_t w) {
        constexpr uint32_t WORKERS = HELD_WORKERS;
        uint32_t used[WORKERS] = {}, load[WORKERS] = {}, j = 0, found = 0;
        for (uint32_t i = 0; i < GUESS_K; ++i) {
            uint32_t rank = 0;
            while (rank < n && list[rank] != guess.id[i]) {
                ++rank;
            }
            if (rank < n) {
                found |= 1u << rank;
            }
            for_units_in_bank(guess.id[i], bank, [&](uint32_t c) {
                const uint32_t owner = j % WORKERS, slot = j / WORKERS;
                ++j;
                guessed += owner == w;
                if (rank < n) {
                    used[owner] |= 1u << slot;
                    ++load[owner];
                    add(owner == w, rank, c, slot);
                }
            });
        }
        hits = count;
        for (uint32_t rank = 0; rank < n; ++rank) {
            if (found >> rank & 1) {
                continue;
            }
            for_units_in_bank(list[rank], bank, [&](uint32_t c) {
                uint32_t owner = 0;
                for (uint32_t i = 1; i < WORKERS; ++i) {
                    owner = load[i] < load[owner] ? i : owner;
                }
                const uint32_t slot = __builtin_ctz(~used[owner]);
                used[owner] |= 1u << slot;
                ++load[owner];
                add(owner == w, rank, c, slot);
            });
        }
    }

    FORCE_INLINE void add(bool mine, uint32_t rank, uint32_t c, uint32_t slot) {
        if (mine) {
            units[count++] = {uint8_t(rank), uint8_t(c), uint8_t(slot)};
        }
    }
};
