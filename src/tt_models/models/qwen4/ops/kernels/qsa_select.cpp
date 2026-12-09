// QSA top-k: per query row, the TOPK compressed key blocks (groups) of the largest index scores.
//
// The scores tensor S [rows, lanes * WB * 32] fp32 (TILE) holds, per cache block of a lane, one tile column whose
// first SLOTS columns are the scores of the block's groups (the others belong to the raw-key ring and are not read).
// Row r sees the groups g < (pos[r] + 1) / 4. Up to TOPK visible groups it keeps all of them; beyond, C cores split
// the row's blocks and select the TOPK largest scores by a radix select on their bits (non-negative floats order as
// unsigned integers), 8 bits per pass. Core k sums bins [k B, k B + B) of every core's histogram and sends the sums to
// the row's first core (the leader), which picks the digit: no core adds more than 256 + C counts. Ties at the
// threshold go to the lower cores first. After each pass, only the keys with the chosen digits can still be at the
// threshold, so each core keeps those and the next pass reads only them.
//
// With C = 1 a core runs two rows, one on each data-movement processor (the second with CB_BASE 2, see qsa.py).
//
// Output: row r of `sel` (int32, row-major) holds C segments of SEG ints: core j's count, then its group ids.
// compile-time args: [TOPK, C, SEG, SLOTS] + accessors (S, pos, sel)
// runtime args: [S, pos, sel, row, lane, j, leader x, leader y, S_COLS, WB, POS_BYTES, KEYS]
//               + the NoC x, y of the row's cores 0 .. C - 1
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TOPK = get_compile_time_arg_val(0);
constexpr uint32_t C = get_compile_time_arg_val(1);
constexpr uint32_t SEG = get_compile_time_arg_val(2);
constexpr uint32_t SLOTS = get_compile_time_arg_val(3);  // groups per block
constexpr auto s_args = TensorAccessorArgs<4>();
constexpr uint32_t CORES = 12;  // the runtime arg of the row's first core
constexpr auto pos_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto sel_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
#ifndef CB_BASE
#define CB_BASE 0
#endif
constexpr uint32_t CB_WORK = CB_BASE;  // positions, score staging, keys, the output segment
constexpr uint32_t CB_COMM = CB_BASE + 1;  // see `Comm`
constexpr uint32_t SEM_UP = 0;
constexpr uint32_t SEM_DOWN = 1;
constexpr uint32_t SEM_SWAP = 2;
constexpr uint32_t F32_TILE_BYTES = 4096;
constexpr uint32_t STAGE_BLOCKS = 64;
constexpr uint32_t B = ((256 + C - 1) / C + 3) & ~3u;  // bins a core sums, a multiple of 16 bytes
constexpr uint32_t BINS = C * B;  // 256 and zero bins up to a multiple of C
// the comm buffer: this core's histogram, the B bins of every core's (its inbox), the leader's merged histogram,
// the leader's 16-byte slot per core, then 32 bytes of control and 16 per core
constexpr uint32_t HIST = 0;
constexpr uint32_t INBOX = HIST + BINS * 4;
constexpr uint32_t MERGED = INBOX + BINS * 4;
constexpr uint32_t SLOTS16 = MERGED + BINS * 4;
constexpr uint32_t CTRL = SLOTS16 + C * 16;

struct Comm {
    uint32_t base;
    uint32_t j;
    uint32_t lx, ly;
    uint32_t up_rounds, down_rounds, swap_rounds;

    volatile tt_l1_ptr uint32_t* at(uint32_t offset) const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + offset);
    }
    volatile tt_l1_ptr uint32_t* ctrl() const { return at(CTRL); }
    uint64_t core(uint32_t k, uint32_t addr) const {
        return get_noc_addr(get_arg_val<uint32_t>(CORES + 2 * k), get_arg_val<uint32_t>(CORES + 1 + 2 * k), addr);
    }

    // A core sends `bytes` from `offset` in its buffer to `to` in the leader's; the leader waits for all of them.
    void up(uint32_t offset, uint32_t to, uint32_t bytes) {
        ++up_rounds;
        if (j == 0) {
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_UP)), up_rounds * (C - 1));
            return;
        }
        noc_async_write(base + offset, get_noc_addr(lx, ly, base + to), bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(lx, ly, get_semaphore(SEM_UP)), 1);
    }

    // The histogram of the keys `hist` counted, summed over the row's cores into the leader's MERGED: core k sends
    // bins [k B, k B + B) to core k's inbox, which sums them and sends the sums up.
    void merge() {
        ++swap_rounds;
        for (uint32_t k = 0; k < C; ++k) {
            if (k != j) {
                noc_async_write(base + HIST + k * B * 4, core(k, base + INBOX + j * B * 4), B * 4);
            }
        }
        noc_async_write_barrier();
        for (uint32_t k = 0; k < C; ++k) {
            if (k != j) {
                noc_semaphore_inc(core(k, get_semaphore(SEM_SWAP)), 1);
            }
        }
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SWAP)), swap_rounds * (C - 1));
        volatile tt_l1_ptr uint32_t* hist = at(HIST);
        volatile tt_l1_ptr uint32_t* inbox = at(INBOX);
        volatile tt_l1_ptr uint32_t* sums = at(MERGED);  // staged in this core's MERGED at the same offset
        for (uint32_t i = 0; i < B; ++i) {
            uint32_t total = hist[j * B + i];
            for (uint32_t k = 0; k < C; ++k) {
                total += k == j ? 0 : inbox[k * B + i];
            }
            sums[j * B + i] = total;
        }
        up(MERGED + j * B * 4, MERGED + j * B * 4, B * 4);
    }

    // The leader sends the control words (32 bytes, the k-th core's at word 4 k when `per_core`) to every core;
    // the others wait for them.
    void down() {
        ++down_rounds;
        if (j != 0) {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_DOWN)), down_rounds);
            return;
        }
        for (uint32_t k = 1; k < C; ++k) {
            noc_async_write(base + CTRL, core(k, base + CTRL), 32 + 16 * C);
        }
        noc_async_write_barrier();
        for (uint32_t k = 1; k < C; ++k) {
            noc_semaphore_inc(core(k, get_semaphore(SEM_DOWN)), 1);
        }
    }
};

void kernel_main() {
    const uint32_t s_addr = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sel_addr = get_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(3);
    const uint32_t lane = get_arg_val<uint32_t>(4);
    const uint32_t j = get_arg_val<uint32_t>(5);
    Comm comm{get_write_ptr(CB_COMM), j, get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), 0, 0, 0};
    const uint32_t S_COLS = get_arg_val<uint32_t>(8);  // tile columns of S
    const uint32_t WB = get_arg_val<uint32_t>(9);  // blocks (tile columns) per lane
    const uint32_t POS_BYTES = get_arg_val<uint32_t>(10);
    const uint32_t KEYS = get_arg_val<uint32_t>(11);  // key capacity of a core
    const auto s = TensorAccessor(s_args, s_addr, F32_TILE_BYTES);
    const auto pos = TensorAccessor(pos_args, pos_addr, POS_BYTES);
    const auto sel = TensorAccessor(sel_args, sel_addr, C * SEG * 4);

    const uint32_t work = get_write_ptr(CB_WORK);
    const uint32_t stage = work + ((POS_BYTES + 31) & ~31u);
    const uint32_t keys_addr = stage + STAGE_BLOCKS * 64;
    const uint32_t cand_addr = keys_addr + KEYS * 4;
    const uint32_t out_addr = cand_addr + KEYS * 4;
    // only this core reads and writes its keys and candidates: plain pointers let the loops keep values in registers
    uint32_t* keys = reinterpret_cast<uint32_t*>(keys_addr);
    uint32_t* cand = reinterpret_cast<uint32_t*>(cand_addr);
    volatile tt_l1_ptr int32_t* out = reinterpret_cast<volatile tt_l1_ptr int32_t*>(out_addr);
    const uint64_t seg_dst = sel.get_noc_addr(row) + j * SEG * 4;

    noc_async_read(pos.get_noc_addr(0), work, POS_BYTES);
    noc_async_read_barrier();
    const int32_t p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(work)[row];
    const uint32_t vis = p < 0 ? 0 : uint32_t(p + 1) / 4;
    if (vis <= TOPK) {  // every visible group, from the leader
        const uint32_t n = j == 0 ? vis : 0;
        out[0] = n;
        for (uint32_t g = 0; g < n; ++g) {
            out[1 + g] = g;
        }
        noc_async_write(out_addr, seg_dst, ((n + 1) * 4 + 31) & ~31u);
        noc_async_write_barrier();
        return;
    }

    // this core's blocks and the keys of their visible groups
    const uint32_t nb = (vis + SLOTS - 1) / SLOTS;
    const uint32_t b0 = nb * j / C, b1 = nb * (j + 1) / C;
    const uint32_t tile_row = row / 32;
    const uint32_t in_tile = (((row & 31) >> 4) * 2 * 256 + (row & 15) * 16) * 4;  // columns 0-15 of the row
    uint32_t m = 0;
    for (uint32_t i0 = b0; i0 < b1; i0 += STAGE_BLOCKS) {
        const uint32_t i1 = i0 + STAGE_BLOCKS < b1 ? i0 + STAGE_BLOCKS : b1;
        for (uint32_t i = i0; i < i1; ++i) {
            const uint32_t tile = tile_row * S_COLS + lane * WB + i;
            noc_async_read(s.get_noc_addr(tile) + in_tile, stage + (i - i0) * 64, 64);
        }
        noc_async_read_barrier();
        for (uint32_t i = i0; i < i1; ++i) {
            volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + (i - i0) * 64);
            const uint32_t n = vis - i * SLOTS < SLOTS ? vis - i * SLOTS : SLOTS;
            for (uint32_t c = 0; c < n; ++c) {
                const uint32_t bits = v[c];
                keys[m++] = (bits & 0x80000000u) ? 0 : bits;  // -0.0 is zero
            }
        }
    }

    // radix select: `prefix` holds the chosen digits above bit `sh`, `want` how many of the keys with that
    // prefix are still to take. Each pass counts the keys `src[0 .. live)` with the prefix (all of them at first), then
    // keeps those with the new digit in `cand`, in place after the first pass.
    uint32_t prefix = 0, want = TOPK, sh = 32;
    uint32_t* hist = reinterpret_cast<uint32_t*>(comm.base + HIST);
    volatile tt_l1_ptr uint32_t* merged = comm.at(MERGED);
    volatile tt_l1_ptr uint32_t* ctrl = comm.ctrl();
    const uint32_t* src = keys;
    uint32_t live = m;
    for (uint32_t pass = 0; pass < 4; ++pass) {
        sh -= 8;
        for (uint32_t d = 0; d < BINS; ++d) {
            hist[d] = 0;
        }
        for (uint32_t k = 0; k < live; ++k) {
            ++hist[(src[k] >> sh) & 255];
        }
        __asm__ volatile("" ::: "memory");  // the histogram is in L1 before the NoC reads it
        comm.merge();
        if (j == 0) {
            uint32_t above = 0, d = 255;
            for (;; --d) {
                if (above + merged[d] >= want || d == 0) {
                    break;
                }
                above += merged[d];
            }
            ctrl[0] = d;
            ctrl[1] = want - above;
            ctrl[2] = merged[d] == want - above;  // every key with this prefix is taken
        }
        comm.down();
        const uint32_t digit = ctrl[0];
        prefix = (prefix << 8) | digit;
        want = ctrl[1];
        uint32_t kept = 0;
        for (uint32_t k = 0; k < live; ++k) {
            const uint32_t key = src[k];
            cand[kept] = key;
            kept += ((key >> sh) & 255) == digit;
        }
        src = cand;
        live = kept;
        if (ctrl[2]) {
            break;
        }
    }

    // keys above the threshold prefix are taken; of those equal to it, `want` in core order
    const uint32_t equal = live;
    volatile tt_l1_ptr uint32_t* slots = comm.at(SLOTS16);
    slots[4 * j] = equal;
    comm.up(SLOTS16 + 16 * j, SLOTS16 + 16 * j, 16);
    if (j == 0) {
        uint32_t left = want;
        for (uint32_t k = 0; k < C; ++k) {
            const uint32_t e = slots[4 * k];
            const uint32_t take = e < left ? e : left;
            ctrl[8 + 4 * k] = take;
            left -= take;
        }
    }
    comm.down();
    uint32_t take = ctrl[8 + 4 * j];
    uint32_t n = 0;
    uint32_t k = 0;
    for (uint32_t i = b0; i < b1; ++i) {
        const uint32_t count = vis - i * SLOTS < SLOTS ? vis - i * SLOTS : SLOTS;
        for (uint32_t c = 0; c < count; ++c, ++k) {
            const uint32_t key = keys[k] >> sh;
            if (key > prefix || (key == prefix && take)) {
                take -= key == prefix;
                out[1 + n++] = i * SLOTS + c;
            }
        }
    }
    out[0] = n;
    noc_async_write(out_addr, seg_dst, ((n + 1) * 4 + 31) & ~31u);
    noc_async_write_barrier();
}
