// QSA top-k: per query row, the TOPK compressed key blocks (groups) of the largest index scores.
//
// The scores tensor S [rows, lanes * WB * 32] fp32 (TILE) holds, per cache block of a lane, one tile column whose
// first SLOTS columns are the scores of the block's groups (the others belong to the raw-key ring and are not read).
// Row r sees the groups g < (pos[r] + 1) / 4. Up to TOPK visible groups it keeps all of them; beyond, C cores split
// the row's blocks and select the TOPK largest scores by a radix select on their bits (non-negative floats order as
// unsigned integers), 8 bits per pass, with the counts summed on the row's first core (the leader). Ties at the
// threshold go to the lower cores first.
//
// Output: row r of `sel` (int32, row-major) holds C segments of SEG ints: core j's count, then its group ids.
// compile-time args: [TOPK, C, SEG, SLOTS] + accessors (S, pos, sel)
// runtime args: [S, pos, sel, row, lane, j, leader x, leader y, S_COLS, WB, POS_BYTES, KEYS]
//               + (leader) the NoC x, y of cores 1 .. C - 1
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TOPK = get_compile_time_arg_val(0);
constexpr uint32_t C = get_compile_time_arg_val(1);
constexpr uint32_t SEG = get_compile_time_arg_val(2);
constexpr uint32_t SLOTS = get_compile_time_arg_val(3);  // groups per block
constexpr auto s_args = TensorAccessorArgs<4>();
constexpr uint32_t OTHERS = 12;  // the runtime arg of the leader's first other core
constexpr auto pos_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto sel_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr uint32_t CB_WORK = 0;  // positions, score staging, keys, the output segment
constexpr uint32_t CB_COMM = 1;  // C slots of 1 KB that the leader gathers, then 32 bytes of control
constexpr uint32_t SEM_UP = 0;
constexpr uint32_t SEM_DOWN = 1;
constexpr uint32_t F32_TILE_BYTES = 4096;
constexpr uint32_t STAGE_BLOCKS = 64;
constexpr uint32_t SLOT_BYTES = 1024;
constexpr uint32_t CTRL = C * SLOT_BYTES;

struct Comm {
    uint32_t base;
    uint32_t j;
    uint32_t lx, ly;
    uint32_t up_rounds, down_rounds;

    // the slot words of core j (the leader's L1), and the control words (every core's L1)
    volatile tt_l1_ptr uint32_t* slot(uint32_t k) const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + k * SLOT_BYTES);
    }
    volatile tt_l1_ptr uint32_t* ctrl() const { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + CTRL); }

    // A core sends `bytes` of its slot to the leader; the leader waits for all of them.
    void up(uint32_t bytes) {
        ++up_rounds;
        if (j == 0) {
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_UP)), up_rounds * (C - 1));
            return;
        }
        noc_async_write(base + j * SLOT_BYTES, get_noc_addr(lx, ly, base + j * SLOT_BYTES), bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(lx, ly, get_semaphore(SEM_UP)), 1);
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
            const uint32_t x = get_arg_val<uint32_t>(OTHERS + 2 * (k - 1));
            const uint32_t y = get_arg_val<uint32_t>(OTHERS + 1 + 2 * (k - 1));
            noc_async_write(base + CTRL, get_noc_addr(x, y, base + CTRL), 32 + 16 * C);
        }
        noc_async_write_barrier();
        for (uint32_t k = 1; k < C; ++k) {
            const uint32_t x = get_arg_val<uint32_t>(OTHERS + 2 * (k - 1));
            const uint32_t y = get_arg_val<uint32_t>(OTHERS + 1 + 2 * (k - 1));
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SEM_DOWN)), 1);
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
    Comm comm{get_write_ptr(CB_COMM), j, get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), 0, 0};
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
    const uint32_t out_addr = keys_addr + KEYS * 4;
    volatile tt_l1_ptr uint32_t* keys = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(keys_addr);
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
    // prefix are still to take
    uint32_t prefix = 0, want = TOPK, sh = 32;
    volatile tt_l1_ptr uint32_t* hist = comm.slot(j);
    volatile tt_l1_ptr uint32_t* ctrl = comm.ctrl();
    for (uint32_t pass = 0; pass < 4; ++pass) {
        const uint32_t hi = sh;  // keys whose bits from `hi` up equal `prefix` compete
        sh -= 8;
        for (uint32_t d = 0; d < 256; ++d) {
            hist[d] = 0;
        }
        for (uint32_t k = 0; k < m; ++k) {
            const uint32_t key = keys[k];
            if (hi == 32 || (key >> hi) == prefix) {
                ++hist[(key >> sh) & 255];
            }
        }
        comm.up(SLOT_BYTES);
        if (j == 0) {
            for (uint32_t k = 1; k < C; ++k) {
                volatile tt_l1_ptr uint32_t* other = comm.slot(k);
                for (uint32_t d = 0; d < 256; ++d) {
                    hist[d] += other[d];
                }
            }
            uint32_t above = 0, d = 255;
            for (;; --d) {
                if (above + hist[d] >= want || d == 0) {
                    break;
                }
                above += hist[d];
            }
            ctrl[0] = d;
            ctrl[1] = want - above;
            ctrl[2] = hist[d] == want - above;  // every key with this prefix is taken
        }
        comm.down();
        prefix = (prefix << 8) | ctrl[0];
        want = ctrl[1];
        if (ctrl[2]) {
            break;
        }
    }

    // keys above the threshold prefix are taken; of those equal to it, `want` in core order
    uint32_t above = 0, equal = 0;
    for (uint32_t k = 0; k < m; ++k) {
        const uint32_t key = keys[k] >> sh;
        above += key > prefix;
        equal += key == prefix;
    }
    hist[0] = equal;
    comm.up(32);
    if (j == 0) {
        uint32_t left = want;
        for (uint32_t k = 0; k < C; ++k) {
            const uint32_t e = k == 0 ? equal : comm.slot(k)[0];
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
