// QSA gather: per query row, the K and V of the tokens it attends to, in compact caches for the decode SDPA.
//
// Row r's tokens are the groups of `sel` (C segments: a count, then group ids) and its own incomplete group
// (tokens 4 vis .. pos, vis = (pos + 1) / 4). Compact slot k (tokens 4 k .. 4 k + 3) holds the k-th of them, so
// the row attends to compact positions 0 .. cpos[r] = 4 n + (pos + 1 - 4 vis) - 1. Four aligned tokens are four
// face rows of a tile of the paged caches [blocks, 1, 64, 256], in every format: BF16 face rows of 32 bytes; BFP8 /
// BFP4 tiles start with the 64 shared exponents (one per face row) and then the face rows of 16 / 8 bytes.
//
// The CG cores of a row split its compact tile rows (8 slots each), up to the end of the SDPA chunk of the last
// slot: the SDPA reads whole chunks, and the zeros keep the NaN of stale DRAM out. Core 0 of row 0 writes cpos. A
// core reads the segment counts of its row, then per tile row only the ids of its 8 slots. The two data movement
// RISCs of a core run this kernel, one per cache (CACHE 0: K, 1: V), each with its own NoC.
// The caches may differ in format: PAGE, ROW and EXP are those of this RISC's cache, and the L1 stages of both
// caches take PAGE_MAX bytes per tile.
// compile-time args: [PAGE, ROW, EXP, C, SEG, CG, S_TILES, TABLE_BYTES, POS_BYTES, ROWS, CHUNK_TILES, CACHE,
//                    PAGE_MAX] + accessors (k_cache, v_cache, sel, table, pos, kc, vc, cpos)
// runtime args: [k_cache, v_cache, sel, table, pos, kc, vc, cpos, row, j]
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t PAGE = get_compile_time_arg_val(0);
constexpr uint32_t ROW = get_compile_time_arg_val(1);  // bytes of a face row's values
constexpr uint32_t EXP = get_compile_time_arg_val(2);  // bytes of shared exponents before them (0 or 64)
constexpr uint32_t C = get_compile_time_arg_val(3);
constexpr uint32_t SEG = get_compile_time_arg_val(4);
constexpr uint32_t CG = get_compile_time_arg_val(5);
constexpr uint32_t S_TILES = get_compile_time_arg_val(6);  // compact tile rows per row
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(7);
constexpr uint32_t POS_BYTES = get_compile_time_arg_val(8);
constexpr uint32_t ROWS = get_compile_time_arg_val(9);  // query rows
constexpr uint32_t CHUNK_TILES = get_compile_time_arg_val(10);  // tile rows per SDPA key chunk
constexpr uint32_t CACHE = get_compile_time_arg_val(11);
constexpr uint32_t PAGE_MAX = get_compile_time_arg_val(12);  // the larger tile of the two caches
constexpr auto k_args = TensorAccessorArgs<13>();
constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
constexpr auto sel_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<sel_args.next_compile_time_args_offset()>();
constexpr auto pos_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr auto kc_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr auto vc_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
constexpr auto cpos_args = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();
constexpr uint32_t CB = 0;
constexpr uint32_t COLS = 8;  // tiles across the head dim
constexpr uint32_t SLOTS_PER_TILE = 8;
constexpr uint32_t FACE = EXP ? 16 * ROW : 512;  // bytes of a face's values
constexpr uint32_t SEL_BYTES = C * SEG * 4;
constexpr uint32_t BLOCK = 64;

constexpr uint32_t up32(uint32_t x) { return (x + 31) & ~31u; }

constexpr uint32_t WINDOW = 16;  // ids a window read brings: 8 from any 32-byte boundary

// The groups of a row's compact slots: its select segments' counts, and a window of ids read from DRAM.
struct Rows {
    uint64_t sel;  // the row's sel page
    volatile tt_l1_ptr int32_t* counts;  // the count of segment s at int 8 s
    volatile tt_l1_ptr int32_t* window;
    uint32_t window_l1;
    uint32_t vis, n, tail;
    uint32_t first = ~0u;  // the sel int of window[0]

    // the groups of compact slots k0 .. k0 + 7 into g
    void groups(uint32_t k0, int32_t* g) {
        uint32_t s = 0, before = 0;  // the segment of slot k0 + i and the slots of the segments before it
        for (uint32_t i = 0; i < SLOTS_PER_TILE; ++i) {
            const uint32_t k = k0 + i;
            if (k >= n) {
                g[i] = k == n && tail ? int32_t(vis) : -1;
                continue;
            }
            while (k - before >= uint32_t(counts[8 * s])) {
                before += counts[8 * s];
                ++s;
            }
            const uint32_t at = s * SEG + 1 + (k - before);
            if (at < first || at >= first + WINDOW) {
                first = at & ~7u;
                const uint32_t bytes = SEL_BYTES - first * 4 < WINDOW * 4 ? SEL_BYTES - first * 4 : WINDOW * 4;
                noc_async_read(sel + first * 4, window_l1, bytes);
                noc_async_read_barrier();
            }
            g[i] = window[at - first];
        }
    }
};

void kernel_main() {
    const uint32_t k_addr = get_arg_val<uint32_t>(0);
    const uint32_t v_addr = get_arg_val<uint32_t>(1);
    const uint32_t sel_addr = get_arg_val<uint32_t>(2);
    const uint32_t table_addr = get_arg_val<uint32_t>(3);
    const uint32_t pos_addr = get_arg_val<uint32_t>(4);
    const uint32_t kc_addr = get_arg_val<uint32_t>(5);
    const uint32_t vc_addr = get_arg_val<uint32_t>(6);
    const uint32_t cpos_addr = get_arg_val<uint32_t>(7);
    const uint32_t row = get_arg_val<uint32_t>(8);
    const uint32_t j = get_arg_val<uint32_t>(9);
    const auto kcache = TensorAccessor(k_args, k_addr, PAGE);  // only this RISC's cache is read
    const auto vcache = TensorAccessor(v_args, v_addr, PAGE);
    const auto sel = TensorAccessor(sel_args, sel_addr, SEL_BYTES);
    const auto table = TensorAccessor(table_args, table_addr, TABLE_BYTES);
    const auto pos = TensorAccessor(pos_args, pos_addr, POS_BYTES);
    const auto kc = TensorAccessor(kc_args, kc_addr, PAGE);
    const auto vc = TensorAccessor(vc_args, vc_addr, PAGE);
    const auto cpos = TensorAccessor(cpos_args, cpos_addr, POS_BYTES);

    // L1: per cache the positions, the row's segment counts (32 bytes each) and id window and its table row; then
    // per cache 8 tiles and the exponents of the sources
    constexpr uint32_t HEAD = up32(POS_BYTES) + 32 * C + WINDOW * 4 + up32(TABLE_BYTES);
    const uint32_t base = get_write_ptr(CB) + CACHE * HEAD;
    const uint32_t counts_l1 = base + up32(POS_BYTES);
    const uint32_t window_l1 = counts_l1 + 32 * C;
    const uint32_t table_l1 = window_l1 + WINDOW * 4;
    const uint32_t tiles = get_write_ptr(CB) + 2 * HEAD;
    const uint32_t exps = tiles + 2 * COLS * PAGE_MAX;  // [cache][slot][col] 64 bytes
    noc_async_read(pos.get_noc_addr(0), base, POS_BYTES);
    for (uint32_t s = 0; s < C; ++s) {
        noc_async_read(sel.get_noc_addr(row) + s * SEG * 4, counts_l1 + 32 * s, 32);
    }
    noc_async_read(table.get_noc_addr(row), table_l1, TABLE_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(base);
    volatile tt_l1_ptr uint32_t* blocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_l1);

    if (CACHE == 0 && row == 0 && j == 0) {  // every row's last compact position
        const uint32_t counts = exps + 2 * SLOTS_PER_TILE * COLS * 64;
        volatile tt_l1_ptr int32_t* out = reinterpret_cast<volatile tt_l1_ptr int32_t*>(counts + 32 * C);
        for (uint32_t r = 0; r < ROWS; ++r) {
            int32_t total = 0;
            for (uint32_t s = 0; s < C; ++s) {
                noc_async_read(sel.get_noc_addr(r) + s * SEG * 4, counts + 32 * s, 32);
            }
            noc_async_read_barrier();
            for (uint32_t s = 0; s < C; ++s) {
                total += reinterpret_cast<volatile tt_l1_ptr int32_t*>(counts + 32 * s)[0];
            }
            const int32_t q = p[r];
            const int32_t tail = q < 0 ? 0 : (q + 1) - 4 * ((q + 1) / 4);
            out[r] = q < 0 ? -1 : 4 * total + tail - 1;
        }
        noc_async_write(counts + 32 * C, cpos.get_noc_addr(0), POS_BYTES);
    }

    const int32_t q = p[row];
    if (q < 0) {
        noc_async_write_barrier();
        return;
    }
    Rows rows{
        sel.get_noc_addr(row),
        reinterpret_cast<volatile tt_l1_ptr int32_t*>(counts_l1),
        reinterpret_cast<volatile tt_l1_ptr int32_t*>(window_l1),
        window_l1,
        uint32_t(q + 1) / 4,
        0,
        0};
    for (uint32_t s = 0; s < C; ++s) {
        rows.n += rows.counts[8 * s];
    }
    rows.tail = uint32_t(q + 1) - 4 * rows.vis;
    const uint32_t slots = rows.n + (rows.tail ? 1 : 0);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t used = (slots + SLOTS_PER_TILE - 1) / SLOTS_PER_TILE;
    const uint32_t end = (used + CHUNK_TILES - 1) / CHUNK_TILES * CHUNK_TILES;
    int32_t gs[SLOTS_PER_TILE];
    for (uint32_t tr = j; tr < end && tr < S_TILES; tr += CG) {
        rows.groups(tr * SLOTS_PER_TILE, gs);
        for (uint32_t s = 0; s < SLOTS_PER_TILE; ++s) {
            const int32_t g = gs[s];
            const uint32_t dh = s >> 2, dr = (4 * s) & 15;
            if (g < 0) {  // zeros: L1 garbage could be NaN, which the SDPA mask would not hide
                for (uint32_t t = CACHE * COLS; t < CACHE * COLS + COLS; ++t) {
                    for (uint32_t f = 0; f < 2; ++f) {
                        noc_async_read(zeros, tiles + CACHE * COLS * PAGE_MAX + (t - CACHE * COLS) * PAGE + EXP + (dh * 2 + f) * FACE + dr * ROW, 4 * ROW);
                    }
                }
                continue;
            }
            const uint32_t token = 4 * uint32_t(g);
            const uint32_t blk = blocks[token / BLOCK];
            const uint32_t src_tile = blk * 2 * COLS + ((token % BLOCK) / 32) * COLS;
            const uint32_t sh = (token & 31) >> 4, sr = token & 15;  // face half and row of the source
            {
                constexpr uint32_t cache = CACHE;
                const auto& src = cache ? vcache : kcache;
                for (uint32_t c = 0; c < COLS; ++c) {
                    const uint64_t from = src.get_noc_addr(src_tile + c);
                    const uint32_t to = tiles + cache * COLS * PAGE_MAX + c * PAGE;
                    if (EXP) {
                        noc_async_read(from, exps + ((cache * SLOTS_PER_TILE + s) * COLS + c) * 64, 64);
                    }
                    for (uint32_t f = 0; f < 2; ++f) {
                        noc_async_read(
                            from + EXP + (sh * 2 + f) * FACE + sr * ROW, to + EXP + (dh * 2 + f) * FACE + dr * ROW, 4 * ROW);
                    }
                }
            }
        }
        noc_async_read_barrier();
        if (EXP) {
            for (uint32_t s = 0; s < SLOTS_PER_TILE; ++s) {
                const int32_t g = gs[s];
                const uint32_t token = g < 0 ? 0 : 4 * uint32_t(g);
                const uint32_t sh = (token & 31) >> 4, sr = token & 15;
                const uint32_t dh = s >> 2, dr = (4 * s) & 15;
                {
                    constexpr uint32_t cache = CACHE;
                    // a group's four exponents of a face are one aligned word, as groups start at rows 4 k
                    for (uint32_t c = 0; c < COLS; ++c) {
                        volatile tt_l1_ptr uint32_t* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                            exps + ((cache * SLOTS_PER_TILE + s) * COLS + c) * 64);
                        volatile tt_l1_ptr uint32_t* to =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles + cache * COLS * PAGE_MAX + c * PAGE);
                        for (uint32_t f = 0; f < 2; ++f) {
                            to[((dh * 2 + f) * 16 + dr) / 4] = g < 0 ? 0 : from[((sh * 2 + f) * 16 + sr) / 4];
                        }
                    }
                }
            }
        }
        const uint32_t first = (row * S_TILES + tr) * COLS;
        for (uint32_t c = 0; c < COLS; ++c) {
            const auto& dst = CACHE ? vc : kc;
            noc_async_write(tiles + CACHE * COLS * PAGE_MAX + c * PAGE, dst.get_noc_addr(first + c), PAGE);
        }
        noc_async_write_barrier();
    }
    noc_async_write_barrier();
}
