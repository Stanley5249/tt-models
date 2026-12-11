// QSA sparse prefill attention, planner: per unit (a tile row of 32 pass rows), the key tiles that any of its rows
// attends to, the chunks of SK of them that the loader reads, their additive mask and their value tiles. The planner
// reads the values on its own NoC while it builds the mask, so that the loader reads only the keys: one RISC issuing
// both left the compute waiting on the reads.
//
// Row i of the pass is at position first + i (i < count; later rows are padding). Row r of a unit attends to the
// tokens of the groups in its `sel` row (a count, then ascending group ids, see qsa_select.cpp) and to its own,
// incomplete group: tokens 4 ((p + 1) / 4) .. p. A key tile holds 8 groups. The unit's key tiles are the union of
// its rows' tiles, in ascending order; the mask of a tile is 0 where the row attends, else NEG, a large finite
// negative, so that a row without keys in a chunk keeps a finite maximum. Padding rows attend to nothing.
// compile-time args: [SK, SEG, CAP, V_PAGE, TABLE_BYTES] + accessors (sel, v, table)
// runtime args: [sel, first, count, first unit, unit step, units, v, table]
#include "api/dataflow/dataflow_api.h"
#include "qsa_attend.hpp"

using namespace qsa_attend;

constexpr uint32_t SK = get_compile_time_arg_val(0);  // key tiles per chunk
constexpr uint32_t SEG = get_compile_time_arg_val(1);  // ints per sel row
constexpr uint32_t CAP = get_compile_time_arg_val(2);  // key tiles a context can have, a multiple of 32
constexpr uint32_t V_PAGE = get_compile_time_arg_val(3);
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(4);
constexpr auto sel_args = TensorAccessorArgs<5>();
constexpr auto v_args = TensorAccessorArgs<sel_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
constexpr uint32_t SEL_BYTES = SEG * 4;
constexpr uint32_t SEL_STRIDE = (SEL_BYTES + 31) & ~31u;
constexpr uint32_t NEG2 = 0xFE96FE96u;  // two bf16 -1e38

FORCE_INLINE void fill(uint32_t addr, uint32_t words, uint32_t value) {
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < words; ++i) {
        w[i] = value;
    }
}

void kernel_main() {
    const uint32_t sel_addr = get_arg_val<uint32_t>(0);
    const int32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t unit0 = get_arg_val<uint32_t>(3);
    const uint32_t step = get_arg_val<uint32_t>(4);
    const uint32_t units = get_arg_val<uint32_t>(5);
    const auto sel = TensorAccessor(sel_args, sel_addr, SEL_BYTES);
    const auto v = TensorAccessor(v_args, get_arg_val<uint32_t>(6), V_PAGE);
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(7), TABLE_BYTES);

    // scratch: the unit's sel rows, the bitmap of its key tiles, their list
    const uint32_t base = get_write_ptr(CB_PLAN);
    const uint32_t bitmap_addr = base + 32 * SEL_STRIDE;
    const uint32_t list_addr = bitmap_addr + CAP / 8;
    volatile tt_l1_ptr uint32_t* bitmap = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bitmap_addr);
    volatile tt_l1_ptr uint16_t* list = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(list_addr);
    // the page table row, after the list
    const uint32_t blocks_addr = (list_addr + 2 * CAP + 31) & ~31u;
    noc_async_read(table.get_noc_addr(0), blocks_addr, TABLE_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* blocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(blocks_addr);

    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t tr = unit0 + u * step;
        int32_t pos[32];
        uint32_t cnt[32], ptr[32];
        int32_t last = -1;
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t i = 32 * tr + r;
            pos[r] = i < count ? first + int32_t(i) : -1;
            if (pos[r] >= 0) {
                noc_async_read(sel.get_noc_addr(i), base + r * SEL_STRIDE, SEL_BYTES);
                last = pos[r];
            }
        }
        const uint32_t tiles = last < 0 ? 1 : uint32_t(last) / 32 + 1;
        const uint32_t words = (tiles + 31) / 32;
        fill(bitmap_addr, words, 0);
        noc_async_read_barrier();
        for (uint32_t r = 0; r < 32; ++r) {
            ptr[r] = 1;
            cnt[r] = 0;
            if (pos[r] < 0) {
                continue;
            }
            const uint32_t* row = reinterpret_cast<const uint32_t*>(base + r * SEL_STRIDE);
            cnt[r] = row[0];
            for (uint32_t k = 1; k <= cnt[r]; ++k) {
                const uint32_t t = row[k] / GROUPS_PER_TILE;
                bitmap[t >> 5] |= 1u << (t & 31);
            }
            const uint32_t own = 4 * ((uint32_t(pos[r]) + 1) / 4);
            if (own <= uint32_t(pos[r])) {
                const uint32_t t = own / 32;
                bitmap[t >> 5] |= 1u << (t & 31);
            }
        }
        if (last < 0) {
            bitmap[0] = 1;  // a padding unit reads one tile, all masked
        }
        uint32_t n = 0;
        for (uint32_t w = 0; w < words; ++w) {
            uint32_t bits = bitmap[w];
            while (bits) {
                const uint32_t b = __builtin_ctz(bits);
                list[n++] = uint16_t(32 * w + b);
                bits &= bits - 1;
            }
        }
        const uint32_t chunks = (n + SK - 1) / SK;

        cb_reserve_back(CB_RANGE, 1);
        volatile tt_l1_ptr uint32_t* range = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_RANGE));
        range[0] = 0;
        range[1] = chunks;
        cb_push_back(CB_RANGE, 1);
        cb_reserve_back(CB_IDS, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_IDS))[0] = chunks;
        cb_push_back(CB_IDS, 1);

        for (uint32_t c = 0; c < chunks; ++c) {
            cb_reserve_back(CB_IDS, 1);
            volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_IDS));
            for (uint32_t j = 0; j < SK; ++j) {
                const uint32_t k = c * SK + j;
                ids[j] = list[k < n ? k : n - 1];
            }
            cb_push_back(CB_IDS, 1);

            // the chunk's value tiles, read while the mask is built
            cb_reserve_back(CB_V, SK * DT);
            const uint32_t vbuf = get_write_ptr(CB_V);
            for (uint32_t j = 0; j < SK; ++j) {
                const uint32_t k = c * SK + j;
                const uint32_t t = list[k < n ? k : n - 1];
                const uint32_t src = blocks[t / BLOCK_TILES] * (BLOCK_TILES * DT) + (t % BLOCK_TILES) * DT;
                for (uint32_t d = 0; d < DT; ++d) {
                    noc_async_read(v.get_noc_addr(src + d), vbuf + (j * DT + d) * V_PAGE, V_PAGE);
                }
            }

            cb_reserve_back(CB_MASK, HEADS * SK);
            const uint32_t mask = get_write_ptr(CB_MASK);
            for (uint32_t j = 0; j < SK; ++j) {
                const uint32_t tile = mask + j * BF16_TILE;
                const uint32_t k = c * SK + j;
                if (k >= n) {
                    fill(tile, BF16_TILE / 4, NEG2);
                    continue;
                }
                const uint32_t t = list[k];
                for (uint32_t r = 0; r < 32; ++r) {
                    uint32_t bits = 0;
                    if (pos[r] >= 0) {
                        const uint32_t* row = reinterpret_cast<const uint32_t*>(base + r * SEL_STRIDE);
                        while (ptr[r] <= cnt[r] && row[ptr[r]] / GROUPS_PER_TILE == t) {
                            bits |= 1u << (row[ptr[r]] % GROUPS_PER_TILE);
                            ++ptr[r];
                        }
                    }
                    // group g: columns 4 g .. 4 g + 3, 8 bytes of a face row
                    const uint32_t face_row = tile + ((r >> 4) * 2) * 512 + (r & 15) * 32;
                    volatile tt_l1_ptr uint32_t* lo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(face_row);
                    volatile tt_l1_ptr uint32_t* hi = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(face_row + 512);
                    for (uint32_t g = 0; g < 4; ++g) {
                        const uint32_t v = (bits >> g) & 1 ? 0 : NEG2;
                        lo[2 * g] = v;
                        lo[2 * g + 1] = v;
                        const uint32_t w = (bits >> (g + 4)) & 1 ? 0 : NEG2;
                        hi[2 * g] = w;
                        hi[2 * g + 1] = w;
                    }
                    if (pos[r] >= 0) {
                        const uint32_t p = uint32_t(pos[r]);
                        const uint32_t own = 4 * ((p + 1) / 4);
                        if (own <= p && own / 32 == t) {
                            for (uint32_t q = own; q <= p; ++q) {
                                const uint32_t col = q % 32;
                                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
                                    face_row + (col >> 4) * 512 + (col & 15) * 2) = 0;
                            }
                        }
                    }
                }
            }
            // every head's tile row of the mask is the same
            const uint64_t src = get_noc_addr(mask);
            for (uint32_t h = 1; h < HEADS; ++h) {
                noc_async_read(src, mask + h * SK * BF16_TILE, SK * BF16_TILE);
            }
            noc_async_read_barrier();
            cb_push_back(CB_V, SK * DT);
            cb_push_back(CB_MASK, HEADS * SK);
        }
    }
}
