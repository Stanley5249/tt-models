// QSA mask: the additive attention mask of query rows over a pass's keys, for the prefill SDPA.
//
// mask [1, 1, R, W * 32] bf16 TILE. Row r, at position pos[r], gets 0 at the tokens of the groups it selected
// (row r of `sel`: C segments of a count, then group ids) and of its own incomplete group (tokens 4 vis .. pos,
// vis = (pos + 1) / 4), and -inf elsewhere. A row with pos < 0 (padding) gets 0 at token 0 only, so its softmax
// stays finite.
//
// A core builds items of tiles: tile row tr (rows 32 tr ..), columns [c0, c0 + n), in L1, then writes them. Four
// aligned tokens are four values of one face row: 8 bytes.
// compile-time args: [C, SEG] + accessors (sel, pos, mask)
// runtime args: [sel, pos, mask, W, POS_BYTES, items, OUT_TR, (tr, c0, n) per item]; tile row tr of the rows
// goes to tile row OUT_TR + tr of the mask
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t C = get_compile_time_arg_val(0);
constexpr uint32_t SEG = get_compile_time_arg_val(1);
constexpr auto sel_args = TensorAccessorArgs<2>();
constexpr auto pos_args = TensorAccessorArgs<sel_args.next_compile_time_args_offset()>();
constexpr auto mask_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr uint32_t CB = 0;
constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t SEL_BYTES = C * SEG * 4;
constexpr uint32_t NEG_INF = 0xFF80FF80u;  // two bf16 -inf

FORCE_INLINE uint32_t up32(uint32_t x) { return (x + 31) & ~31u; }

// the byte offset of value (r, c) in a bf16 tile
FORCE_INLINE uint32_t offset(uint32_t r, uint32_t c) {
    return (((r >> 4) << 1) + (c >> 4)) * 512 + (r & 15) * 32 + (c & 15) * 2;
}

void kernel_main() {
    const uint32_t sel_addr = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr = get_arg_val<uint32_t>(1);
    const uint32_t mask_addr = get_arg_val<uint32_t>(2);
    const uint32_t W = get_arg_val<uint32_t>(3);  // key tiles of the mask
    const uint32_t POS_BYTES = get_arg_val<uint32_t>(4);
    const uint32_t items = get_arg_val<uint32_t>(5);
    const uint32_t OUT_TR = get_arg_val<uint32_t>(6);
    const auto sel = TensorAccessor(sel_args, sel_addr, SEL_BYTES);
    const auto pos = TensorAccessor(pos_args, pos_addr, POS_BYTES);
    const auto mask = TensorAccessor(mask_args, mask_addr, TILE_BYTES);

    // L1: positions, the sel rows of a tile row, then the tiles
    const uint32_t base = get_write_ptr(CB);
    const uint32_t sel_l1 = base + up32(POS_BYTES);
    const uint32_t tiles = sel_l1 + 32 * up32(SEL_BYTES);
    noc_async_read(pos.get_noc_addr(0), base, POS_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(base);
    const uint64_t self = get_noc_addr(tiles);
    uint32_t loaded = 0xFFFFFFFFu;  // the tile row whose sel rows are in L1

    for (uint32_t it = 0; it < items; ++it) {
        const uint32_t tr = get_arg_val<uint32_t>(7 + 3 * it);
        const uint32_t c0 = get_arg_val<uint32_t>(8 + 3 * it);
        const uint32_t n = get_arg_val<uint32_t>(9 + 3 * it);
        if (tr != loaded) {
            for (uint32_t r = 0; r < 32; ++r) {
                if (p[32 * tr + r] >= 0) {
                    noc_async_read(sel.get_noc_addr(32 * tr + r), sel_l1 + r * up32(SEL_BYTES), SEL_BYTES);
                }
            }
            loaded = tr;
        }
        // -inf: one tile by the core, the others copied from it
        volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles);
        for (uint32_t i = 0; i < TILE_BYTES / 4; ++i) {
            words[i] = NEG_INF;
        }
        for (uint32_t i = 1; i < n; ++i) {
            noc_async_read(self, tiles + i * TILE_BYTES, TILE_BYTES);
        }
        noc_async_read_barrier();
        const uint32_t lo = c0 * 32, hi = (c0 + n) * 32;  // the tokens of this item's tiles
        for (uint32_t r = 0; r < 32; ++r) {
            const int32_t q = p[32 * tr + r];
            if (q < 0) {
                if (c0 == 0) {
                    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles + offset(r, 0)) = 0;
                }
                continue;
            }
            volatile tt_l1_ptr int32_t* s =
                reinterpret_cast<volatile tt_l1_ptr int32_t*>(sel_l1 + r * up32(SEL_BYTES));
            for (uint32_t k = 0; k < C; ++k) {
                const uint32_t count = s[k * SEG];
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t t = 4 * uint32_t(s[k * SEG + 1 + i]);
                    if (t < lo || t >= hi) {
                        continue;
                    }
                    const uint32_t at = tiles + (t / 32 - c0) * TILE_BYTES + offset(r, t & 31);
                    volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
                    v[0] = 0;
                    v[1] = 0;
                }
            }
            for (uint32_t t = 4 * ((uint32_t(q) + 1) / 4); t <= uint32_t(q); ++t) {
                if (t >= lo && t < hi) {
                    const uint32_t at = tiles + (t / 32 - c0) * TILE_BYTES + offset(r, t & 31);
                    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(at) = 0;
                }
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write(tiles + i * TILE_BYTES, mask.get_noc_addr((OUT_TR + tr) * W + c0 + i), TILE_BYTES);
        }
        noc_async_write_barrier();
    }
}
