// KV rows: the new K or V rows of a lane into its paged cache [blocks, 1, 64, 256], in BF16, BFP8 or BFP4.
//
// The lane's R rows are tile rows of its shard [R * 32, 256] (bf16 TILE, in this core's L1): row j's values are row 0
// of tile row j. Row j goes to position pos[lane * R + j] (-1, or past the lane's page table, skips it). A cache tile
// row is read, the rows that land in it are written into it, and it goes back to DRAM; rows of a lane that share a
// tile row (consecutive positions) cost one read and one write. A BFP face row (16 values) has an exponent of its
// own, so writing one changes no other row: the shared exponent is the largest of the 16, and each value rounds to
// nearest, ties to even, as tt-metal's packer of host tensors does (blockfloat_common.cpp).
//
// The two data movement RISCs of a core run this kernel, one per half of the head dim (4 tile columns each).
// compile-time args: [PAGE, ROW, EXP, MBITS, R, POS_BYTES, TABLE_BYTES, HALF, REGION] + accessors (cache, pos, table)
// runtime args: [cache, pos, table, src (the shard's L1 address), lane]
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t PAGE = get_compile_time_arg_val(0);  // bytes of a cache tile
constexpr uint32_t ROW = get_compile_time_arg_val(1);  // bytes of a face row's values: 32, 16 or 8
constexpr uint32_t EXP = get_compile_time_arg_val(2);  // bytes of shared exponents before them: 0 or 64
constexpr uint32_t MBITS = get_compile_time_arg_val(3);  // BFP mantissa bits: 7 or 3
constexpr uint32_t R = get_compile_time_arg_val(4);  // rows per lane
constexpr uint32_t POS_BYTES = get_compile_time_arg_val(5);
constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(6);  // a lane's table row, a multiple of 32
constexpr uint32_t HALF = get_compile_time_arg_val(7);
constexpr uint32_t REGION = get_compile_time_arg_val(8);  // L1 bytes of each RISC's stage
constexpr auto cache_args = TensorAccessorArgs<9>();
constexpr auto pos_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr uint32_t CB = 0;
constexpr uint32_t COLS = 4;  // tile columns per RISC
constexpr uint32_t ALL_COLS = 8;
constexpr uint32_t BLOCK = 64;
constexpr uint32_t IN_TILE = 2048;  // a bf16 tile of the shard
constexpr uint32_t IN_FACE = 512;
constexpr uint32_t FACE = EXP ? 16 * ROW : 512;  // bytes of a cache face's values

constexpr uint32_t up32(uint32_t x) { return (x + 31) & ~31u; }

// bf16 bits b as a BFP value of MBITS mantissa bits (the sign above them) under the shared exponent e
FORCE_INLINE uint32_t to_bfp(uint32_t b, uint32_t e) {
    const uint32_t exp = (b >> 7) & 0xff;
    if (exp == 0) {
        return 0;
    }
    constexpr uint32_t SHIFT = 24 - MBITS;
    constexpr uint32_t TIE = 1u << (SHIFT - 1);
    constexpr uint32_t MAX = (1u << MBITS) - 1;
    const uint32_t d = e - exp;
    uint32_t m = ((0x80u | (b & 0x7f)) << 16);  // the 24-bit mantissa with its hidden bit
    m = d > 31 ? 0 : m >> d;
    const uint32_t round = m & ((1u << SHIFT) - 1);
    uint32_t q = m >> SHIFT;
    if (round > TIE || (round == TIE && (q & 1))) {
        q += 1;
    }
    q = q > MAX ? MAX : q;
    return q ? (((b >> 15) & 1) << MBITS) | q : 0;
}

// the 16 bf16 values at src into face row fr of face f of the cache tile at t
FORCE_INLINE void put_row(uint32_t src, uint32_t t, uint32_t f, uint32_t fr) {
    volatile tt_l1_ptr uint16_t* v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
    if constexpr (EXP == 0) {
        volatile tt_l1_ptr uint32_t* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        volatile tt_l1_ptr uint32_t* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + f * FACE + fr * ROW);
        for (uint32_t i = 0; i < 8; ++i) {
            to[i] = from[i];
        }
        return;
    } else {
        uint32_t e = 0;
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t x = (v[i] >> 7) & 0xff;
            e = x > e ? x : e;
        }
        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(t)[f * 16 + fr] = uint8_t(e);
        volatile tt_l1_ptr uint8_t* out = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(t + EXP + f * FACE + fr * ROW);
        if constexpr (MBITS == 7) {
            for (uint32_t i = 0; i < 16; ++i) {
                out[i] = uint8_t(to_bfp(v[i], e));
            }
        } else {
            for (uint32_t i = 0; i < 8; ++i) {
                out[i] = uint8_t(to_bfp(v[2 * i], e) | (to_bfp(v[2 * i + 1], e) << 4));
            }
        }
    }
}

void kernel_main() {
    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr = get_arg_val<uint32_t>(1);
    const uint32_t table_addr = get_arg_val<uint32_t>(2);
    const uint32_t src = get_arg_val<uint32_t>(3);
    const uint32_t lane = get_arg_val<uint32_t>(4);
    const auto cache = TensorAccessor(cache_args, cache_addr, PAGE);
    const auto pos = TensorAccessor(pos_args, pos_addr, POS_BYTES);
    const auto table = TensorAccessor(table_args, table_addr, TABLE_BYTES);

    // L1: the positions, 32 bytes of the table row, then COLS cache tiles
    const uint32_t base = get_write_ptr(CB) + HALF * REGION;
    const uint32_t entry_l1 = base + up32(POS_BYTES);
    const uint32_t tiles = entry_l1 + 32;
    noc_async_read(pos.get_noc_addr(0), base, POS_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(base);
    volatile tt_l1_ptr uint32_t* entry = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(entry_l1);

    int32_t loaded = -1;  // the cache tile row in `tiles`: 2 block + its tile row
    for (uint32_t j = 0; j < R; ++j) {
        const int32_t at = p[lane * R + j];
        if (at < 0 || uint32_t(at) / BLOCK * 4 >= TABLE_BYTES) {
            continue;
        }
        const uint32_t bi = uint32_t(at) / BLOCK;
        noc_async_read(table.get_noc_addr(lane) + (bi * 4 & ~31u), entry_l1, 32);
        noc_async_read_barrier();
        const uint32_t block = entry[bi % 8];
        const uint32_t r = uint32_t(at) % BLOCK;
        const int32_t key = int32_t(2 * block + r / 32);
        if (key != loaded) {
            if (loaded >= 0) {
                const uint32_t first = uint32_t(loaded) * ALL_COLS + HALF * COLS;
                for (uint32_t c = 0; c < COLS; ++c) {
                    noc_async_write(tiles + c * PAGE, cache.get_noc_addr(first + c), PAGE);
                }
                noc_async_write_barrier();
            }
            const uint32_t first = uint32_t(key) * ALL_COLS + HALF * COLS;
            for (uint32_t c = 0; c < COLS; ++c) {
                noc_async_read(cache.get_noc_addr(first + c), tiles + c * PAGE, PAGE);
            }
            noc_async_read_barrier();
            loaded = key;
        }
        const uint32_t rr = r % 32;
        for (uint32_t c = 0; c < COLS; ++c) {
            const uint32_t in = src + (j * ALL_COLS + HALF * COLS + c) * IN_TILE;
            for (uint32_t h = 0; h < 2; ++h) {
                put_row(in + h * IN_FACE, tiles + c * PAGE, (rr >> 4) * 2 + h, rr & 15);
            }
        }
    }
    if (loaded >= 0) {
        const uint32_t first = uint32_t(loaded) * ALL_COLS + HALF * COLS;
        for (uint32_t c = 0; c < COLS; ++c) {
            noc_async_write(tiles + c * PAGE, cache.get_noc_addr(first + c), PAGE);
        }
    }
    noc_async_write_barrier();
}
