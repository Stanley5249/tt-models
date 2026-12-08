// QSA rows: row i of the bf16 TILE tensor src [N, 128] goes to row dst[i] % 32 of tile row dst[i] / 32 of the
// indexer cache [blocks, 1, 32, 128] (dst: int32 [N], -1 skips the row). The prefill passes write their group keys
// and the raw keys of their last, incomplete group with it.
// compile-time args: accessors (src, map, cache)
// runtime args: [src, map, cache, n]
#include "api/dataflow/dataflow_api.h"

constexpr auto src_args = TensorAccessorArgs<0>();
constexpr auto map_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
constexpr auto cache_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t face_bytes = 512;
constexpr uint32_t COLS = 4;  // tiles across the key dim
constexpr uint32_t CB = 0;

// the byte offset of face row r (of its upper or lower face pair) in a tile
FORCE_INLINE uint32_t row_offset(uint32_t r) { return ((r & 31) >> 4) * 2 * face_bytes + (r & 15) * 32; }

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t map_addr = get_arg_val<uint32_t>(1);
    const uint32_t cache_addr = get_arg_val<uint32_t>(2);
    const uint32_t N = get_arg_val<uint32_t>(3);
    const uint32_t MAP_BYTES = N * 4;
    const auto src = TensorAccessor(src_args, src_addr, tile_bytes);
    const auto map = TensorAccessor(map_args, map_addr, MAP_BYTES);
    const auto cache = TensorAccessor(cache_args, cache_addr, tile_bytes);
    const uint32_t stage = get_write_ptr(CB);
    const uint32_t rows = stage + ((MAP_BYTES + 31) & ~31u);  // one tile row of src: COLS tiles
    noc_async_read(map.get_noc_addr(0), stage, MAP_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* dst = reinterpret_cast<volatile tt_l1_ptr int32_t*>(stage);
    for (uint32_t tr = 0; tr * 32 < N; ++tr) {
        noc_async_write_barrier();  // the stage of the last tile row is free again
        for (uint32_t c = 0; c < COLS; ++c) {
            noc_async_read(src.get_noc_addr(tr * COLS + c), rows + c * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t i = tr * 32; i < N && i < tr * 32 + 32; ++i) {
            if (dst[i] < 0) {
                continue;
            }
            const uint32_t to = uint32_t(dst[i]);
            const uint32_t from = rows + row_offset(i);
            for (uint32_t c = 0; c < COLS; ++c) {
                const uint64_t addr = cache.get_noc_addr((to / 32) * COLS + c) + row_offset(to);
                noc_async_write(from + c * tile_bytes, addr, 32);
                noc_async_write(from + c * tile_bytes + face_bytes, addr + face_bytes, 32);
            }
        }
    }
    noc_async_write_barrier();
}
