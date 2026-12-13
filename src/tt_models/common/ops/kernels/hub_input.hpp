// The input of a streaming program in the L1 of the hub, which multicasts it.
#pragma once

// Address of the `pages` pages of the tensor at `addr`. They are read to `scratch` first unless the
// tensor already lies on the hub.
template <uint32_t PAGE, typename Args>
FORCE_INLINE uint32_t local_input(const Args& args, uint32_t addr, uint32_t scratch, uint32_t pages) {
#ifdef X_ON_HUB
    return addr;
#else
    const auto s = TensorAccessor(args, addr, PAGE);
    for (uint32_t i = 0; i < pages; ++i) {
        noc_async_read(s.get_noc_addr(i), scratch + i * PAGE, PAGE);
    }
    noc_async_read_barrier();
    return scratch;
#endif
}
