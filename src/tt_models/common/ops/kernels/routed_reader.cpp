// Compacted experts, reader: builds the job list from the routing table and streams the weights of this
// core's jobs. A job is one expert with up to 64 of its tokens. Cores take the next job from a shared
// counter, the larger jobs first, because cores far from the DRAM banks get their weights later.
#include "api/dataflow/dataflow_api.h"
#include "routed_common.hpp"

constexpr auto r_args = TensorAccessorArgs<NEXT_CT>();

// Weight reads with up to DEPTH of them in flight, published in order.
struct WeightReads {
    static constexpr uint32_t DEPTH = 3;
    struct Read {
        uint32_t cb, tiles, trid;
    };
    Read queue[DEPTH];
    uint32_t head = 0, n = 0, next_trid = 1;
    uint32_t pending[2] = {0, 0};  // tiles in flight to CB_GU and CB_D

    static uint32_t which(uint32_t cb) { return cb == CB_GU ? 0 : 1; }

    void retire() {
        const Read& r = queue[head];
        noc_async_read_barrier_with_trid(r.trid);
        cb_push_back(r.cb, r.tiles);
        pending[which(r.cb)] -= r.tiles;
        head = (head + 1) % DEPTH;
        --n;
    }
    void retire_all() {
        while (n > 0) {
            retire();
        }
        noc_async_read_set_trid(0);
    }
    void issue(uint32_t cb, uint32_t tiles, uint32_t bytes, uint64_t src) {
        // room for this read behind the ones in flight; finished reads make the compute kernel free some
        while (n == DEPTH || !cb_pages_reservable_at_back(cb, pending[which(cb)] + tiles)) {
            if (n > 0) {
                retire();
            }
        }
        uint32_t dst = get_write_ptr(cb) + pending[which(cb)] * W_TILE;
        if (dst >= get_local_cb_interface(cb).fifo_limit) {
            dst -= get_local_cb_interface(cb).fifo_size;
        }
        noc_async_read_set_trid(next_trid);
        noc_async_read(src, dst, bytes);
        queue[(head + n) % DEPTH] = {cb, tiles, next_trid};
        ++n;
        pending[which(cb)] += tiles;
        next_trid = next_trid == DEPTH ? 1 : next_trid + 1;
    }
};

void kernel_main() {
    const uint32_t route_addr = get_arg_val<uint32_t>(0);
    const uint32_t gu_addr = get_arg_val<uint32_t>(1);
    const uint32_t d_addr = get_arg_val<uint32_t>(2);
    const uint64_t counter = get_noc_addr(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), get_semaphore(0));
    const uint32_t first_page = get_arg_val<uint32_t>(5);
    const auto s_r = TensorAccessor(r_args, route_addr, ROUTE_PAGE);

    {    cb_reserve_back(CB_JOBS, 1);
    }
    const uint32_t base = get_write_ptr(CB_JOBS);
    for (uint32_t g = 0; g < G; ++g) {
        noc_async_read(s_r.get_noc_addr(first_page + g), base + g * ROUTE_PAGE, ROUTE_PAGE);
    }
    noc_async_read_barrier();
    tt_l1_ptr uint16_t* route = reinterpret_cast<tt_l1_ptr uint16_t*>(base);
    tt_l1_ptr uint32_t* count = reinterpret_cast<tt_l1_ptr uint32_t*>(base + OFF_COUNT);
    tt_l1_ptr Job* jobs = reinterpret_cast<tt_l1_ptr Job*>(base + OFF_JOBS + 32);
    tt_l1_ptr Entry* entries = reinterpret_cast<tt_l1_ptr Entry*>(base + OFF_ENTRIES);
    for (uint32_t e = 0; e < E; ++e) {
        count[e] = 0;
    }
    for (uint32_t t = 0; t < TOKENS; ++t) {
        tt_l1_ptr uint16_t* ids = route + t * 2 * TOP_K;
        for (uint32_t s = 0; s < TOP_K; ++s) {
            ++count[ids[s]];
        }
    }
    // all jobs, those of two tile rows first, and the first entry of every expert (kept in `count`)
    uint32_t n_jobs = 0;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t first = 0;
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t n = count[e];
            for (uint32_t k = 0; k < n; k += JOB_TOKENS) {
                const uint32_t tokens = n - k < JOB_TOKENS ? n - k : JOB_TOKENS;
                if ((tokens > 32) == (pass == 0)) {
                    jobs[n_jobs].expert = e;
                    jobs[n_jobs].tokens = tokens;
                    jobs[n_jobs].first = first + k;
                    ++n_jobs;
                }
            }
            first += n;
        }
    }
    uint32_t sum = 0;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t n = count[e];
        count[e] = sum;
        sum += n;
    }
    for (uint32_t t = 0; t < TOKENS; ++t) {
        tt_l1_ptr uint16_t* ids = route + t * 2 * TOP_K;
        for (uint32_t s = 0; s < TOP_K; ++s) {
            tt_l1_ptr Entry* entry = entries + count[ids[s]]++;
            entry->place = t * 16 + s;
            entry->weight = ids[TOP_K + s];
        }
    }
    cb_push_back(CB_JOBS, 1);

    WeightReads reads;
    while (true) {
        noc_semaphore_inc(counter, 1);  // returns the old value
        noc_async_atomic_barrier();
        const uint32_t j = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_NOC_ATOMIC_RET_VAL_ADDR);
        cb_reserve_back(CB_TODO, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_TODO)) = j < n_jobs ? j : NO_JOB;
        cb_push_back(CB_TODO, 1);
        if (j >= n_jobs) {
            break;
        }
        const uint32_t e = jobs[j].expert, n = jobs[j].tokens;
        tt_l1_ptr Entry* entry = entries + jobs[j].first;
        cb_reserve_back(CB_RW, 2);
        volatile tt_l1_ptr uint32_t* rw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_RW));
        for (uint32_t r = 0; r < JOB_TOKENS; ++r) {  // rows without a token get weight 0
            const uint32_t w = r < n ? entry[r].weight : 0;
            const uint32_t ww = (w << 16) | w;
            volatile tt_l1_ptr uint32_t* p = rw + (r >> 5) * 512 + ((r & 31) >> 4) * 256 + (r & 15) * 8;
            for (uint32_t i = 0; i < 8; ++i) {
                p[i] = ww;
                p[128 + i] = ww;
            }
        }
        cb_push_back(CB_RW, 2);
        cb_reserve_back(CB_CTL, 1);
        volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_CTL));
        ctl[0] = (n + 31) / 32;
        ctl[1] = e;
        cb_push_back(CB_CTL, 1);
        constexpr uint32_t gu_bytes = GU_T * W_TILE, d_bytes = D_T * W_TILE;
        for (uint32_t c = 0; c < I_T; ++c) {
            const uint32_t u = e * I_T + (first_unit(e) + c) % I_T;
            reads.issue(
                CB_GU, GU_T, gu_bytes, get_noc_addr_from_bank_id<true>(u % BANKS, gu_addr + (u / BANKS) * gu_bytes));
        }
        for (uint32_t q = 0; q < BLOCKS; ++q) {
            const uint32_t s = e * STRIDE + (first_block(e) + q) % BLOCKS;
            reads.issue(
                CB_D, D_T, d_bytes, get_noc_addr_from_bank_id<true>(s % BANKS, d_addr + (s / BANKS) * d_bytes));
        }
    }
    reads.retire_all();
    cb_reserve_back(CB_CTL, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_CTL)) = 0;
    cb_push_back(CB_CTL, 1);
}
