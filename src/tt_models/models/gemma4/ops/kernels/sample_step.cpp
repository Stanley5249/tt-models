// Sampling core: draws one user's token from the chips' sorted (key, token) pairs and sends it to the first core,
// which advances the positions (see finish_step.cpp for a step without sampling).
//
// The distribution is the one of a host sampler: softmax of the soft-capped logits over the temperature, cut to the
// top_k largest, then to the fewest of those that reach top_p. A temperature of 0 takes the largest. The random
// number depends on the user's seed and position only.
#include "api/dataflow/dataflow_api.h"
#include "exp_neg.hpp"
#include "sample_lists.hpp"

constexpr uint32_t CHIPS = get_compile_time_arg_val(0);
constexpr uint32_t BATCH = get_compile_time_arg_val(1);
constexpr uint32_t TOP = get_compile_time_arg_val(2);
constexpr uint32_t CAP_BITS = get_compile_time_arg_val(3);
constexpr uint32_t ROOT_X = get_compile_time_arg_val(4);
constexpr uint32_t ROOT_Y = get_compile_time_arg_val(5);
constexpr auto l_args = TensorAccessorArgs<6>();
constexpr auto m_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
constexpr auto p_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto r_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
constexpr uint32_t PARAMS = 8;  // words per user: 1 / temperature, top_k, top_p, seed (2 words)
constexpr uint32_t SEM_DONE = 0;
constexpr uint32_t LIST = TOP * sizeof(Pair);

FORCE_INLINE float to_float(uint32_t bits) {
    FU32 v;
    v.u = bits;
    return v.f;
}

// mixes the seed and the position (the 64-bit finalizer of MurmurHash3)
FORCE_INLINE uint32_t random_bits(uint32_t lo, uint32_t hi, uint32_t position) {
    uint64_t h = (uint64_t(hi) << 32 | lo) + (uint64_t(position) + 1) * 0x9E3779B97F4A7C15ull;
    h = (h ^ (h >> 33)) * 0xFF51AFD7ED558CCDull;
    h = (h ^ (h >> 33)) * 0xC4CEB9FE1A85EC53ull;
    return uint32_t((h ^ (h >> 33)) >> 32);
}

// CAP * tanh(x / CAP)
FORCE_INLINE float soft_cap(float x) {
    const float cap = to_float(CAP_BITS);
    const bool negative = x < 0.0f;
    const float e = exp_neg((negative ? -x : x) * (2.0f / cap));
    const float y = cap * ((1.0f - e) / (1.0f + e));
    return negative ? -y : y;
}

void kernel_main() {
    const uint32_t user = get_arg_val<uint32_t>(5);
    constexpr uint32_t bytes = 4 * BATCH;
    const auto s_l = TensorAccessor(l_args, get_arg_val<uint32_t>(0), BATCH * LIST);
    const auto s_m = TensorAccessor(m_args, get_arg_val<uint32_t>(1), 4 * PARAMS);
    const auto s_p = TensorAccessor(p_args, get_arg_val<uint32_t>(3), bytes);
    const uint32_t base = get_write_ptr(0);
    const uint32_t a_par = base + CHIPS * LIST, a_pos = a_par + 64, a_tok = a_pos + 128;
    for (uint32_t c = 0; c < CHIPS; ++c) {
        noc_async_read(s_l.get_noc_addr(c) + user * LIST, base + c * LIST, LIST);
    }
    noc_async_read(s_m.get_noc_addr(user), a_par, 4 * PARAMS);
    noc_async_read(s_p.get_noc_addr(0), a_pos, bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* par = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_par);
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a_pos);
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_tok);

    // merge the chips' lists
    const float scale = to_float(par[0]);
    const uint32_t k = scale > 0.0f ? par[1] : 1;
    uint32_t at[CHIPS] = {};
    uint32_t token[TOP];
    float weight[TOP];
    float top = 0.0f, sum = 0.0f;
    for (uint32_t s = 0; s < k; ++s) {
        uint32_t best = 0;
        int32_t key = LOWEST;
        uint32_t id = 0xFFFFFFFFu;
        for (uint32_t c = 0; c < CHIPS; ++c) {
            if (at[c] < TOP) {
                volatile tt_l1_ptr Pair* p = reinterpret_cast<volatile tt_l1_ptr Pair*>(base + c * LIST) + at[c];
                if (before(p->key, p->token, key, id)) {
                    key = p->key;
                    id = p->token;
                    best = c;
                }
            }
        }
        ++at[best];
        token[s] = id;
        if (k > 1) {
            const float capped = soft_cap(to_float(fbits(key)));
            if (s == 0) {
                top = capped;
            }
            weight[s] = exp_neg((top - capped) * scale);
            sum += weight[s];
        }
    }
    uint32_t pick = 0;
    if (k > 1) {
        const float limit = to_float(par[2]) * sum;
        uint32_t kept = 0;
        float mass = 0.0f;
        while (kept < k && (kept == 0 || mass < limit)) {
            mass += weight[kept++];
        }
        const uint32_t bits = random_bits(par[3], par[4], uint32_t(pos[user]));
        const float target = mass * (float(bits >> 8) * (1.0f / 16777216.0f));
        float run = weight[0];
        while (pick + 1 < kept && run <= target) {
            run += weight[++pick];
        }
    }
    if (user != 0) {
        tok[user] = token[pick];
        noc_async_write(a_tok + 4 * user, get_noc_addr(ROOT_X, ROOT_Y, a_tok + 4 * user), 4);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(ROOT_X, ROOT_Y, get_semaphore(SEM_DONE)), 1);
        noc_async_atomic_barrier();
        return;
    }
    tok[0] = token[pick];
    const auto s_t = TensorAccessor(t_args, get_arg_val<uint32_t>(2), bytes);
    const auto s_r = TensorAccessor(r_args, get_arg_val<uint32_t>(4), bytes);
    const uint32_t a_rope = a_tok + 128;
    noc_async_read(s_r.get_noc_addr(0), a_rope, bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_DONE));
    noc_semaphore_wait(done, BATCH - 1);
    noc_semaphore_set(done, 0);
    volatile tt_l1_ptr uint32_t* rope = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_rope);
    for (uint32_t b = 0; b < BATCH; ++b) {
        if (pos[b] >= 0) {  // inactive rows keep position -1 and rope row 0
            pos[b] = pos[b] + 1;
            rope[b] = rope[b] + 1;
        }
    }
    noc_async_write(a_tok, s_t.get_noc_addr(0), bytes);
    noc_async_write(a_pos, s_p.get_noc_addr(0), bytes);
    noc_async_write(a_rope, s_r.get_noc_addr(0), bytes);
    noc_async_write_barrier();
}
