"""One Qwen4 Gated DeltaNet recurrent step on a head-sharded N300 mesh."""

import ttnn


def _normalized_heads(x: ttnn.Tensor) -> ttnn.Tensor:
    x = ttnn.typecast(x, ttnn.float32)
    norm_squared = ttnn.sum(ttnn.square(x), dim=-1, keepdim=True)
    return x * ttnn.rsqrt(norm_squared + 1e-6)


def gdn_step(query, key, value, log_decay, beta, state):
    """Advance the local recurrent heads, returning (attention output, next state).

    Post-convolution Q/K/V have shape [batch, heads, 1, dim] per chip.
    log_decay and the sigmoid gate beta are [batch, value_heads, 1, 1].
    The previous FP32 state [batch, value_heads, key_dim, value_dim] remains
    available to restart from an accepted speculative prefix.
    """
    key_dim = key.shape[-1]
    # The native recurrence consumes [batch, token, head, dim] and owns a new
    # final-state allocation, so callers can retain the input for rollback.
    q = ttnn.transpose(_normalized_heads(query), 1, 2)
    k = ttnn.transpose(_normalized_heads(key), 1, 2)
    v = ttnn.transpose(ttnn.typecast(value, ttnn.float32), 1, 2)
    gate_shape = [value.shape[0], 1, value.shape[1]]
    g = ttnn.reshape(ttnn.typecast(log_decay, ttnn.float32), gate_shape)
    b = ttnn.reshape(ttnn.typecast(beta, ttnn.float32), gate_shape)
    output, next_state = ttnn.transformer.fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        g,
        b,
        scale=key_dim**-0.5,
        initial_state=state,
        output_final_state=True,
    )
    return ttnn.typecast(ttnn.transpose(output, 1, 2), value.dtype), next_state
