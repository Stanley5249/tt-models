"""Qwen4 Gated DeltaNet recurrence on a head-sharded N300 mesh."""

import ttnn

from tt_models.models.gemma4.common import HIFI3


def _normalized_heads(x: ttnn.Tensor, norm_weight) -> ttnn.Tensor:
    x = ttnn.typecast(x, ttnn.float32)
    if norm_weight is not None:
        # RMSNorm with a 1/sqrt(D) weight and eps/D is L2 normalization.
        return ttnn.rms_norm(
            x,
            weight=norm_weight,
            epsilon=1e-6 / x.shape[-1],
            compute_kernel_config=HIFI3,
        )
    norm_squared = ttnn.sum(ttnn.square(x), dim=-1, keepdim=True)
    return x * ttnn.rsqrt(norm_squared + 1e-6)


def recurrent_step(
    query, key, value, log_decay, beta, state, *, norm_weight=None, per_token=False
):
    """Advance token-major [batch, step, heads, dim] inputs and return new FP32 state."""
    output, next_state = ttnn.transformer.fused_recurrent_gated_delta_rule(
        _normalized_heads(query, norm_weight),
        _normalized_heads(key, norm_weight),
        ttnn.typecast(value, ttnn.float32),
        ttnn.typecast(log_decay, ttnn.float32),
        ttnn.typecast(beta, ttnn.float32),
        scale=key.shape[-1] ** -0.5,
        initial_state=state,
        output_final_state=True,
        output_per_token_state=per_token,
    )
    return ttnn.typecast(output, value.dtype), next_state


def gdn_step(query, key, value, log_decay, beta, state):
    """Advance head-major [batch, heads, 1, dim] inputs and retain the state for rollback."""
    q, k, v = (ttnn.transpose(tensor, 1, 2) for tensor in (query, key, value))
    gate_shape = [value.shape[0], 1, value.shape[1]]
    output, next_state = recurrent_step(
        q,
        k,
        v,
        ttnn.reshape(log_decay, gate_shape),
        ttnn.reshape(beta, gate_shape),
        state,
    )
    return ttnn.transpose(output, 1, 2), next_state
