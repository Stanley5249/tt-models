"""Bridge the host prefill cache and the Wormhole GDN decode state."""

from typing import TYPE_CHECKING

import torch
import ttnn
from transformers.cache_utils import LinearAttentionLayer

from tt_models.models.qwen4.device_block import DeviceBlock

if TYPE_CHECKING:
    from tt_models.models.qwen4.device_gdn import GDNState


class DeviceGDNCache(LinearAttentionLayer):
    """Keep the device state for decode and the first state for draft rejection."""

    def __init__(self):
        super().__init__(number_of_states=1)
        self.device_state: GDNState | None = None
        self.accepted_state: GDNState | None = None

    def crop(self, tokens_to_remove: int) -> None:
        if self.device_state is None:
            super().crop(tokens_to_remove)
            return
        if tokens_to_remove != 0:
            if tokens_to_remove != -1 or self.accepted_state is None:
                raise ValueError("GDN verification can reject only its last token")
            self.device_state = self.accepted_state
            self.cumulative_length_linear.sub_(1)
        self.accepted_state = None

    def reset(self) -> None:
        super().reset()
        self.device_state = self.accepted_state = None


class ResidentGDNBlock(torch.nn.Module):
    """Run host prefill and keep residuals on-device between consecutive GDN blocks."""

    def __init__(
        self, host, device: DeviceBlock, index: int, *, run_end: bool, next_qsa=False
    ):
        super().__init__()
        self.host = host
        self.accelerator = device
        self.index = index
        self.run_end = run_end
        self.next_qsa = next_qsa

    def forward(
        self, x, *args, cache=None, device_decode=False, qsa_step=None, **kwargs
    ):
        state = cache.layers[self.index] if cache is not None else None
        if not isinstance(state, DeviceGDNCache):
            return self.host(x, *args, cache=cache, **kwargs)

        if device_decode:
            return self._decode(
                x, state, self.run_end or (self.next_qsa and qsa_step is None)
            )

        if state.device_state is not None:
            history, recurrent = self.accelerator.gdn.export_state(state.device_state)
            state.conv_states[0] = history
            state.recurrent_states[0] = recurrent
            state.is_conv_states_initialized[0] = True
            state.is_recurrent_states_initialized[0] = True
            state.device_state = state.accepted_state = None
        return self.host(x, *args, cache=cache, **kwargs)

    def _decode(self, x, state: DeviceGDNCache, run_end: bool):
        device = self.accelerator
        if state.device_state is None:
            history = state.conv_states[0]
            recurrent = state.recurrent_states[0]
            if history is None or recurrent is None:
                raise ValueError("GDN decode requires a prefetched host state")
            state.device_state = device.gdn.import_state(history, recurrent)
            state.conv_states[0] = state.recurrent_states[0] = None
            state.is_conv_states_initialized[0] = False
            state.is_recurrent_states_initialized[0] = False

        activation = x if isinstance(x, ttnn.Tensor) else device.upload(x)
        output, state.accepted_state, state.device_state = device(
            activation, state.device_state
        )
        state.cumulative_length_linear.add_(activation.shape[2])
        return device.download(output) if run_end else output
