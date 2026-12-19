"""What vLLM's frontend needs to know about Inkling 2 Mini, for an installation without CUDA.

vLLM looks up the class of an architecture to learn what the model supports. Its own classes for Inkling 2 import
CUDA kernels and fail on other hosts. These stand-ins declare the text interface and nothing else. The backend
never builds them, because it runs the class of the `vllm_tenstorrent.models` entry point.
"""

from typing import ClassVar, override

import torch
from torch import nn


class _TextModel(nn.Module):
    """The methods by which vLLM recognizes a text generation model."""

    def __init__(self, *, vllm_config: object, prefix: str = "") -> None:
        raise NotImplementedError("vllm-tenstorrent runs this architecture")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Part of vLLM's interface."""
        raise NotImplementedError

    @override
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Part of vLLM's interface."""
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Part of vLLM's interface."""
        raise NotImplementedError


class Inkling2LoopForConditionalGeneration(_TextModel):
    """The target."""


class Inkling2DSparkModel(_TextModel):
    """The drafter in its checkpoint."""

    has_own_embed_tokens: ClassVar[bool] = False


def register() -> None:
    """Replace vLLM's classes. Runs as a `vllm.general_plugins` entry point in every process."""
    from vllm.model_executor.models.registry import ModelRegistry

    for name in ("Inkling2LoopForConditionalGeneration", "Inkling2DSparkModel"):
        ModelRegistry.register_model(name, f"{__name__}:{name}")
