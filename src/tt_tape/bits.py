"""Compare tensors by their bits."""

import torch


def bits(x: torch.Tensor) -> torch.Tensor:
    """The raw bits of a tensor as integers, so that equal NaNs compare equal."""
    by_size = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return x.view(by_size[x.element_size()]) if x.is_floating_point() else x
