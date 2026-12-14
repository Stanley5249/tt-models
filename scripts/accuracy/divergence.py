"""Teacher-forced accuracy metrics shared by the device checks and the suite."""

import torch


def row_kl(ref: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """KL(ref || logits) in nats per row. Peaked logits lose precision in FP32."""
    p = ref.double().log_softmax(-1)
    q = logits.double().log_softmax(-1)
    return (p.exp() * (p - q)).sum(-1)
