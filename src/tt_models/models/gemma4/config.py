"""Gemma 4 weight precisions."""

from dataclasses import dataclass

import ttnn


@dataclass
class Precision:
    """Select the weight formats used by the model."""

    attention: ttnn.DataType = ttnn.bfloat8_b
    mlp: ttnn.DataType = ttnn.bfloat8_b
    experts: ttnn.DataType = ttnn.bfloat4_b
    lm_head: ttnn.DataType = ttnn.bfloat8_b
    kv_cache: ttnn.DataType = ttnn.bfloat8_b
    expert_fidelity: str = "LoFi"  # compute fidelity of the expert matmuls

    def __post_init__(self):
        # The expert matmuls accumulate in fp32 (see common.HIFI3).
        if self.expert_fidelity not in ("LoFi", "HiFi2", "HiFi3"):
            raise ValueError(
                f"expert_fidelity {self.expert_fidelity} is not LoFi, HiFi2 or HiFi3"
            )

    @classmethod
    def parse(cls, spec: str) -> "Precision":
        """From "experts=bfp4,expert_fidelity=HiFi2"-style overrides."""
        names = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
        kwargs = {}
        for item in filter(None, spec.split(",")):
            key, value = item.split("=")
            kwargs[key] = value if key.endswith("fidelity") else names[value]
        return cls(**kwargs)

    def tag(self) -> str:
        """Return the cache tag for these precision settings."""
        names = {ttnn.bfloat16: "bf16", ttnn.bfloat8_b: "bfp8", ttnn.bfloat4_b: "bfp4"}
        return "-".join(
            names[d] for d in (self.attention, self.mlp, self.experts, self.lm_head)
        )
