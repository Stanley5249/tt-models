# Run Inkling text logits with TT experts

The [hybrid decoder](../../src/tt_models/models/inkling2/hybrid_decoder.py) runs the Transformers Inkling 2 Mini text loop. It replaces each layer's experts with the TTNN compacted routed program and its fused activation. The CPU still owns attention, short convolution, loop controllers, routing, cache and the output head. Both phases use the TT prefill kernel. For one-token decode the bridge pads to a 32-row tile, so this is not a fast decoder.

## Reproduce

Use the Python 3.12 environment locked in this repository with Transformers 5.25.1, TTNN 0.83.0+conda.2 and the matching TTSim 1.16.0+conda.1. Set `TT_METAL_SIMULATOR` to the single-chip Wormhole library and put the matching Wormhole `soc_descriptor.yaml` beside it. The test initializes its own small model and downloads no weights.

```sh
TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1 \
  pixi run pytest -q -m device tests/test_inkling2_decoder.py --log-cli-level=INFO
```

The test uses six layers with local and full attention, three passes through two middle layers, hidden width 128, four experts with top-2 routing and a 128-token vocabulary. A six-token prefill and four teacher-forced next-token calls exercise 50 TT expert calls. The final CPU cache has ten visit slots and ten tokens.

| Phase | Max absolute logit difference | Mean KL divergence | Top-1 matches |
| --- | ---: | ---: | ---: |
| Prefill | 0.001380 | 1.8e-7 | 6/6 |
| Decode step 1 | 0.000750 | 1.3e-7 | 1/1 |
| Decode step 2 | 0.000882 | 2.1e-7 | 1/1 |
| Decode step 3 | 0.001252 | 4.6e-7 | 1/1 |
| Decode step 4 | 0.000678 | 1.2e-7 | 1/1 |

The reference is the same seeded model in Transformers without the TT bridge. TT casts the expert inputs and weights to BF16. The comparison checks wiring and cache continuation. It does not validate the published checkpoint or a different packing choice. No vLLM or Pi session ran.

The next step is to wire the unpadded decode expert path and move attention and recurrent state onto TT. The dual-chip decode program also needs a working Fabric exchange. The stock NoC coordinates probe passes with Fabric off on both tested simulator pairs, then times out on Ethernet I/O with `FABRIC_1D` enabled. Validate the stock exchange on N300d before timing a full decoder there.
