# Run the first Inkling block with real weights

For token ID 42, the original Inkling 2 Mini router chose eight experts. The [checkpoint probe](../../scripts/bench/inkling_checkpoint_layer.py) loads their weights and the first decoder block at [5703cc2](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c). Transformers 5.25.1 runs attention, both short convolutions, and the router on CPU. The eight experts run through the TT routed kernel on single-chip Wormhole TTSim in two 576-channel partitions, summed on the host. The CPU reference uses the same source tensors and the native NVFP4 dequantizer.

| Repacking | Expert output relative L2 | Finished block relative L2 | Max absolute hidden error |
| --- | ---: | ---: | ---: |
| BFP8 | 0.4729% | 0.3512% | 0.04798 |
| BFP4 | 6.6678% | 4.4934% | 0.30064 |

BFP4 missed this probe's 4% block smoke limit. This is one token in one layer. Use a real-checkpoint logit comparison before choosing the expert precision for the whole model.

## Token attention on TT

The same probe's `--tt-attention` mode also runs token SDPA on TT. A zero-valued KV slot puts the input-dependent sink into the same softmax as the normal keys. Transformers still supplies the projections, relative bias, and cache.

The router chose the same eight experts at both precisions.

| Repacking | Expert output relative L2 | Finished block relative L2 | Max absolute hidden error |
| --- | ---: | ---: | ---: |
| BFP8 | 0.4542% | 0.3231% | 0.02856 |
| BFP4 | 6.6449% | 4.4803% | 0.29879 |

BFP4 still missed the 4% smoke limit.

In the separate small-decoder test, both 6- and 34-token prefill cases followed by four cached steps matched the CPU top token in all 50 comparisons. The worst absolute logit error was 0.003991, with mean KL at or below 0.00000047 per check. The fixture uses random model weights, so these figures do not measure checkpoint quality.

## Reproduce

Use the stable TTNN 0.83.0+conda.2 / TTSim 1.16.0+conda.1 pair and the single-chip Wormhole descriptor beside the simulator library. Run from the repository root with the pinned Pixi environment:

```sh
scratch=$(mktemp -d)
TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1 \
  pixi run python scripts/bench/inkling_checkpoint_layer.py "$scratch"
TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1 \
  pixi run python scripts/bench/inkling_checkpoint_layer.py "$scratch" --weight-dtype bfloat4_b
```

Add `--tt-attention` to either command to run token SDPA on TT as well. Run `pixi run pytest -m device tests/test_inkling2_decoder.py` with the same simulator to check the small decoder.

The first run reads about 91 MB with HTTP Range and checks the exact payload hashes for both stages. It does not download the 19.53 GB checkpoint. The next run reuses the local ranges. The script refuses to run without a simulator and returns a failure if the block smoke limit is exceeded.

This probe produces a block hidden state, not model logits. The upstream vLLM pin already includes Inkling's tool and reasoning parsers, but there is no Inkling Tenstorrent model entry point or worker implementation. Pi needs a complete text decoder behind that entry point. The dual-chip Fabric issue remains separate: both checked simulator pairs time out on the stock coordinate probe after enabling Fabric. On an idle N300d, `pixi run pytest -m device "tests/test_pair_reduce.py::test_pair_reduce[64-512]"` checks the coordinate probe and the exchange in one run. No Pi session or N300d throughput was measured.
