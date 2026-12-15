# Inkling 2 Mini decode budget

The target is at least 120 tok/s for a single request after prefill and 100 tok/s for a live Pi coding task. Neither rate has been measured. The expert loader and host tests do not run a full decoder.

## Reproduce

From the repository root, fetch the configuration and the first 512 KiB of the [5703cc2 checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c). The range covers the safetensors header. The script does not load the weights.

```sh
out=$(mktemp -d)
base=https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c
curl -fLsS "$base/config.json" -o "$out/config.json"
curl -fLsS --range 0-524287 --max-filesize 524288 \
    "$base/model-00001-of-00001.safetensors" -o "$out/head.bin"
pixi run python scripts/bench/inkling_decode_budget.py "$out/config.json" "$out/head.bin"
pixi run python scripts/bench/inkling_decode_budget.py "$out/config.json" "$out/head.bin" --context 32768
```

The calculation includes 48 layer visits, 44 with BFP4 experts and four with BFP8 experts.

## Traffic per chip, batch 1

| Context | Dense and head | GB per generated token | GB/s at 120 tok/s | Transfer-only time at 288 GB/s |
| --- | --- | ---: | ---: | ---: |
| 4K | BF16 | 3.04 | 365 | 10.55 ms |
| 4K | BFP8 | 2.22 | 266 | 7.70 ms |
| 32K | BF16 | 3.51 | 421 | 12.18 ms |
| 32K | BFP8 | 2.69 | 322 | 9.33 ms |

The [N300d board spec](https://docs.tenstorrent.com/aibs/wormhole/specifications.html) quotes 576 GB/s across both chips. The table assumes 288 GB/s per chip with a balanced split, one read of each resident weight per visit, separate KV per visit, and BF16 KV. The routed experts take 0.924 GB per chip per decode step regardless of the dense precision. The 12 loop layers share weights in DRAM but run three times. The estimate does not assume those weights stay on chip between passes. It excludes activation spills, dispatch, synchronization and fabric transfers. It is a traffic model for this implementation, not a universal bound or a simulator timing. Routing skew, weight reuse and KV layout can change it.

The [Qwen4 routed-expert profile](2026-12-08-qwen4-batched-decode.md) measured about 196 GB/s per chip for a particular kernel at 16 distinct rows. If that were also the effective rate for all the traffic here, the BFP8 case would spend 11.31 ms at 4K and 13.71 ms at 32K on transfers alone, against an 8.33 ms token budget. It is a sensitivity check, not a prediction.

## What to implement and measure

1. Implement the text decoder without MTP first. Check teacher-forced logits and top-1 checkpoints across the three loops. Compare original dequantized weights to the proposed packing. The earlier layer-6 expert probe lost 18.78% relative L2 at BFP4 and 1.29% at BFP8 on 32 seeded inputs. That is one expert, not a model quality result. Do not reduce top-k or skip passes to hit the rate.
2. On the N300d, run batch 1 with fixed prompts at 4K and 32K. After compile/warm-up, record 256 decode tokens with the same sampling policy. Record median and p95 step time, per-chip peak DRAM, routed expert bytes, attention/KV cost, CCL and host gaps. Trace dispatch separately from eager. Keep traced logits or token parity and ensure the two chips are not reported as one pooled 24 GiB allocator.
3. Try the checkpoint's MTP only against that baseline. Record accepted tokens and routing overlap across verifier rows. At three emitted tokens per verifier step, all work must fit in 25 ms for 120 tok/s. Neither three emitted tokens nor useful overlap has been measured for Inkling. In a four-row verifier, identical selections could read one set of experts; disjoint selections could read up to four. Do not time four copies of the same token and call it real coding traffic.
4. Reuse the [live Pi tasks](2026-12-09-qwen4-agentic-serving.md): fix a bug, add a feature and explain code. Time from Pi start to completion, include prefill and tools, sum emitted tokens once per request and check the task result. Report completion time and output token count too, because models can tokenize differently or take different numbers of turns. Replay is diagnostic, not the live acceptance test. At 120 decode tok/s the 100 overall target leaves only 1.67 ms per output token for everything outside decode.
