# Gemma 4 checkpoint comparison on the N300d

We kept Google's original BF16 checkpoint. Q4_0 QAT differs from the original by KL 1.387 before TTNN packs any weights. A comparison against the original therefore measures both the choice of checkpoint and the effect of packing.

At similar speed and DRAM use, mean KL to the original FP32 reference was 0.765 for Google BF16, 1.377 for Xylolabs GPTQ and 1.417 for Q4_0 QAT. Three sampling seeds on 20 GPQA questions did not separate the checkpoints.

The [earlier Xylolabs test](2026-12-05-xylolabs-bfp4.md) used a QAT-derived export before the accuracy protocol changed. This test used an export derived from Google's original BF16 weights.

## Which checkpoints we compared

All checkpoint files came from the default Hugging Face cache. The two Google snapshots each contain 51.61 GB of weight shards and the Xylolabs snapshot contains 53.09 GB. The revision pins below identify the exact snapshots.

| Label | Checkpoint | Revision |
| --- | --- | --- |
| Q4_0 QAT | [Google Q4_0 QAT, unquantized export](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized/tree/f1e06dc520982d9b9edd76859fdb7ab209449949) | f1e06d |
| Google BF16 | [Google original instruction-tuned BF16](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) | 4d7ae4 |
| Xylolabs GPTQ | [Xylolabs non-QAT export, `bfp4/`](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-Tenstorrent-Tensix/tree/f368fbdf2493a423fa6d99a2a8a4bc38963bc118/bfp4) | f368fb |

Xylolabs names Google's original instruction-tuned checkpoint as its source. The two non-QAT snapshots have byte-identical model configurations. The tied embedding, final norm, and three norm or router tensors per layer also match bit for bit. The export's [manifest](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-Tenstorrent-Tensix/blob/f368fbdf2493a423fa6d99a2a8a4bc38963bc118/bfp4/quant4.json) specifies GPTQ with exponent search for attention, shared MLP and routed-expert projections. The safetensors store the resulting BFP4-grid values as BF16. The intended TTNN pack transposes each projection to `[in, out]`, then tilizes it with groups of 16 adjacent output values sharing an exponent.

The publisher's [packing script](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-Tenstorrent-Tensix/blob/f368fbdf2493a423fa6d99a2a8a4bc38963bc118/bfp4/pack_tensix.py) round-tripped all 205 matched attention and MLP projections through device DRAM with zero changes. The project's `bfp_grid.py` checked 295 tensors in the backend's prefill and decode layouts and found zero off-grid tensors. This covered the routed experts, whose keys lack the publisher's required `.weight` suffix. The backend's tile-aligned layout preserves each exponent block. TTNN can store those same BFP4-grid values in BFP8 for attention and the shared MLP. The publisher folds each expert's router scale into its down projection before quantizing and writes the corresponding scale as 1.0.

## Reproducing the runs

N300d, Wormhole TP=2, tt-models inference on the old plugin backend of f6af3a, with the beginning-of-sequence fix from a53934. The original-reference pass uses the precomputed reference selector from 44609c. The runtime uses TTNN 0.82.0+conda.1 and vLLM 0.32.0. All runs use the existing expert BFP4 and attention, shared MLP, output head and KV BFP8 settings, plus the default BF16 tensors and LoFi expert matmuls.

- Teacher-forced evaluation uses batch 1 with tracing, 128 prompt tokens, 128 decode positions at each offset (0, 1024, 2048, 3072), and perturbation seeds 0–2. Every window begins with a beginning-of-sequence token. All three checkpoints use the same four logit files, computed with FP32 arithmetic from Google's original non-QAT BF16 snapshot. Divergence is KL(reference || candidate). The input tokens come from the corrected comparison's existing README windows and tokenizer for all runs.
- GPQA Diamond uses IDs 0–19 at the pinned dataset revision used by `gpqa_eval.py`. Every server uses the pinned QAT tokenizer and chat template, temperature 1, top-p 0.95, top-k 20, seed 42, thinking off, and a 32,768-token cap. Scoring is exact match.
- Serving timing uses the original `bench_tis.py` greedy workloads with nominal 128 input and 128 output tokens, at concurrency 1 and 4. The first run of each point warms up the server. The next three use seeds 0–2. The chat template brings the mean input length to 144 tokens. All three checkpoints use the same CPU governor (`powersave`).
- DRAM is TTNN allocator usage per chip. The standalone memory run holds weights, KV for 16 users at 4,096 tokens, and decode traces through batch 16. It samples at stage boundaries and after a 4,096-token prefill.

```sh
pixi run python scripts/accuracy/compare.py --model "$snapshot" --trace \
    --decode-steps 128 --offsets 0 1024 2048 3072 --perturb "$seed" \
    --ref-suffix=-original-4d7ae4-fp32 --out "$file"
pixi run python scripts/profile/memory_report.py --model "$snapshot" \
    --users 16 --context 4096 --prefill 4096
GEMMA4_MODEL="$snapshot" just serve-gemma4 --tokenizer "$qat_snapshot"
pixi run --script scripts/accuracy/gpqa_eval.py -- --count 20 --out "$out"
pixi run python scripts/serve/bench_tis.py "$label" c1-128-128-n8 c4-128-128-n16
```

To regenerate the four logit files, use the [experiment reference script](2026-12-05-gemma4-weight-sources/source-reference.sh) with the original checkpoint snapshot as its argument. It runs the existing layer-streaming `Reference` in FP32 over the corrected evaluation's input windows. The reference hashes are recorded with the data.

## Accuracy

The teacher-forced scores average 1,536 decode positions per checkpoint (four windows × 128 steps × three perturbation seeds). Prefill rows are in the raw data. GPQA uses the first 20 questions with sampling seeds 42, 0 and 1. The choice shuffle stays at seed 42.

| Checkpoint | KL to original FP32 ↓ | Top-1 agreement ↑ | GPQA seed 42 | Seed 0 | Seed 1 | GPQA total |
| --- | --: | --: | --: | --: | --: | --: |
| Q4_0 QAT | 1.417 | 61.9% | 13 | 16 | 12 | 41/60 |
| Google BF16 | 0.765 | 77.9% | 15 | 17 | 14 | 46/60 |
| Xylolabs GPTQ | 1.377 | 68.0% | 15 | 15 | 14 | 44/60 |

Google BF16 has the lowest KL in every window and at each matched seed. Its mean KL is 44% lower than Xylolabs GPTQ. The result applies to the whole published GPTQ export, including its BFP4-grid attention and shared MLP.

The sampling seed alone moves a checkpoint's GPQA score by up to four questions. Per question, Google BF16 and Q4_0 QAT differ on five of the 20, and Google BF16 scores higher on four of them. One Q4_0 QAT run reached the 32,768-token cap. The first-20 sample cannot separate the three checkpoints.

## How much the parent checkpoints differed

KL to the original FP32 reference mixes the difference between the checkpoints themselves with the quantization loss. The parent of Google BF16 and Xylolabs GPTQ is the original checkpoint. The parent of Q4_0 QAT is its own unquantized export. All runs below use the same four windows and the unperturbed seed. "BFP weights" runs the parent's layers on CPU in FP32 with the projection weights read back from the device, so it isolates the weight quantization from TT arithmetic.

| Checkpoint | Parent vs original, FP32 | BF16 arithmetic vs parent | BFP weights vs parent | TT vs parent | TT vs original |
| --- | --: | --: | --: | --: | --: |
| Q4_0 QAT | 1.387 | 0.053 | 0.145 | 0.144 | 1.417 |
| Google BF16 | 0 | 0.297 | 0.738 | 0.779 | 0.765 |

The [Torch emulation](2026-12-05-gemma4-weight-sources/kl-decomposition.json) gave KL 0.157 for QAT and 0.716 for the original (`bfp-projections`). The table uses weights read back from the device.

The two parents agree on the top token at only 64.1% of positions. For Q4_0 QAT, the weight packing alone accounts for its whole TT loss (0.145 against 0.144), and BF16 arithmetic costs 0.053. The original checkpoint is about five times as sensitive to both. Its expert BFP4 packing alone gives 0.729, and the BFP8 attention and shared MLP alone give 0.323. The relative error of the packed expert weights is similar (0.116 for the original and 0.101 for Q4_0 QAT), so the difference lies in how the model responds to the error, not in the error's size. The last column for Google BF16 is the three-seed mean, and the others are the unperturbed seed.

The audit also checked the evaluation. Recomputing KL in FP64 changed per-row values by at most 0.0024 (fix 758ae2). Shifting the reference by one token raised KL above 11 in every window. The original FP32 reference regenerated bit for bit.

## Serving and DRAM

Values are means of the three measured repeats. Time to first token (TTFT) includes prefill. Time per output token (TPOT) excludes the first token. Throughput counts output tokens across all requests.

| Checkpoint    | Concurrency | TTFT (ms) | TPOT (ms) | Output tok/s |
| ------------- | ----------: | --------: | --------: | -----------: |
| Q4_0 QAT      |           1 |     121.1 |      9.78 |         93.9 |
| Google BF16   |           1 |     119.1 |      9.78 |         94.0 |
| Xylolabs GPTQ |           1 |     119.0 |      9.78 |         94.0 |
| Q4_0 QAT      |           4 |     233.8 |     14.86 |        241.3 |
| Google BF16   |           4 |     232.6 |     14.79 |        242.4 |
| Xylolabs GPTQ |           4 |     229.2 |     14.70 |        244.2 |

All timing requests succeeded. The three checkpoints differ by at most 1.2% in mean output throughput at concurrency 4. All three used 9.08 GiB per chip for weights, 11.13 GiB after KV allocation, and 11.17 GiB after trace capture and prefill, out of 11.87 GiB. The serving runs each reported 3,101 KV blocks.

The [earlier precision study](2026-12-05-gemma4-accuracy-protocol.md) used QAT. This comparison measured the cost of packing the original checkpoint but left open whether a different mix of expert and dense precisions would improve accuracy within the same memory and latency limits.

## Data

The data contains KL and top-1 agreement by position, per-question GPQA scores for every seed, the KL decomposition, per-repeat serving and memory measurements, reference hashes, and the packing and grid checks. GPQA records contain scores and token counts. `gpqa-seeds.sh` serves one checkpoint and runs GPQA for each sampling seed. The decomposition compared FP32 references, BF16 arithmetic and a CPU model loaded with weights read back from the device. [Experiment data](2026-12-05-gemma4-weight-sources/)
