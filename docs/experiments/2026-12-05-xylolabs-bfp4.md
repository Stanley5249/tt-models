# Testing the QAT-derived Xylolabs BFP4 checkpoint

[Xylolabs](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-qat-q4_0-unquantized-Tenstorrent-Tensix) publishes Google's QAT checkpoint with GPTQ applied directly to the BFP formats, in its `bfp4-mlp/` folder (formerly the separate `-BFP4-MLP` repo). All 295 tensors stayed on their quantization grid, but the checkpoint did not improve on the [GPQA baseline](2026-12-01-gemma4-accuracy.md) beyond sampling noise. The [later comparison](2026-12-05-gemma4-weight-sources.md) used a different parent checkpoint.

## Checkpoint layout and compatibility

`bfp4-mlp/` at revision 2a871a, made from Google's revision f1e06d. It holds bf16 safetensors with the same tensor names, config and tokenizer as Google's. MLP and routed experts are GPTQ'd onto the bfloat4_b grid in the `[in, out]` layout, where 16 output channels of one input share the largest exponent. Attention is bfloat8_b round to nearest. `router.per_expert_scale` is folded into `experts.down_proj` and stored as 1.0 (`quant4.json`). The LM head, embedding, norms and router stay bf16.

On `feat/gemma4-integration` the per-chip widths (352, 1056, 2816) are tile-aligned, so nothing is padded. The weight layouts move whole 32-column tiles of the `[in, out]` matrix, so every block of 16 reaches the device intact. `scripts/accuracy/bfp_grid.py` applies the decode and prefill layouts to all 30 layers and rounds each tilized block in torch. All 295 tensors stay on their grid ([grid_check.txt](2026-12-05-xylolabs-bfp4/grid_check.txt)), while Google's weights fall off it everywhere. Xylolabs' own `verify_grid.py` skips the experts, because their names have no `.weight` suffix. Values on the BFP4 grid also pack exactly into BFP8, so the default precision, BFP8 MLP with the prefetcher, gives the same numbers as BFP4 MLP. The device confirms it: `--precision mlp=bfp4` matched the default on every row of seed 0. Since the scale is folded and stored as 1.0, the router applies it once. The only code changes are a cache name per checkpoint, `GEMMA4_MODEL` for `serve-gemma4`, and `compare.py --model` (f6af3a).

## How we tested the export

The FP32 reference uses [Google's unquantized QAT export](2026-12-05-gemma4-weight-sources.md#which-checkpoints-we-compared) (`f1e06d`).

2026-12-05, N300d, the plugin backend of f6af3a with the BFP grid check of cb61ac. Decode accuracy repeats the [accuracy record](2026-12-01-gemma4-accuracy.md)'s command with the device weights from `--model`. The text and the fp32 reference stay Google's, so KL measures the distance from the unquantized model rather than from each checkpoint's own reference:

    pixi run python scripts/accuracy/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <k> [--model <bfp4-mlp dir>] [--precision mlp=bfp4] --out <file>

GPQA uses the record's settings on all 198 questions, served with `GEMMA4_MODEL=<bfp4-mlp dir> just serve-gemma4` or the default. The record's 40 questions are the first 40.

    pixi run --script scripts/accuracy/gpqa_eval.py -- --count 198 --out <dir>

## Decode accuracy before the BOS correction

Decode accuracy against Google's fp32 reference, 512 positions per seed, mean of seeds 0-2:

| Weights                            | MLP       | Experts   |    KL | Top-1 |
| ---------------------------------- | --------- | --------- | ----: | ----: |
| Google, round to nearest (current) | BFP8      | BFP4      | 0.361 | 0.794 |
| Google, round to nearest           | BFP4      | BFP4      | 0.510 | 0.744 |
| Xylolabs GPTQ                      | BFP4 grid | BFP4 grid | 0.467 | 0.762 |

Per seed, Xylolabs scored 0.445, 0.451 and 0.506 against 0.509, 0.565 and 0.455 for round to nearest at the same format. GPTQ helps at equal format, but by less than the run-to-run spread. It does not make up for moving the MLP from BFP8 to BFP4. Measured on weights alone, GPTQ lands farther from Google's weights than round to nearest (relative error 0.11-0.13 against 0.10-0.12 in layers 0, 15 and 29), as GPTQ trades weight error for output error.

## GPQA and runaway generations

GPQA Diamond, 198 questions:

| Weights          |     Correct | First 40 | First 10 | Truncated | Mean tokens | Minutes |
| ---------------- | ----------: | -------: | -------: | --------: | ----------: | ------: |
| Google (current) | 128 (64.6%) |       25 |        7 |         1 |       1,598 |      57 |
| Xylolabs         | 134 (67.7%) |       27 |        8 |         7 |       2,580 |      94 |

The baseline's first 40 rows equal the 2026-12-01 record exactly, and a repeated Xylolabs run matched on all 81 questions both runs reached, so one served run is deterministic. 119 questions were right in both runs, 15 only with Xylolabs and 9 only with Google. An exact McNemar test gives p = 0.31, and each score's 95% interval is about ±6.5 points, so the difference is not measurable. Xylolabs ran 7 answers into the 32,768-token cap, against 1 for Google. Those runaway answers take most of its extra 37 minutes.

The backend serves the checkpoint as is, with the default precision; no special loading is needed. It does not replace the default. It is less accurate per token than the current mix, its GPQA gain is inside the noise, and it ends more answers in runaway generations. Its value is BFP4 MLP, which saves bandwidth, but the MLP then runs without the BFP8-only prefetcher. Whether that pays off is a timing question this record does not measure.

[Saved results](2026-12-05-xylolabs-bfp4/): `accuracy/` with `compare.py` rows per seed (`xylolabs-p<k>`, `rtn-mlp-bfp4-p<k>`, `xylolabs-mlp-bfp4-p0`), [grid_check.txt](2026-12-05-xylolabs-bfp4/grid_check.txt), and `gpqa-baseline/` and `gpqa-xylolabs/` with scores per question. Answer texts are not kept, as in the earlier GPQA records.
