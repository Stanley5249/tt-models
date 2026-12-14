# Why the Gemma 4 accuracy protocol changed

[Xylolabs](2026-12-05-xylolabs-bfp4.md) reported KL 0.062. We measured 0.47 for their export and 0.36 for our served weights. Their test measured weights alone. Ours included device computation and omitted the beginning-of-sequence token (BOS). Neither [HiFi3 nor replacing just the experts](2026-12-05-gemma4-numerics.md) closed that gap.

The FP32 reference uses [Google's unquantized QAT export](2026-12-05-gemma4-weight-sources.md#which-checkpoints-we-compared) (`f1e06d`). The precision results here apply to QAT. The server later switched to the [original BF16 checkpoint](2026-12-05-gemma4-weight-sources.md).

2026-12-05, N300d, `feat/gemma4-accuracy`. The scripts are at 25eed0 (`git show 25eed0:scripts/accuracy/<name>`).

- Xylolabs' protocol: `xylolabs_kl.py` follows `tensix_bfp.kl` at tensix-bfp-gptq 5c5206. It uses the English half of their text, WikiText-2 raw test (`eval_en`, same SHA256 as their pin). Each of 4 sequences is the 18-token chat prefix for "Write an encyclopedia article." with thinking off, then 1006 text tokens, and the text tokens are scored. KL(reference || variant) runs over the full vocabulary of softcapped logits, with reference log-probabilities in float16. Both sides run the HF layers in BF16, so only the weights differ. The Korean half was skipped because the live text no longer matches their pin.
- Our protocol: `compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <k>`, seeds 0-2, 516 positions, against the fp32 HF reference. It now starts every segment with BOS (a53934e).
- Emulated references: `emulate_ref.py {device,exact,exact_dense,exact_experts} {fp32,bf16} [model]` runs the HF layers on the same four segments, with weights rounded to BFP in torch along the device's block axis. `EXACT_LAYERS=0-4` limits `exact_experts` to those layers. `compare.py --ref-suffix=-device-fp32` scores the device against such a reference.
- Mixed experts: the folder of links from the [numerics record](2026-12-05-gemma4-numerics.md), with Google's weights and Xylolabs' `experts.*` and `router.per_expert_scale`, passed with `--model`.

## Reproducing the weight-only comparison

On Xylolabs' protocol, weights only, 4,024 positions:

| Weights                           | Attention | MLP       | Experts   |     KL | Top-1 |
| --------------------------------- | --------- | --------- | --------- | -----: | ----: |
| Xylolabs `bfp4-mlp`               | BFP8      | BFP4 GPTQ | BFP4 GPTQ | 0.0541 | 0.913 |
| Google, round to nearest          | BFP8      | BFP4      | BFP4      | 0.0823 | 0.895 |
| Google, served formats            | BFP8      | BFP8      | BFP4      | 0.0485 | 0.925 |
| Served formats, Xylolabs' experts | BFP8      | BFP8      | BFP4 GPTQ | 0.0380 | 0.929 |

Xylolabs' 0.054 on English agrees with their published 0.062 over both languages. Paired differences with a bootstrap over 64-token blocks: served minus mixed 0.010 (95% CI 0.005 to 0.018), Xylolabs minus served 0.006 (-0.002 to 0.012). KL between the fp32 and the BF16 reference on this text is only 0.0033, so the reference precision does not explain the gap.

## What changed when we added BOS

Our README protocol had no BOS. fp32 against BF16 HF arithmetic, with exact weights:

| Segment | Without BOS | With BOS |
| ------- | ----------: | -------: |
| 0       |       0.084 |    0.108 |
| 1024    |       0.522 |    0.046 |
| 2048    |       0.176 |    0.029 |
| 3072    |       0.609 |    0.042 |
| Mean    |       0.348 |    0.056 |

Without BOS, BF16 arithmetic alone cost 0.35, so every variant landed near 0.35-0.45 and seeds moved by 0.04-0.07. That is why HiFi3 and the mixed experts showed no difference, and why the earlier KL values in this folder sit far above Xylolabs'.

## Separating weight rounding from device computation

With BOS, against the fp32 reference with exact weights:

| Model                                         | KL (seeds 0/1/2)          | Top-1 |
| --------------------------------------------- | ------------------------- | ----: |
| HF BF16, exact weights                        | 0.056                     | 0.913 |
| HF fp32, served rounding                      | 0.158                     | 0.864 |
| HF fp32, served rounding, exact experts       | 0.038                     | 0.932 |
| HF fp32, served rounding, exact dense weights | 0.147                     | 0.874 |
| HF fp32, exact experts in layers 0-4 only     | 0.120                     | 0.876 |
| HF fp32, exact experts in layers 25-29 only   | 0.145                     | 0.880 |
| HF fp32, served rounding, Xylolabs' experts   | 0.279                     | 0.816 |
| Device                                        | 0.152 (0.143/0.166/0.148) | 0.859 |
| Device, without the replicated prefill MLP    | 0.148 (0.148/0.147/0.150) | 0.857 |
| Device, Xylolabs' experts                     | 0.267 (0.262/0.268/0.273) | 0.818 |
| Device against HF fp32 with the same rounding | 0.077 (0.080/0.062/0.088) | 0.916 |

Each row compares a different pair of distributions, so the KL values do not add up to a budget. Two comparisons still stand on their own. The device scores 0.077 against HF fp32 with the same weights, close to the 0.070 that BF16 HF arithmetic scores on those weights. And in the weight-only ablation, exact experts bring the rounded model from 0.158 to 0.038, while exact dense weights bring it only to 0.147, so the BFP4 experts hold most of the weight loss.

In emulation Xylolabs' experts are slightly better than ours on three segments; on the device they are better on two. On segment 1024 they score 0.67 in emulation and 0.63 on the device, against 0.12 and 0.13.

Their GPTQ was calibrated on WikiText-2 train and Korean Wikipedia (`tensix_bfp/data.py`) and evaluated on WikiText-2 test, so a calibration that fits their text better than ours is a plausible reason, but these runs do not isolate it. On the weights alone, their experts sit farther from Google's than round to nearest does: median relative error 0.11-0.12 against 0.099, and up to 0.205 for expert 9 of layer 6's `down_proj`.

## Which changes the evidence supports

- `compare.py` starts every segment with BOS (a53934e). Results from before that commit do not resolve differences under about 0.05 KL.
- The gap to Xylolabs is mostly the protocol. The missing BOS alone put BF16 arithmetic at 0.35 on our segments, against 0.056 with BOS. Their BF16 reference costs only 0.003, and their metric leaves out the device's computation. The two protocols also differ in text, sequence length and chat prefix, so the rest of the gap is not attributed to one cause. On their own protocol the served formats (0.049) are already as good as their export (0.054); the difference is inside the bootstrap interval.
- No kernel change. The device scores 0.077 against HF fp32 with its own weights, and BF16 HF arithmetic 0.070, but these compare different computations and do not measure what a fidelity change would recover. That gain stays unmeasured. Xylolabs' HiFi4 kernels are not adopted, also because HiFi4 with fp32 accumulation gives wrong results on Wormhole ([numerics](2026-12-05-gemma4-numerics.md)).
- Xylolabs' experts stay rejected. They help on WikiText-2, but on the README text they raise the device KL from 0.152 to 0.267.
- Q4_0 experts stay deferred. Exact experts would cut the weight loss from 0.158 to 0.038, the largest gain left. But the [batch-1 Q4 kernels](2026-11-21-q4-decode-experts.md) were removed in bd73eeb when decode moved to the multi-row expert streams. Serving them would also need a Q4 prefill matmul that dequantizes inside, since the [dequantization pass](2026-11-21-q4-prefill-dequant.md) was too slow, and their -8 clamp gives back part of the gain. That is new kernel work, not a port.
- BFP8 experts in layers 0-4 are not built. Exact experts in those layers cut the weight loss by 24% (0.158 to 0.120); BFP8 was not measured but should come close, since BFP8 holds these weights at about 43 dB ([BFP4 mixed precision](2026-11-21-bfp4-mixed-precision.md)). They would take about 1 GiB of KV pool per chip. At batch 1 they would read about 134 MB more per token, an estimated 8% on TPOT, which is past the 5% budget.
- GPQA was not rerun for this build. The replicated MLP changes prefill arithmetic, but its BOS-protocol KL (0.152 against 0.148), `greedy_check.py` and the serving checks in the [mixed steps record](2026-12-05-gemma4-mixed-steps.md) show no change.

[Saved results](2026-12-05-gemma4-accuracy-protocol/): `accuracy/` with the `compare.py` rows (`bos-base`, `bos-norep`, `bos-mixed`, `bos-vs-device-fp32`, seeds 0-2), [xylolabs-en.json](2026-12-05-gemma4-accuracy-protocol/xylolabs-en.json) with KL and top-1 per position and variant, [emulation.txt](2026-12-05-gemma4-accuracy-protocol/emulation.txt) with the emulated KL per segment, and [expert-error.txt](2026-12-05-gemma4-accuracy-protocol/expert-error.txt) with the weight errors per layer.
