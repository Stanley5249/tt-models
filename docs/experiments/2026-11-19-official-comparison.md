# Gemma 4 on one N300d and the published QB2 results

Single-user decode fell in the range of the published four-chip results. Different hardware, precision and serving features prevent a direct efficiency comparison.

`a527dad` (model code as `f158df1`), vLLM 0.31, vllm-tt-plugin 0.1.0. [`scripts/bench_tis.sh`](https://github.com/Stanley5249/tt-models/blob/e5e61a5a574c7c2edaea2292893502070d311695/scripts/bench_tis.sh) builds requests like tt-inference-server's release client (chat endpoint, random prompts, ignore-EOS, greedy), 3 runs after a discarded warm-up. Official sources read on 2026-11-19 (tt-metal `bbba07b2874`, tt-inference-server `0ad0f4be90`). Bytes per token from `weight_traffic.py` (last at `da811f2`).

55.0 tok/s/user at 128/128 and one user (TPOT 18.17 ms), against the official QB2 gate of 45.69 on four Blackhole chips. Newer QB2 configurations reach 53.5 (dedicated code) and 62.7 (with MTP). TTFT was 3-5x worse than QB2 and four users reached only 63.2 tok/s total. This configuration reads about half the weight bytes per token (BFP4 experts, BFP8 dense) and is less exact than the official BFP8/BF16 precision.

We followed up with multi-user decode, prefill and a [GPQA baseline](2026-11-21-gpqa-baseline.md).

[Saved results](2026-11-19-official-comparison/): [report](2026-11-19-official-comparison/report.md) (the full comparison with labels for measured, published and estimated numbers), `tis-match/` (vLLM bench JSON), `standalone/`, `official/` (the specs and references read), `weight-traffic.txt`.
