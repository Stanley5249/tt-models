# Checking the move to the tt_models package

We split large modules, regrouped scripts and registered a vLLM plugin entry point. The comparison below checks whether packaging changed the model's outputs or speed.

Baseline `2eab885` (main), restructure `135736c..9ace1fc`, same day. Commands from the repository root:

    pixi run python scripts/accuracy/compare.py --decode-steps 32 --offsets 0 2048 --trace --batch <1|4>
    pixi run python scripts/bench/decode.py --batch <1|4> --steps 128 --trace     # 3 runs each
    pixi run python scripts/accuracy/greedy_check.py --compare scripts/accuracy/greedy-base.json
    pixi run pytest -m device
    pixi run serve-gemma4, then scripts/serve/serve_check.py and bench_tis.sh c1-128-128-n8 c4-128-128-n16

The baseline ran `scripts/bench_decode.py` and `compare.py` at their old paths.

`compare.py` metrics are identical to the baseline at batch 1 and 4 (every KL, top-1 and PCC value; only paths and timings differ). Greedy outputs match 4/4. Standalone decode, median of 128 steps, mean of 3 runs:

| Batch |     main | restructure |
| ----: | -------: | ----------: |
|     1 | 17.83 ms |    17.69 ms |
|     4 | 29.81 ms |    29.70 ms |

The device tests pass, and `serve_check.py` passes every check, including the prefix-cache check that failed on `main`: its prompt was built from repository files, and it now uses the checkpoint's model card. Serving, one run of 3 repetitions: TPOT 17.96-18.00 ms at 1 user and 30.33-30.78 ms at 4, in line with [compact boundaries](2026-11-21-compact-boundaries-multi-row.md).

We kept ttnn 0.81.1+conda.8 for the merge. Version 0.82.0 shipped as a thin wheel plus a `tt-metal` conda package, moved tt_transformers to `models.ttt_compat`, and had no matching tt-scope release yet. vLLM stays at 0.32.0, which vllm-tt-plugin pins.

Only the commands and results above were retained.
