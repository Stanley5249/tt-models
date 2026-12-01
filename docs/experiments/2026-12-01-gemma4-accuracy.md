# Accuracy of the integrated Gemma 4 backend at 1017069

**Question.** Does the latest `feat/gemma4-integration` keep the accuracy of the [integration](2026-11-29-gemma4-integration.md), and what does the served build score on GPQA Diamond? The [GPQA baseline](2026-11-21-gpqa-baseline.md) ran on `feat/serving` before the integration.

**Setup.** 2026-12-01, N300d, `feat/gemma4-integration` at `1017069`. The only source change since the integration checks is `1b2549e`, which refuses KV pools and modes the backend cannot serve. Teacher-forced decode accuracy and the greedy check repeat the integration's commands:

    pixi run python scripts/accuracy/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <k> --out <file>   # k = 0, 1, 2
    pixi run python scripts/accuracy/greedy_check.py --steps 100

GPQA uses the baseline's 40 questions and upstream's QB2 settings (temperature 1, top-p 0.95, top-k 20, seed 42, thinking off), against `just serve-gemma4`:

    pixi run --script scripts/accuracy/gpqa_eval.py -- --count 40 --out <dir>

**Result.** Decode accuracy against fp32, 512 decode positions per seed:

| Seed |     KL | Top-1 |
| ---- | -----: | ----: |
| 0    | 0.3339 | 0.799 |
| 1    | 0.3628 | 0.803 |
| 2    | 0.3849 | 0.781 |
| Mean | 0.3605 | 0.794 |

Every row of the three `compare.py` files equals the integration's `cand-p<k>.json` except the timing field. The greedy step picked the full-logit argmax in all 6,200 row-steps, and the greedy and mixed chains were equal (`greedy_check.txt`).

GPQA Diamond: 25/40 correct (62.5%), 7/10 on upstream's subset, none truncated. The baseline scored 26/40 and 7/10. 23 questions were right in both runs, 2 only here and 3 only in the baseline. With 40 sampled answers the 95% interval is about ±15 points, so the two scores do not differ measurably. Answers averaged 1,026 completion tokens against 1,191, and the 40 questions took 7.2 minutes.

**Decision.** The integrated backend at `1017069` keeps the integration's decode accuracy exactly. Its GPQA score, 25/40 and 7/10 on upstream's subset, replaces the baseline as the current task-level number. Upstream gates its higher-precision QB2 build on 8/10.

**Data.** `2026-12-01-gemma4-accuracy/`: `accuracy/head-p<k>.json`, `greedy_check.txt` (result lines only), and `gpqa/` with scores per question. The answer texts are not kept, because they restate GPQA questions, which the dataset's authors ask not to publish.
