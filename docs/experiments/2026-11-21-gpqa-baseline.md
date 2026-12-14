# Gemma 4 accuracy on 40 GPQA Diamond questions

The sample was too small to rank precision settings. We kept the score as a baseline for this build.

`feat/serving` (`1498250`). `scripts/gpqa_eval.py`, upstream's QB2 settings and scoring, against a running `serve-gemma4`:

    uv run --no-project --with-requirements scripts/gpqa_eval.requirements.txt \
        python scripts/gpqa_eval.py --count 40 --out artifacts/gpqa/<label>

26/40 correct, 7/10 on upstream's subset. Upstream gates its higher-precision QB2 build on 8/10. With 40 sampled answers the 95% interval is about +-15 points.

The 7/10 score does not establish whether this build matched or trailed QB2. That comparison would take more questions or seeds.

[Saved results](2026-11-21-gpqa-baseline/gpqa-feat-serving/): scores per question. The answer texts are removed, because they restate GPQA questions, which the dataset's authors ask not to publish.
