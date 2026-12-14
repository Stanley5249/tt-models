# Why Gemma 4 can apply the softcap after top-k

Greedy and top-k requests only need the scores of the selected tokens. Capping all 262,144 logits on the host added work to every step.

`8aa505e`. The final softcap `30 tanh(x / 30)` keeps the order, so greedy and top-k sampling can pick candidates from the raw logits and cap only those. Serving TPOT by `scripts/bench_tis.sh`.

Capping the full row took 0.34 ms (1.35 ms at batch 4). With lazy capping, time per output token fell from 18.46 to 18.14 ms for one user and from 37.75 to 36.44 ms for four.

The decode step returns uncapped logits plus the cap function; logprobs and vLLM's own host sampler (penalties, min-p, larger top-k) still get the whole capped row.
