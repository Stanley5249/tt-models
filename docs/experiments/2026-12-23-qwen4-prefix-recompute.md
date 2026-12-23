# Recomputing in chunks after a prefix hit

After a prefix hit, Qwen4 now recomputes the missing part in ordinary prompt chunks. With a repeated 32K document, the longest gap of another stream fell from 16.95 s to 0.98 s. The repeated request waited 3.5 s longer for its first token, because the stream now decodes between the chunks.

2026-12-23, one N300d, four lanes and three drafts, chunks of 1024 tokens, `main` at `aed621b` against the fix.

## Why one step ran 28K tokens

vLLM's prefix cache holds KV blocks, but not the recurrent states. The model saved those at a few positions only. vLLM counted the whole hit as computed and scheduled the last 64 tokens. The model then restored an older state and ran everything after it in the same step. The log shows a step of 64 scheduled tokens that took 16.9 s.

`_resume` also had a bug. A lane without tokens matched every prompt, so the model kept the empty lane and never looked at the snapshots.

## What changed

vllm-tenstorrent already lets a model shorten a hit through `reusable_prefix`, and Inkling 2 uses it. Qwen4 now implements it too, so vLLM schedules the recompute and the model needs no scheduler of its own. The longest matching state wins, including the state of another lane. Every lane of a step resumes before any prompt runs, because a running prompt can replace a snapshot that the next lane needs.

## Before and after

Each server started fresh and ran `coexist.py` with a 32K document. Four other prompts then replaced the snapshot at the end of the document, and `coexist.py` ran again. The fix continued from the state at 4096. `main` had saved the same states, but its log does not name the one it used.

| Run            | Build | Long TTFT | Stream during prefill | Longest gap |
| -------------- | ----- | --------: | --------------------: | ----------: |
| Cold           | main  |   25.70 s |          2.18 steps/s |      1.02 s |
| Cold           | fix   |   25.60 s |                  2.19 |      1.02 s |
| Hit, recompute | main  |   17.42 s |                  1.21 |     16.95 s |
| Hit, recompute | fix   |   20.91 s |                  2.34 |      0.98 s |

The slowest step after the hit took 0.98 s. It held one chunk and one decode step, as in the cold run. If the snapshot at the end of the document is still there, a hit needs no recompute. On `main` its TTFT was 0.75 to 0.79 s.

## When a hit repeats the cold output

We compared the top five logprobs of 48 greedy tokens for a 6,000-token text of a novel, with one request at a time.

| Compared with a cold run                              | main           | fix            |
| ----------------------------------------------------- | -------------- | -------------- |
| Second cold run                                       | equal          | equal          |
| Same prompt, state at its end                         | equal          | equal          |
| Same prompt, recompute                                | 1 of 48 tokens | equal          |
| Next turn, recompute (three questions)                | 12, 3, 2 of 48 | equal          |
| Next turn asked again, on the blocks of the last turn | 12, 3, 2 of 48 | 12, 8, 8 of 48 |
| Next turn asked again, on the blocks of its cold run  | not run        | equal          |
| Cold run next to a stream                             | 4 of 48        | 4 of 48        |

"Equal" means that every logprob has the same bits. On `main` the recompute cut its passes at other positions than the cold run. With the fix both use the same chunks.

The last three rows show what remains. The last row uses no cache at all. Its chunks are 960 tokens long instead of 1024, and its logprobs moved by up to 2.1 nats. A next turn moves by up to 2.4 nats if its blocks come from the last turn. On the blocks of its own cold run, the same request from the same state is equal. So the state is right, and the difference comes from how earlier requests computed the blocks. A hit could avoid this only by ignoring every block that was not computed on the cold run's grid, which would add up to one pass to each agent turn.

## Checks

The `prefix` check agreed on 48 of 48 tokens in every run, 9 with the fix and 13 on `main`, also after we replaced the snapshots. We could not reproduce the 10 and 27 of 48 that [issue 4](https://github.com/Stanley5249/tt-models/issues/4) reports. The text of this check has clear next tokens, so it does not notice a wrong cut.

We added `test_recompute`, which compares the logprobs of a repeated prompt bit for bit. On `main` 0 of 48 positions were equal, with the fix all 48. It also passes on Gemma 4. We left `prefix` as it was.

`suite.py long` passed every step. The device logits equal those of `main`, and retrieval at 161K found 48 facts and six chains again. It flagged one number: the Pi replay ran at 80.4 tok/s instead of 82.9, 3.02% slower against a limit of 3%. The first ten turns gave the same number of tokens at the same speed. The text differed from turn 10 on, and the run wrote 3,544 tokens instead of 4,083, so the time to the first tokens weighed more. That time fell from 12.1 to 11.5 s in total, and decode ran at 107.9 instead of 109.2 tok/s. Three more replays per build, each with its own `cache_salt`, showed no real slowdown. Each build repeated its output token count, and median decode ran at 109.8 tok/s against 110.4. The overall rate stayed 2.9% lower because the shorter replies spread the time to the first tokens over fewer tokens.

## Still open

Both builds had dropped the states at 8K and 16K before the hit, because a new prompt can replace the deepest snapshot. Keeping them would shorten the recompute. By our count, dropping the least recently used snapshot would have lost them too, because each of the four prompts saves two.
