# Inference glossary

A server can produce more tokens per second while each user waits longer between tokens. To understand how, follow one request through the server, then look at what each timer measures.

- [Tokens, prefill, KV cache, logits and decode](#from-a-prompt-to-an-answer)
- [Concurrency, batch size, scheduler steps and lanes](#which-requests-run-together)
- [TTFT, TPOT and output throughput](#what-the-user-sees)
- [Teacher forcing, top-1 agreement and KL](#how-we-compare-model-outputs)
- [Experts, routing, BFP4, BFP8 and tiles](#how-the-model-stores-weights)
- [Hub, multicast and semaphores](#how-the-feed-forward-layer-shares-work)
- [Metal Trace, Tracy, decode latency and gaps](#what-the-profiler-sees)

## From a prompt to an answer

A **request** asks the server to generate text. The input is the **prompt**. A tokenizer splits text into **tokens**, which can be words, parts of words or punctuation. The model works with their numeric IDs.

During **prefill**, the model processes the prompt. Attention layers save keys and values for earlier positions in the **KV cache** so later tokens can use them. The model's scores for the next token are called **logits**. The scores at the end of the prompt let the server choose the first output token.

During **decode**, the model uses the latest token and saved state to predict what comes next. **Greedy decoding** picks the token with the highest score. **Sampling** draws a token from a probability distribution. For example, top-k sampling limits the choice to the k highest scores.

A **decode step** usually produces one new token per request. With [speculative decoding in Qwen4](serve/qwen4.md#mtp), a small part of the model proposes extra tokens. The main model checks several positions together. Some proposals may be rejected, so the number of positions checked can exceed the number of tokens accepted.

## Which requests run together?

**Concurrency** counts requests in progress, including those waiting to run. **Batch size** counts the requests the model processes together. If four requests are outstanding and the model runs two together, concurrency is four and that batch has size two.

In one **scheduler step**, vLLM decides which requests to run and how many tokens to process for each. The model can process part of a long prompt (a **prefill chunk**) and decode other requests in the same scheduler step. A tensor row may hold padding, so counting rows can overstate the number of active requests.

In [Qwen4](serve/qwen4.md#sequence-state-and-prefix-reuse), a **lane** holds one request's recurrent state and token history. **Step width** counts the token positions processed per lane. Changing the width can change rounding enough to switch the winning token when two scores are close. The [isolation check](experiments/2026-12-13-validation-suite.md#isolation) accounts for that difference.

## What the user sees

Suppose a client sends one request at 0 ms. It receives four tokens at 200, 240, 280 and 320 ms.

- **Time to first token (TTFT)** is 200 ms. The client waits through queueing and prompt processing before it sees the first token.
- **Time per output token (TPOT)** is 40 ms. The three intervals after the first token take 120 ms in total. A single output token gives no interval to measure.
- **Output rate per user** after the first token is 25 tokens/s, or 1,000 divided by TPOT in milliseconds.

**Output throughput** counts all output tokens across all requests, divided by the full test duration. If the test above ends at 320 ms, throughput is 4 / 0.32 = 12.5 tokens/s. The test includes the wait for the first token. With concurrent requests, the server can share work across users and raise throughput even if each user's TPOT rises.

Check what the client records. A streaming response can deliver several tokens together. The [Pi replay client](../scripts/serve/replay.py) timestamps streamed output, so its timestamps cannot show when the device produced each token. When comparing runs, match the prompt lengths, output lengths and concurrency. Check whether the report gives a mean or a percentile across requests.

## How we compare model outputs

If two models choose different tokens, the next step starts from different text. **Teacher forcing** gives both models the same recorded tokens at every step so we can compare their predictions on the same input.

**Top-1 agreement** counts how often the models rank the same token first. A near tie can flip that choice even when the probabilities barely change. **KL divergence** measures how far the device's probability distribution is from the reference across the whole vocabulary. Zero means the distributions match.

Before comparing KL values, check the [reference checkpoint and input sequence](experiments/README.md#compare-measurements). In the [Gemma 4 arithmetic test](experiments/2026-12-05-gemma4-accuracy-protocol.md), adding a beginning-of-sequence token reduced mean KL from 0.348 to 0.056.

## How the model stores weights

An **expert** is a small network inside a mixture-of-experts layer. For each token, a **router** chooses a subset of the experts and assigns weights to their outputs. If several tokens choose the same expert, the model can read that expert's parameters once and use them for all those tokens. The [Gemma 4 experiment](experiments/2026-11-23-shared-expert-reads.md) measured how much work the requests could share.

**BFP4** and **BFP8** store groups of numbers with a shared exponent. BFP4 uses fewer bits per value, so there is less weight data to read. Rounding can also change the model's scores. The [output head test](reports/gemma4-optimization-with-tt-scope-appendix.md#options-we-did-not-adopt) measured both speed and accuracy.

A **tile** is a rectangular block of values. The [Gemma 4 readback test](experiments/2026-11-17-decode-round-1/report.md) used tiles with 32 rows. When only one row contained a result, transferring the whole tile meant copying 31 extra rows of padding.

## How the feed-forward layer shares work

In the shared feed-forward kernels, one core acts as the **hub**. It sends the input **X** to the worker grid by multicast. Each worker writes its part of the selected experts' intermediate activations **H** into a separate position on the hub. The hub sends each completed batch of H back to the grid for the down projection. Gathering H places the pieces side by side. It does not add them.

A **semaphore** in local memory tells a worker when data is ready. `SEM_X` signals the input and `SEM_H` counts batches. Down workers use `SEM_ACK` to tell the hub when they have finished reading a slot. A NoC write acknowledgement only confirms delivery. The [multicast investigation](experiments/2026-12-20-multicast-hang.md) explains why both matter.

## What the profiler sees

The **host** runs the application and sends work to the **device**, here a Tenstorrent accelerator. A **kernel** runs on the device. Several kernels can work at once. Adding their durations can count the same time twice.

A **Metal Trace** records device commands for reuse. A **replay** runs those commands again. A **Tracy capture** records events so you can inspect the run. You can time a replay without recording a Tracy capture.

**Decode latency** depends on where the timer starts and stops. A host timer can stop after submitting work, wait for the device to finish or include reading the result and choosing the next token. The [Gemma 4 timer comparison](reports/gemma4-optimization-with-tt-scope-appendix.md#decode-timers) shows which measurements include each cost.

A **gap** within a replay is time between operations on the same chip. The first operation can report a long wait since the previous replay. Counting that wait as a gap inside the new replay can make the gaps appear longer than the replay itself. See the [measured example](experiments/2026-11-19-tt-scope-findings.md).
