# Why BFP4 could not reproduce the Gemma 4 QAT weights

The QAT checkpoint used 16 levels per block. The later [original BF16 checkpoint](2026-12-05-gemma4-weight-sources.md) has no such grid. BFP4 had 15 and shared an exponent across a different dimension. We tested whether a different layout, rounding rule or choice of BFP8 layers closed the gap.

`feat/quality-sampling` (`2d0d735`). Weight SNR of layer 3's experts on the host; CPU emulation of the fp32 reference with bit-exact torch BFP4 experts ([`scripts/q4_emulation.py`](https://github.com/Stanley5249/tt-models/blob/64b8375b454372a561e1f575d29cc22cf51d9a7a/scripts/q4_emulation.py), 2,048 README tokens, and 512 tokens).

Every 32-input block of the expert, MLP and attention weights is an integer multiple of one learned step (integers -8..7, 6% of the blocks use -8), stored in BF16. BFP4 shares a power-of-two exponent per 16 outputs with 15 levels, so it cannot land on a learned step's 16 levels:

| Format                                   |   Weight SNR |
| ---------------------------------------- | -----------: |
| BFP4 as stored (blocks along outputs)    |      20.2 dB |
| BFP4 with the best exponent per block    |      20.4 dB |
| BFP4 with blocks along inputs            | 20.4-20.8 dB |
| Per-output-channel rescaling before BFP4 | 18.9-20.0 dB |
| BFP8                                     |      43.2 dB |

BFP4 experts cost KL 0.197 against fp32 at 2,048 tokens (0.341 at 512, where BF16 compute alone is 0.163), the largest single loss.

Mixed precision: the KV pool has room for about five layers' BFP8 experts (0.2 GB per chip each, about +8% TPOT for five). Exact experts in layers 0-5 moved emulated KL 0.197 -> 0.189, in layers 2, 7, ..., 27 to 0.218; one exact layer moved it by -0.02 to +0.08. All inside the noise.

These pre-BOS runs gave no reason to change BFP4 at LoFi. The [later BOS study](2026-12-05-gemma4-accuracy-protocol.md) measured a gain with exact experts in layers 0 to 4, but the projected memory and latency costs ruled out BFP8 there. Exact weights need kernels that read Q4_0 blocks: [Q4_0 decode experts](2026-11-21-q4-decode-experts.md).

Emulation scores in [Q4_0 decode experts](2026-11-21-q4-decode-experts/).
