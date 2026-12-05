"""Xylolabs' weight-only KL protocol, on the CPU with one layer in memory at a time.

Follows `tensix_bfp.kl` at tensix-bfp-gptq 5c5206 on its English text: WikiText-2
raw test (`eval_en`, fetched as their `data.py` does and checked against their
SHA256), four chunks, each the chat prefix for "Write an encyclopedia article."
with thinking off and then 1006 text tokens, scored on the text tokens. KL is
KL(reference || variant) over the full vocabulary of softcapped logits, with the
reference log-probabilities in float16 as theirs are. Both sides run the HF
layers in `dtype`, so the KL measures the weights alone.

    pixi run python scripts/accuracy/xylolabs_kl.py <eval_en.txt> <xylolabs bfp4-mlp dir> \\
        <out.json> [bf16|fp32]

Variants, all with BF16 embedding, norms, router and head as Xylolabs keep them:
xylo (their bfp4-mlp export), rtn4 (Google, attention BFP8 and MLP and experts
BFP4, round to nearest: xylo's formats), device (Google, attention and MLP BFP8,
experts BFP4: the served formats) and mixed (device with xylo's experts).
"""

import json
import sys
import time
from pathlib import Path

import torch
from emulate_ref import bfp
from tokenizers import Tokenizer
from transformers import AutoTokenizer, BatchEncoding
from transformers.models.gemma4 import modeling_gemma4 as hf

from tt_models.models.gemma4.checkpoint import Checkpoint
from tt_models.models.gemma4.reference import Reference, attention_masks

CHUNKS, TOKENS = 4, 1024
ATTN = [f"self_attn.{n}_proj.weight" for n in "qkvo"]
MLP = [f"mlp.{n}_proj.weight" for n in ("gate", "up", "down")]
EXPERTS = ["experts.gate_up_proj", "experts.down_proj", "router.per_expert_scale"]


def experts_bfp4(w: torch.Tensor) -> torch.Tensor:
    return torch.cat([bfp(w[i : i + 8], 3, 1) for i in range(0, w.shape[0], 8)])


def variant(name: str, state: dict, xylo: dict) -> dict:
    if name == "ref":
        return state
    if name == "xylo":
        return {**state, **xylo}
    out = dict(state)
    for k in [k for k in ATTN if k in state]:
        out[k] = bfp(state[k], 7, 0)
    for k in MLP:
        out[k] = bfp(state[k], 3 if name == "rtn4" else 7, 0)
    if name == "mixed":
        out.update({k: xylo[k] for k in EXPERTS})
    else:
        for k in ("experts.gate_up_proj", "experts.down_proj"):
            out[k] = experts_bfp4(state[k])
    return out


def sequences(ckpt: Checkpoint, text_path: Path) -> tuple[list[list[int]], int]:
    tok = AutoTokenizer.from_pretrained(ckpt.root)
    assert tok is not None
    msg = [{"role": "user", "content": "Write an encyclopedia article."}]
    enc = tok.apply_chat_template(
        msg,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        enable_thinking=False,
    )
    assert isinstance(enc, BatchEncoding)
    pre: list[int] = list(enc["input_ids"])
    assert len(pre) == 18, len(pre)
    raw = Tokenizer.from_file(str(ckpt.root / "tokenizer.json"))
    ids = raw.encode(
        text_path.read_text(encoding="utf-8"), add_special_tokens=False
    ).ids
    n = TOKENS - len(pre)
    assert len(ids) >= (CHUNKS - 1) * TOKENS + n, len(ids)
    return [pre + ids[k * TOKENS : k * TOKENS + n] for k in range(CHUNKS)], len(pre)


def main():
    text, xylo_dir, out_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[
        sys.argv[4] if len(sys.argv) > 4 else "bf16"
    ]
    names = ["ref", "xylo", "rtn4", "device", "mixed"]
    if len(sys.argv) > 5:  # only some variants, such as "ref" for another dtype
        names = sys.argv[5].split(",")
    torch.set_num_threads(16)
    ckpt, xck = Checkpoint(), Checkpoint(xylo_dir)
    ref = Reference(ckpt, dtype=dtype)
    cfg = ref.config
    seqs, first = sequences(ckpt, text)
    pos = torch.arange(TOKENS)
    masks = {
        k: v.to(dtype) for k, v in attention_masks(TOKENS, cfg.sliding_window).items()
    }
    xs = {n: [ref.embed(torch.tensor(s)) for s in seqs] for n in names}
    t0 = time.time()
    for i in range(cfg.num_hidden_layers):
        state = ckpt.layer(i)
        xylo = xck.layer(i)
        for n in names:
            with torch.device("meta"):
                layer = hf.Gemma4TextDecoderLayer(cfg, i)
            st = {k: v.to(dtype) for k, v in variant(n, state, xylo).items()}
            layer.load_state_dict(st, strict=True, assign=True)
            layer.eval()
            xs[n] = [ref.layer_forward(layer, x, pos, masks) for x in xs[n]]
            del layer, st
        print(f"layer {i} {time.time() - t0:.0f}s", flush=True)
    norm = hf.Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.data = ckpt.get("norm.weight").to(dtype)
    head = ckpt.get("embed_tokens.weight").to(dtype)
    cap = cfg.final_logit_softcapping
    assert cap is not None

    def logprobs(x: torch.Tensor) -> torch.Tensor:
        """Positions first - 1 .. TOKENS - 2, predicting the text tokens."""
        with torch.no_grad():
            lg = norm(x[0, first - 1 : TOKENS - 1]) @ head.T
            lg = torch.tanh(lg / cap) * cap  # HF applies the cap in the model's dtype
            return torch.log_softmax(lg.float(), -1)

    refs = [logprobs(x).half() for x in xs["ref"]]
    torch.save(refs, out_path.with_suffix(".ref.pt"))  # to compare across dtypes
    results = {}
    for n in names[1:]:
        rows: list[dict] = []
        kls: list[float] = []
        t1s: list[float] = []
        for k, (x, rf) in enumerate(zip(xs[n], refs, strict=True)):
            lp = logprobs(x)
            r = rf.float()
            kl = (r.exp() * (r - lp)).sum(-1)
            top1 = (r.argmax(-1) == lp.argmax(-1)).float()
            rows.append({"chunk": k, "kl": kl.tolist(), "top1": top1.tolist()})
            kls += kl.tolist()
            t1s += top1.tolist()
        results[n] = {
            "kl": sum(kls) / len(kls),
            "top1": sum(t1s) / len(t1s),
            "rows": rows,
        }
        print(
            f"{n}: KL {results[n]['kl']:.5f} top1 {results[n]['top1']:.4f} n={len(kls)}"
        )
    out_path.write_text(json.dumps(results), newline="\n")


if __name__ == "__main__":
    main()
