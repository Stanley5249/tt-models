"""Teacher-forced comparison of the TT model against the HF CPU reference.

The TT side prefills `--prompt-len` tokens and then decodes the following
`--decode-steps` reference tokens one at a time, so every compared row has the
same context on both sides. Reference logits are cached under cache/ref/.
With several `--offsets`, each one starts a text segment at that token of the
README and the rows of all segments are pooled (one model load). Every segment
starts with BOS, as Gemma expects. Without it, even BF16 against fp32 arithmetic
gave KL 0.35, which hid every smaller error
(docs/experiments/2026-12-05-gemma4-accuracy-protocol.md).

    pixi run python scripts/accuracy/compare.py --layers 6 --prompt-len 128 \\
        --decode-steps 8
    pixi run python scripts/accuracy/compare.py --decode-steps 128 --offsets 0 \\
        1024 2048 3072 --trace
"""

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from transformers import AutoTokenizer

from tt_models.models.gemma4.checkpoint import Checkpoint

if TYPE_CHECKING:
    from accuracy.schemas import Compare, Metrics, Row

ROOT = Path(__file__).resolve().parents[2]


def segments(ckpt: Checkpoint, offsets: list[int], n: int) -> list[torch.Tensor]:
    """n tokens per offset: BOS, then the README from that token on."""
    tok = AutoTokenizer.from_pretrained(ckpt.root)
    assert tok is not None
    text = (ckpt.root / "README.md").read_text()
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    while ids.shape[0] < max(offsets) + n:
        ids = torch.cat([ids, ids])
    bos = torch.tensor([tok.bos_token_id])
    return [torch.cat([bos, ids[o : o + n - 1]]) for o in offsets]


def reference_logits(
    ckpt: Checkpoint,
    ids: torch.Tensor,
    first: int,
    layers: int,
    offset: int = 0,
    suffix: str = "",
) -> torch.Tensor:
    tag = f"-at{offset}" if offset else ""
    name = f"readme-bos{tag}-n{ids.shape[0]}-from{first}-L{layers}{suffix}.pt"
    path = ROOT / "cache" / "ref" / name
    if path.exists():
        return torch.load(path)
    if suffix:
        raise FileNotFoundError(f"Missing reference logits: {path}")
    from tt_models.models.gemma4.reference import Reference

    t0 = time.time()
    ref = Reference(ckpt)
    positions = torch.arange(ids.shape[0])
    from tt_models.models.gemma4.reference import attention_masks

    masks = attention_masks(ids.shape[0], ref.config.sliding_window)
    x = ref.embed(ids)
    for i in range(layers):
        layer = ref.load_layer(i)
        x = ref.layer_forward(layer, x, positions, masks)
        del layer
        print(f"reference layer {i} done ({time.time() - t0:.0f}s)", flush=True)
    logits = ref.logits(x[:, first:])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(logits, path)
    return logits


def metrics(tt: torch.Tensor, ref: torch.Tensor) -> "Metrics":
    tt, ref = tt.float(), ref.float()
    pcc = torch.corrcoef(torch.stack([tt, ref]))[0, 1].item()
    t5, r5 = tt.topk(5).indices, ref.topk(5).indices
    # Peaked logits over the full vocabulary can lose probability mass
    # precision in FP32 softmax. Normalize and accumulate KL in FP64.
    log_p = torch.log_softmax(ref.double(), -1)
    log_q = torch.log_softmax(tt.double(), -1)
    kl = torch.nn.functional.kl_div(
        log_q, log_p, reduction="sum", log_target=True
    ).item()
    return {
        "pcc": round(pcc, 5),
        "top1": bool(t5[0] == r5[0]),
        "top5_overlap": len(set(t5.tolist()) & set(r5.tolist())),
        "kl": round(kl, 5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=30)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--decode-steps", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--offsets", type=int, nargs="+", default=[0])
    ap.add_argument(
        "--batch",
        type=int,
        default=1,
        help="decode this many identical rows and score row 0 (the batch-B decode "
        "path)",
    )
    ap.add_argument(
        "--perturb",
        type=int,
        default=0,
        help="seed of a 2^-9 relative noise on the embeddings (0: none), to sample the "
        "noise floor",
    )
    ap.add_argument(
        "--precision",
        default="",
        help='Precision overrides, e.g. "lm_head=bfp4" '
        "(tt_models.models.gemma4.config.Precision)",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="checkpoint of the device weights (HF repo ID or snapshot directory)",
    )
    ap.add_argument(
        "--ref-suffix",
        default="",
        help="suffix of precomputed reference logits to use for the same input tokens; "
        "defaults to the reference from the default checkpoint",
    )
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("--batch must be at least 1")

    ckpt = Checkpoint()
    total = args.prompt_len + args.decode_steps
    texts = segments(ckpt, args.offsets, total + 1)
    cases = []
    for offset, ids in zip(args.offsets, texts, strict=True):
        cases.append(
            (
                offset,
                ids,
                reference_logits(
                    ckpt,
                    ids[:total],
                    args.prompt_len - 1,
                    args.layers,
                    offset,
                    args.ref_suffix,
                ),
            )
        )

    import ttnn

    from tt_models.common.mesh import open_n300
    from tt_models.models.gemma4.config import Precision
    from tt_models.models.gemma4.model import LOGITS, Gemma4TT

    rows: list[Row] = []
    with open_n300(trace_region_size=200_000_000 if args.trace else 0) as mesh:
        t0 = time.time()
        model = Gemma4TT(
            mesh,
            Checkpoint(args.model) if args.model else ckpt,
            cache_root=ROOT / "cache",
            max_batch=args.batch,
            num_layers=args.layers,
            precision=Precision.parse(args.precision),
        )
        print(f"model loaded in {time.time() - t0:.0f}s", flush=True)
        if args.perturb:
            # Perturb the embedding table, prefill's host copy and decode's device
            # copy alike, for this diagnostic run only.
            gen = torch.Generator().manual_seed(args.perturb)
            x = model.embed_host
            noise = 1 + 2**-9 * torch.randn(x.shape, generator=gen)
            model.embed_host = (x.float() * noise).to(x.dtype)
            model.embed_table.deallocate(True)
            model.embed_table = ttnn.from_torch(
                model.embed_host[None, None],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        pt = model.allocate_kv_cache(args.batch, total)
        decoder = model.decoder(args.batch)
        if args.trace:
            decoder.load(torch.zeros(args.batch), torch.full((args.batch,), -1), pt)
            decoder.capture()
        for offset, ids, ref in cases:
            t0 = time.time()
            logits = None
            for row in range(args.batch):
                logits = model.prefill(ids[: args.prompt_len], 0, pt[:, row])
            assert logits is not None
            print(
                f"prefill {args.prompt_len} tokens at {offset}: "
                f"{time.time() - t0:.2f}s",
                flush=True,
            )
            rows.append(
                {
                    "offset": offset,
                    "pos": args.prompt_len - 1,
                    **metrics(logits, ref[0]),
                }
            )
            for step in range(args.decode_steps):
                pos = args.prompt_len + step
                t0 = time.time()
                tokens = ids[pos : pos + 1].repeat(args.batch)
                decoder.load(tokens, torch.full((args.batch,), pos), pt)
                decoder.step(LOGITS)
                logits = decoder.read_logits()
                dt = time.time() - t0
                rows.append(
                    {
                        "offset": offset,
                        "pos": pos,
                        "sec": round(dt, 3),
                        **metrics(logits[0], ref[step + 1]),
                    }
                )
        ttnn.synchronize_device(mesh)
    for r in rows:
        print(json.dumps(r))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result: Compare = {"args": vars(args) | {"out": str(args.out)}, "rows": rows}
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
