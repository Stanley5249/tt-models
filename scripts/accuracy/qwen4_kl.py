"""Teacher-forced KL of the Qwen4 device decoder against BF16-checkpoint reference logits.

`reference` writes the FP32-compute logits of the BF16 checkpoint on the host. Texts are files,
or by default four short texts in English, Python, a chat and Chinese. With `--tail T` it keeps the
last T positions of a long text, and `--attention dense` replaces QSA by dense attention.

    pixi run python scripts/accuracy/qwen4_kl.py reference artifacts/qwen4-kl/short.pt
    pixi run python scripts/accuracy/qwen4_kl.py reference artifacts/qwen4-kl/long.pt \\
        --files scripts/accuracy/qwen4-prompt.txt src/tt_models/models/qwen4/model.py --length 6144 --tail 512

`device` runs the reference ids through the decoder in steps of each `--widths` rows and prints
the mean KL(reference || device) in nats, in FP64 over the whole vocabulary, and the top-1
agreement. With `--prefill N`, `Engine.prefill` commits the first N tokens of every text first
(prefill passes and a last step), and the comparison starts after them; `--prefill 0 N` compares
both on the same positions, and `--prefill 70,150` prefills to 70, then on to 150 (a rewind and a
pass that starts within an attention grid row).

    pixi run python scripts/accuracy/qwen4_kl.py device artifacts/qwen4-kl/short.pt
"""

# ruff: noqa: RUF001 - the Chinese text uses full-width commas

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING

import torch

if __package__:
    from .divergence import row_kl
else:
    from divergence import row_kl

if TYPE_CHECKING:
    from accuracy.schemas import KL

SNAPSHOT = "Qwen/Qwen4-35B-A3B"
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
TEXTS = [
    (
        "The Wormhole card has two chips, and each chip has twelve DRAM banks. To run a large "
        "mixture of experts model quickly, the program must stream the weights of every layer from "
        "DRAM while the compute cores multiply them with the activations. In this note we explain how "
        "the decode step is split between the two chips, and why the residual streams stay replicated."
    ),
    (
        "def merge_intervals(intervals):\n"
        '    """Merge overlapping intervals and return them sorted."""\n'
        "    if not intervals:\n        return []\n"
        "    intervals.sort(key=lambda pair: pair[0])\n    merged = [intervals[0]]\n"
        "    for start, end in intervals[1:]:\n        last = merged[-1]\n"
        "        if start <= last[1]:\n            last[1] = max(last[1], end)\n"
        "        else:\n            merged.append([start, end])\n    return merged\n"
    ),
    (
        "<|im_start|>user\nA train leaves the station at 9:40 and travels 210 km at an average speed "
        "of 84 km/h. At what time does it arrive?<|im_end|>\n<|im_start|>assistant\n"
        "The travel time is 210 km / 84 km/h = 2.5 hours, which is 2 hours and 30 minutes. Adding "
        "that to 9:40 gives 12:10. So the train arrives at 12:10."
    ),
    (
        "台北是台灣最大的城市之一，也是政治、經濟與文化的中心。每年都有許多旅客來到這裡，參觀博物館、"
        "夜市與古蹟。對於第一次來訪的人，建議先搭乘捷運熟悉城市，再安排一天前往陽明山或淡水。"
    ),
]


def snapshot() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(SNAPSHOT, revision=REVISION, local_files_only=True))


def reference(args: argparse.Namespace) -> None:
    from tokenizers import Tokenizer
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextQSAIndexer,
    )

    from tt_models.models.qwen4.reference import Reference

    root = snapshot()
    tok = Tokenizer.from_file(str(root / "tokenizer-compat/tokenizer.json"))
    texts = ["".join(Path(f).read_text() for f in args.files)] if args.files else TEXTS
    ref = Reference(root)
    model = ref.model
    if args.attention == "dense":

        def dense(
            _self: Qwen4ExpTextQSAIndexer,
            _hidden: torch.Tensor,
            _rope: tuple[torch.Tensor, torch.Tensor],
            mask: torch.Tensor,
            _cache: object = None,
            **_kwargs: object,
        ):
            return mask if mask.dtype == torch.bool else mask == 0

        for m in model.modules():
            if isinstance(m, Qwen4ExpTextQSAIndexer):
                m.forward = MethodType(dense, m)  # pyrefly: ignore[method-assign]

    saved_weights: dict[torch.nn.Module, dict[str, torch.Tensor]] = {}

    def to_fp32(module: torch.nn.Module, inputs: tuple[object, ...]):
        saved_weights[module] = {n: p.data for n, p in module.named_parameters()}
        for p in module.parameters():
            p.data = p.data.float()
        return tuple(
            a.float() if torch.is_tensor(a) and a.is_floating_point() else a
            for a in inputs
        )

    def restore(module: torch.nn.Module, _inputs: tuple[object, ...], _output: object):
        weights = saved_weights.pop(module)
        for n, p in module.named_parameters():
            p.data = weights[n]

    # FP32 compute with the BF16 weights, one layer at a time: FP32 copies of all of them would
    # not fit in host memory.
    for m in [*model.layers, model.hyper_connection_mixer]:
        m.register_forward_pre_hook(to_fp32)
        m.register_forward_hook(restore)

    def float_output(
        _module: torch.nn.Module, _inputs: tuple[object, ...], output: torch.Tensor
    ) -> torch.Tensor:
        return output.float()

    model.embed_tokens.register_forward_hook(float_output)
    for name, m in model.named_modules():
        if name.endswith("ple.ple_embedding"):
            m.register_forward_hook(float_output)
    head = ref.head.float()
    out = []
    for text in texts:
        ids = torch.tensor(tok.encode(text).ids[: args.length])
        t0 = time.time()
        with torch.inference_mode():
            hidden = model(input_ids=ids[None], use_cache=False).last_hidden_state
            hidden = hidden[0, -(args.tail or len(ids)) :].float()
            logits = torch.nn.functional.linear(hidden, head)
        out.append({"ids": ids, "logits": logits.to(torch.bfloat16)})
        print(f"{len(ids)} tokens in {time.time() - t0:.0f} s", flush=True)
    args.path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.path)


def device(args: argparse.Namespace) -> None:
    from tt_models.common.mesh import open_n300
    from tt_models.models.qwen4.checkpoint import cache_revision
    from tt_models.models.qwen4.engine import Engine
    from tt_models.models.qwen4.model import Qwen4TT
    from tt_models.models.qwen4.steps import STEP_ROWS

    root = snapshot()
    entries = torch.load(args.path)
    longest = max(len(e["ids"]) for e in entries)
    cache = Path("cache/qwen4") / cache_revision(root)
    results: dict[str, KL] = {}
    with open_n300(trace_region_size=400_000_000) as mesh:
        model = Qwen4TT(
            mesh,
            root,
            cache,
            max_seq_len=-(-longest // 64) * 64,
            mtp=False,
            kv_dtype=args.kv_dtype,
            idx_dtype=args.idx_dtype,
        )
        model.prepare(target=STEP_ROWS, write_logits=True)
        engine = Engine(model)
        prefills = {
            spec: [n for n in map(int, spec.split(",")) if n] for spec in args.prefill
        }
        skip = max(itertools.chain.from_iterable(prefills.values()), default=0)
        for prefill, width in itertools.product(args.prefill, args.widths):
            save = args.save and not args.save.exists()
            saved: list[dict[str, torch.Tensor]] = []
            kls: list[torch.Tensor] = []
            tops: list[torch.Tensor] = []
            for e in entries:
                ids = e["ids"].tolist()
                # the position of the first reference row
                base = len(ids) - (len(e["logits"]) if "logits" in e else e["tail"])
                first = max(base, skip)  # the first compared position
                model.lanes.reset(0)
                for stop in prefills[prefill]:
                    engine.prefill(ids, stop)
                rows = []
                while (p := model.lanes[0].position) < len(ids) - 1:
                    n = min(width, len(ids) - 1 - p)
                    n = max(r for r in STEP_ROWS if r <= n)
                    engine.advance(ids[p : p + n])
                    if p + n > first:
                        rows.append(engine.logits()[max(first - p, 0) :])
                dev = torch.cat(rows)
                if save:
                    # Match the unused last position in the reference file.
                    dev16 = dev.to(torch.bfloat16)
                    saved.append(
                        {"ids": e["ids"], "logits": torch.cat([dev16, dev16[-1:]])}
                    )
                if "logits" in e:
                    ref = e["logits"][first - base :][: len(dev)]
                    kls.append(row_kl(ref, dev))
                    tops.append(ref.argmax(-1) == dev.argmax(-1))
            if save and not args.save.exists():
                torch.save(saved, args.save)
            if not kls:
                continue
            k, t = torch.cat(kls), torch.cat(tops)
            key = f"{width}" if args.prefill == ["0"] else f"{width}/{prefill}"
            results[key] = {
                "positions": len(k),
                "kl": k.mean().item(),
                "kl_p99": k.quantile(0.99).item(),
                "top1": t.float().mean().item(),
            }
            print(
                json.dumps({"width": width, "prefill": prefill, **results[key]}),
                flush=True,
            )
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("reference")
    r.add_argument("path", type=Path)
    r.add_argument("--files", nargs="*", default=[])
    r.add_argument("--length", type=int, default=None)
    r.add_argument("--tail", type=int, default=0)
    r.add_argument("--attention", choices=["qsa", "dense"], default="qsa")
    d = sub.add_parser("device")
    d.add_argument("path", type=Path)
    d.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8])
    d.add_argument("--prefill", nargs="+", default=["0"])
    d.add_argument("--out", type=Path)
    d.add_argument("--kv-dtype", default="bfp8", help="bf16, bfp8 or bfp4, as serving")
    d.add_argument("--idx-dtype", default="bfp8", help="bf16 or bfp8, as serving")
    d.add_argument(
        "--save", type=Path, help="write the first run's logits as a reference file"
    )
    args = p.parse_args()
    torch.set_num_threads(16)
    reference(args) if args.command == "reference" else device(args)


if __name__ == "__main__":
    main()
