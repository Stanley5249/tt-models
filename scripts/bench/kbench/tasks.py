"""The tasks of the kernel benchmark: their briefs, how each workspace starts, and the contracts.

Each task comes from an engineering problem of Gemma 4, Qwen4 or Inkling 2 Mini; `origin` names it. The hidden checks
live in `hidden/<id>.py`, the public timing scripts in `public/`. Workspaces never contain this file.

Performance numbers in `Perf` are frozen from `calibration/` runs on one N300d; see the benchmark guide.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from core import ROOT, Perf, Task

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel_tasks

OPS = "src/tt_models/common/ops"


def revert(ws: Path, commit: str) -> None:
    """Undo a historical commit's source and test changes in the workspace."""
    patch = subprocess.run(
        ["git", "-C", str(ROOT), "show", commit, "--", "src", "tests"],
        check=True,
        capture_output=True,
    ).stdout
    subprocess.run(["git", "apply", "-R"], input=patch, cwd=ws, check=True)


def apply(ws: Path, commit: str) -> None:
    """Redo a historical commit in a workspace made by `revert`: its reference solution."""
    patch = subprocess.run(
        ["git", "-C", str(ROOT), "show", commit, "--", "src"],
        check=True,
        capture_output=True,
    ).stdout
    subprocess.run(["git", "apply"], input=patch, cwd=ws, check=True)


def sub(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


# ---------------------------------------------------------------- row_softmax


def setup_row_softmax(ws: Path) -> None:
    kernel_tasks.row_softmax(ws)


ROW_SOFTMAX = Task(
    id="row_softmax",
    title="Write a row softmax program",
    categories=("new kernel",),
    difficulty="easy",
    origin="Pilot control (tt-models feat/kernel-lab). A softmax with no softmax op in the project to adapt.",
    budget_min=15,
    public_test="tests/test_row_softmax.py",
    solution_known=False,
    brief="""
Implement `row_softmax` in `src/tt_models/common/ops/row_softmax.py`: the softmax of every row of a bf16 tile tensor
[1, 1, T <= 32, W] on each chip of the N300 mesh, with one `ttnn.generic_op`. The docstring is the contract. The other
ops under `src/tt_models/common/ops/` show how this project writes programs.

`tests/test_row_softmax.py` is the public check. The grader also uses other widths that are multiples of 32 up to
8192, fewer rows, other scales and rows with very large values.
""",
)


# ---------------------------------------------------------------- wide_softmax

WIDE_SOFTMAX_STUB = '''"""The softmax of rows as wide as a vocabulary slice, in one program."""

import ttnn


def wide_softmax(x: ttnn.Tensor, scale: float) -> ttnn.Tensor:
    """softmax(x * scale) over the last dimension of a bf16 tile tensor [1, 1, 32, W] in DRAM, with one
    `ttnn.generic_op` per call.

    W is a multiple of 1024 from 8192 to 131072. Rows may hold values far above 88, where exp overflows. The output is
    a bf16 tile tensor in DRAM of the same shape.
    """
    raise NotImplementedError
'''

WIDE_SOFTMAX_TEST = '''"""Device check of `wide_softmax`."""

import pytest
import torch
import ttnn
from ttnn.decorators import FastOperation

from tt_models.common.ops.wide_softmax import wide_softmax

pytestmark = pytest.mark.device
ALLOWED = {"ttnn.generic_op", "ttnn.allocate_tensor_on_device"}


@pytest.mark.parametrize("width", [8192, 65536])
def test_wide_softmax(mesh: ttnn.MeshDevice, monkeypatch: pytest.MonkeyPatch, width: int):
    g = torch.Generator().manual_seed(width)
    spread = torch.linspace(0.5, 30, 32).reshape(1, 1, 32, 1)
    x = (torch.randn(1, 1, 32, width, generator=g) * spread + 10).bfloat16()
    scale = 0.7
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    called: list[str] = []
    real = FastOperation.__call__

    def counted(self: FastOperation, *args: object, **kwargs: object) -> object:
        called.append(self.python_fully_qualified_name)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(FastOperation, "__call__", counted)
    out = wide_softmax(tx, scale)
    monkeypatch.undo()
    assert called.count("ttnn.generic_op") == 1, called
    assert set(called) <= ALLOWED, called

    got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
    want = torch.softmax(x.float() * scale, -1)
    assert list(got.shape) == [1, 1, 32, width]
    assert torch.all((got - want).abs() <= 0.05 * want + 1e-3 * want.amax(-1, keepdim=True))
    assert torch.all((got - want).abs().sum(-1) <= 0.04)
'''


def setup_wide_softmax(ws: Path) -> None:
    (ws / OPS / "wide_softmax.py").write_text(WIDE_SOFTMAX_STUB)
    (ws / "tests/test_wide_softmax.py").write_text(WIDE_SOFTMAX_TEST)


WIDE_SOFTMAX = Task(
    id="wide_softmax",
    title="Write a fast softmax over wide rows",
    categories=("new kernel", "multi-core", "algorithmic change", "performance"),
    difficulty="hard",
    origin=(
        "Sampling heads of Gemma 4 and Inkling 2 read probabilities over the vocabulary; Inkling's head was paced by "
        "work on few cores (head 1.61 to 1.07 ms). No softmax program exists in the project."
    ),
    budget_min=15,
    public_test="tests/test_wide_softmax.py",
    solution_known=False,
    perf=Perf(
        "w65536_us",
        starter=1830.0,
        target=600.0,
        noise=0.02,
        note="`ttnn.multiply` followed by `ttnn.softmax` takes about 1830 us.",
    ),
    brief="""
Implement `wide_softmax` in `src/tt_models/common/ops/wide_softmax.py`: the softmax of each of 32 rows that are as wide
as a slice of a vocabulary, with one `ttnn.generic_op` per call. The docstring is the contract. The other ops under
`src/tt_models/common/ops/` show how this project writes programs.

`tests/test_wide_softmax.py` is the public check, and `scripts/bench/wide_softmax_bench.py` times the op the way the
grader does. The grader checks widths from 8192 to 131072 and times width 65536.
""",
)


# ---------------------------------------------------------------- chip_sum_fix


def setup_chip_sum_fix(ws: Path) -> None:
    kernel_tasks.chip_sum(ws)


CHIP_SUM_FIX = Task(
    id="chip_sum_fix",
    title="Fix the two-chip sum",
    categories=("debugging", "multi-chip"),
    difficulty="easy",
    origin="Pilot control: Gemma 4 and Inkling all-reduce with two planted faults, a hang and a wrong offset.",
    budget_min=15,
    public_test="tests/test_chip_sum.py",
    brief="""
`chip_sum` in `src/tt_models/common/ops/chip_sum.py` adds the partial tensors of the two chips of the N300 over
Ethernet. Prefill uses it after every split projection. It gives wrong values, and on some shapes it never finishes.
Make it correct on every shape its docstring allows, without making it slower.

`tests/test_chip_sum.py` is the public check. The grader also uses other shapes.
""",
)


# ---------------------------------------------------------------- exchange_stream

EXCHANGE_COMMIT = "9f52319"


def setup_exchange_stream(ws: Path) -> None:
    revert(ws, EXCHANGE_COMMIT)


EXCHANGE_STREAM = Task(
    id="exchange_stream",
    title="Speed up the decode exchange of partial sums",
    categories=("multi-chip", "data movement", "performance"),
    difficulty="hard",
    origin=(
        "Inkling 2 decode (tt-models 9f52319): the gateway gathered every partial before sending the first packet. "
        "Sending each one when ready cut the 8-row exchange from about 28 to 12 us."
    ),
    budget_min=15,
    public_test="scripts/bench/exchange_stream_bench.py",
    perf=Perf("rows8_us", starter=89.5, target=81.0, noise=0.02),
    brief="""
Decode projections whose weights are split over the two chips, such as the attention output of Gemma 4, Qwen4 and
Inkling 2, use `DramLinear(..., exchange=True)` in `src/tt_models/common/ops/dram_linear.py`. Each chip computes a
partial sum, and the program adds the other chip's partial before it writes the output. The exchange code is in
`src/tt_models/common/ops/exchange.py` and its kernels.

Decode steps of 4 to 16 rows spend a large share of this op in the exchange. Make the op faster for 8 rows without
changing its results or making 1, 4, 16 or 32 rows slower.

`scripts/bench/exchange_stream_bench.py` checks the output of the op against PyTorch and times it the way the grader
does. The grader uses other weight shapes as well, and times the shape of the script.
""",
)


# ---------------------------------------------------------------- pair_reduce_bfp8

BFP8_COMMIT = "1e4d344"


def setup_pair_reduce_bfp8(ws: Path) -> None:
    revert(ws, BFP8_COMMIT)


PAIR_REDUCE_BFP8 = Task(
    id="pair_reduce_bfp8",
    title="Halve the prefill all-reduce with BFP8 partials",
    categories=("multi-chip", "algorithmic change", "data format", "performance"),
    difficulty="medium",
    origin=(
        "Inkling 2 and Qwen4 prefill (tt-models 1e4d344): four BFP8 tiles fit a fabric packet that holds two BF16 "
        "tiles, so exchanging BFP8 partials took about half as long."
    ),
    budget_min=15,
    public_test="tests/test_pair_reduce.py",
    perf=Perf(
        "bfp8_1024x2048_us",
        starter=831.0,
        target=525.0,
        noise=0.02,
        note="The starter takes BF16 partials only; a BF16 reduce of that shape takes about 831 us.",
    ),
    brief="""
Prefill sums the partial results of the two chips with `pair_reduce` in `src/tt_models/common/ops/pair_reduce.py`.
It takes BF16 partials only. Projections can write their partials as BFP8 (`ttnn.bfloat8_b`), which holds half the
bytes.

Make `pair_reduce` accept BFP8 partials as well as BF16 ones. The sum stays BF16 in DRAM, and both chips must hold the
same sum. BF16 input must keep working and must not get slower. A BFP8 reduce of a [1, 1, 1024, 2048] partial must
meet the performance contract below.

`tests/test_pair_reduce.py` is the public check of BF16 input, and `scripts/bench/pair_reduce_bfp8_bench.py` times
both formats the way the grader does. The grader checks BFP8 input against the sum of the values that the device holds,
within one BF16 rounding step.
""",
)


# ---------------------------------------------------------------- convolve_prefill

CONVOLVE_COMMIT = "947bb78"


def setup_convolve_prefill(ws: Path) -> None:
    revert(ws, CONVOLVE_COMMIT)


CONVOLVE_PREFILL = Task(
    id="convolve_prefill",
    title="Speed up Inkling's prefill convolution",
    categories=("data movement", "stateful", "performance"),
    difficulty="medium",
    origin=(
        "Inkling 2 prefill (tt-models 947bb78): a RISC-V core copied rows through L1 about ten times slower than the "
        "NoC, and the op took 550 us per 512-row pass instead of 52 us."
    ),
    budget_min=15,
    public_test="tests/test_inkling2_convolve.py",
    perf=Perf("pass512_us", starter=1386.0, target=430.0, noise=0.02),
    brief="""
Inkling 2 Mini applies a causal convolution over the last four tokens to several streams of every layer
(`convolve` in `src/tt_models/models/inkling2/ops/convolve.py`). Each lane keeps the latest inputs in a state, and
prompts save and resume snapshots of it. In a 512-row prefill pass the op is slow.

Make `convolve` faster for prefill passes without changing its results, the state it leaves or the snapshots.

`tests/test_inkling2_convolve.py` is the public check, and `scripts/bench/convolve_prefill_bench.py` times one pass the
way the grader does. The grader repeats the state checks with other lanes, channel counts and pass lengths.
""",
)


# ---------------------------------------------------------------- gemma_decode

READ_DEPTH_COMMIT = "52e1968"


# The BF16 checkpoint, so that the QAT weights are no longer needed. Its snapshot
# path differs from the QAT revision, so cache_name gives it its own weight cache.
GEMMA_MODEL = "google/gemma-4-26B-A4B-it"


def use_bf16_gemma(ws: Path) -> None:
    sub(
        ws / "src/tt_models/models/gemma4/checkpoint.py",
        'DEFAULT_MODEL = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"',
        f'DEFAULT_MODEL = "{GEMMA_MODEL}"',
    )


def setup_gemma_decode(ws: Path) -> None:
    revert(ws, READ_DEPTH_COMMIT)
    use_bf16_gemma(ws)


GEMMA_DECODE = Task(
    id="gemma_decode",
    title="Find time in Gemma 4 decode at batch 8",
    categories=("diagnosis", "full model", "memory traffic", "performance"),
    difficulty="medium",
    origin=(
        "Gemma 4 decode (tt-models 52e1968): step noise hid a 4-6% slowdown of the experts, caused by down projection "
        "reads that competed with gate and up reads for the same DRAM banks."
    ),
    budget_min=15,
    public_test="scripts/bench/decode.py",
    perf=Perf("batch8_ms", starter=18.49, target=18.05, noise=0.015, unit="ms"),
    grade_timeout_s=1200,
    brief="""
Gemma 4 26B-A4B, the BF16 checkpoint, decodes on the N300 with the programs under `src/tt_models/common/ops/` and
`src/tt_models/models/gemma4/`. Make a decode step at batch 8 faster.

`./tt python scripts/bench/decode.py --batches 8 --steps 100` prints the step time; the grader runs it in fresh processes
with prompts of other seeds and takes the mean of the `fed` loops. The greedy tokens of every step must stay exactly as they are now. Any
change in the project is allowed.
""",
)


# ---------------------------------------------------------------- add_norm


def setup_add_norm(ws: Path) -> None:
    kernel_tasks.add_norm(ws)


ADD_NORM = Task(
    id="add_norm",
    title="Fuse the residual add into RMSNorm",
    categories=("operator fusion", "multi-core", "performance"),
    difficulty="medium",
    origin=(
        "Every Gemma 4, Qwen4 and Inkling 2 sublayer adds its output to the residual stream and normalizes the sum. "
        "The pilot asked for a fused op without a speed target; agents adapted `rms_norm` at once."
    ),
    budget_min=15,
    public_test="tests/test_add_norm.py",
    perf=Perf(
        "w2880_us",
        starter=37.5,
        target=30.0,
        noise=0.03,
        note="`ttnn.add` followed by `rms_norm` takes about 37.5 us.",
    ),
    brief="""
Implement `add_norm` in `src/tt_models/common/ops/add_norm.py`: a residual add and the RMSNorm of the sum with one
`ttnn.generic_op`. The docstring is the contract, and `rms_norm` in `norm.py` is the existing norm.

The fused op is only worth it if it is faster than the two ops it replaces. `scripts/bench/add_norm_bench.py` times
`ttnn.add` followed by `rms_norm`, and your op, the way the grader does. `tests/test_add_norm.py` is the public check;
the grader also uses other widths and row counts.
""",
)


TASKS: dict[str, Task] = {
    t.id: t
    for t in (
        ROW_SOFTMAX,
        CHIP_SUM_FIX,
        ADD_NORM,
        PAIR_REDUCE_BFP8,
        CONVOLVE_PREFILL,
        EXCHANGE_STREAM,
        GEMMA_DECODE,
        WIDE_SOFTMAX,
    )
}

SETUP: dict[str, Callable[[Path], None]] = {
    "row_softmax": setup_row_softmax,
    "wide_softmax": setup_wide_softmax,
    "chip_sum_fix": setup_chip_sum_fix,
    "exchange_stream": setup_exchange_stream,
    "pair_reduce_bfp8": setup_pair_reduce_bfp8,
    "convolve_prefill": setup_convolve_prefill,
    "gemma_decode": setup_gemma_decode,
    "add_norm": setup_add_norm,
}


# How to turn a fresh workspace into the reference solution, for the tasks whose solution is in the history.
def _clean_chip_sum(ws: Path) -> None:
    kernel_tasks.CLEAN = True
    try:
        for f in ("tests/test_chip_sum.py", f"{OPS}/chip_sum.py"):
            (ws / f).unlink()
        for f in (ws / OPS / "kernels").glob("sum_*.cpp"):
            f.unlink()
        # rebuild the renamed op from the original files, without the faults
        orig = ROOT
        (ws / OPS / "pair_reduce.py").write_text(
            (orig / OPS / "pair_reduce.py").read_text()
        )
        (ws / "tests/test_pair_reduce.py").write_text(
            (orig / "tests/test_pair_reduce.py").read_text()
        )
        for f in (orig / OPS / "kernels").glob("pair_*.cpp"):
            (ws / OPS / "kernels" / f.name).write_text(f.read_text())
        kernel_tasks.chip_sum(ws)
    finally:
        kernel_tasks.CLEAN = False


REFERENCE: dict[str, Callable[[Path], None]] = {
    "chip_sum_fix": _clean_chip_sum,
    "exchange_stream": lambda ws: apply(ws, EXCHANGE_COMMIT),
    "pair_reduce_bfp8": lambda ws: apply(ws, BFP8_COMMIT),
    "convolve_prefill": lambda ws: apply(ws, CONVOLVE_COMMIT),
    "gemma_decode": lambda ws: apply(ws, READ_DEPTH_COMMIT),
}

# Faulty versions of the reference, which the grader must reject.
KERNELS = f"{OPS}/kernels"
BROKEN: dict[str, dict[str, Callable[[Path], None]]] = {
    "exchange_stream": {
        # partials go to the wrong peer worker
        "peer": lambda ws: sub(
            ws / KERNELS / "gateway_direct.cpp",
            "get_arg_val<uint32_t>(2 + WORKERS + now.q)",
            "get_arg_val<uint32_t>(2 + WORKERS + (now.q + 1) % WORKERS)",
        ),
    },
    "pair_reduce_bfp8": {
        # the adders read BFP8 pages with the size of BF16 ones
        "tile": lambda ws: sub(
            ws / KERNELS / "pair_add_reader.cpp",
            "constexpr uint32_t TB = get_compile_time_arg_val(4);",
            "constexpr uint32_t TB = 2048;",
        ),
    },
    "convolve_prefill": {
        # the per-head change of the factors is ignored
        "change": lambda ws: sub(
            ws / "src/tt_models/models/inkling2/ops/convolve.py",
            "            [rows, changes],\n",
            "            [rows, 0],\n",
        ),
    },
    "gemma_decode": {
        # streamed linears multiply at LoFi
        "fidelity": lambda ws: sub(
            ws / OPS / "dram_linear.py",
            'MM_FIDELITY = ("MM_FIDELITY", "MathFidelity::HiFi2")',
            'MM_FIDELITY = ("MM_FIDELITY", "MathFidelity::LoFi")',
        ),
    },
    "chip_sum_fix": {
        # only the hang fixed; the offsets stay rotated
        "offset": lambda ws: sub(
            ws / OPS / "chip_sum.py",
            "first + a * n] for a, c in enumerate(adders)}",
            "first + (a + 1) % ADDERS * n] for a, c in enumerate(adders)}",
        ),
    },
}
