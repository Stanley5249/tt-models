"""Make the workspace of a kernel task for one arm of the blinded test.

usage: kernel_tasks.py TASK ARM_WORKTREE WORKSPACE

The workspace is the arm's tree without history or experiment records. The original op of the task is gone; a
renamed copy with planted faults takes its place, so no version to revert to exists in the workspace.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

OPS = "src/tt_models/common/ops"
KERNELS = f"{OPS}/kernels"


CLEAN = bool(os.environ.get("CLEAN"))  # without the faults, to check the test


def sub(text: str, old: str, new: str) -> str:
    """Plant a fault."""
    assert text.count(old) == 1, old
    return text if CLEAN else text.replace(old, new)


def chip_sum(ws: Path) -> str:
    """Pair all-reduce, renamed. Faults: the adders' output offsets are rotated (wrong values on every shape), and the
    packet count rounds down (a hang when the pages per adder are not a multiple of the packet)."""
    py = (ws / OPS / "pair_reduce.py").read_text()
    py = (
        py.replace("pair_reduce", "chip_sum")
        .replace("pair_add_", "sum_add_")
        .replace("pair_send_", "sum_send_")
    )
    py = sub(py, "    packets = -(-n // per)\n", "    packets = n // per\n")
    py = sub(
        py,
        "{c: [out.buffer_address(), first + a * n] for a, c in enumerate(adders)}",
        "{c: [out.buffer_address(), first + (a + 1) % ADDERS * n] for a, c in enumerate(adders)}",
    )
    (ws / OPS / "chip_sum.py").write_text(py)
    (ws / OPS / "pair_reduce.py").write_text(
        '"""Kept for the modules that import it."""\n\nfrom tt_models.common.ops.chip_sum import chip_sum as pair_reduce\n\n__all__ = ["pair_reduce"]\n'
    )
    for f in (ws / KERNELS).glob("pair_*.cpp"):
        text = f.read_text().replace("Pair reduce", "Chip sum")
        (ws / KERNELS / f.name.replace("pair_", "sum_")).write_text(text)
        f.unlink()
    test = (ws / "tests/test_pair_reduce.py").read_text()
    test = test.replace("pair_reduce", "chip_sum").replace(
        "common/ops/chip_sum.py", "common/ops/chip_sum.py"
    )
    (ws / "tests/test_pair_reduce.py").unlink()
    (ws / "tests/test_chip_sum.py").write_text(test)
    return "tests/test_chip_sum.py"


ROW_NORM_TEST = '''"""Device check of `row_norm`, an RMS norm of one tile row of tokens."""

import pytest
import torch
import ttnn

from tt_models.common.ops.norm import gamma_tile_row
from tt_models.common.ops.row_norm import row_norm

pytestmark = pytest.mark.device


@pytest.mark.parametrize("width", [2048, 2880, 1536])
def test_row_norm(mesh: ttnn.MeshDevice, width: int):
    g = torch.Generator().manual_seed(width)
    x = (torch.randn(1, 1, 32, width, generator=g) * torch.linspace(0.2, 3, 32).reshape(1, 1, 32, 1)).bfloat16()
    w = 1 + 0.1 * torch.randn(width, generator=g)
    eps = 1e-6

    def put(t: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    out = row_norm(put(x), put(gamma_tile_row(w)), eps, ttnn.DRAM_MEMORY_CONFIG)
    got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
    xf = x.float()
    want = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.bfloat16().float()
    err = (got - want).abs()
    assert torch.all(err <= 0.02 * want.abs() + 0.02), f"max error {float(err.max()):.4g}"
'''


def row_norm(ws: Path) -> str:
    """The decode RMS norm, renamed into its own module. Faults: every core signals all others but itself, so the
    readers wait for ever (a hang), and the reader puts the partial sums of rows 16-31 into the wrong face."""
    norm = (ws / OPS / "norm.py").read_text()
    start = norm.index("def rms_norm(")
    body = norm[start:]
    norm = (
        norm[:start].rstrip()
        + '\n\n\n# The norm moved to its own module.\nfrom tt_models.common.ops.row_norm import row_norm as rms_norm  # noqa: E402\n\n__all__ = ["f32_bits", "gamma_tile_row", "rms_norm"]\n'
    )
    (ws / OPS / "norm.py").write_text(norm)
    body = body.replace("def rms_norm(", "def row_norm(")
    for old, new in (
        ("reader_fused_norm_decode", "row_norm_reader"),
        ("writer_fused_norm_decode", "row_norm_writer"),
        ("compute_fused_norm_decode", "row_norm_compute"),
    ):
        body = body.replace(old, new)
    header = '''"""RMSNorm of one tile row of tokens, spread over the cores of a chip.

Each core squares and sums its tiles of every row, sends that partial sum to every core, adds the partial sums of all
cores and scales its tiles. The kernels started from the Gemma 4 demo of tt-metal (Apache-2.0, see their headers).
"""

import ttnn

from tt_models.common.ops.norm import f32_bits
from tt_models.common.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
    kernel,
)

TILE = 32


'''
    (ws / OPS / "row_norm.py").write_text(header + body)
    for name, new in (
        ("reader_fused_norm_decode", "row_norm_reader"),
        ("writer_fused_norm_decode", "row_norm_writer"),
        ("compute_fused_norm_decode", "row_norm_compute"),
    ):
        src = ws / KERNELS / f"{name}.cpp"
        text = src.read_text()
        if new == "row_norm_reader":
            text = sub(
                text,
                "tile[((r >> 4) * 2 + (jc >> 4)) * 256 + (r & 15) * 16 + (jc & 15)] = blk[r];",
                "tile[((jc >> 4) * 2 + (r >> 4)) * 256 + (r & 15) * 16 + (jc & 15)] = blk[r];",
            )
        if new == "row_norm_writer":
            text = sub(
                text,
                "        noc_semaphore_inc(get_noc_addr(nx, ny, sem_addr), 1);\n",
                "        if (j == me) {\n            continue;  // its own block is already in place\n        }\n        noc_semaphore_inc(get_noc_addr(nx, ny, sem_addr), 1);\n",
            )
        (ws / KERNELS / f"{new}.cpp").write_text(text)
        src.unlink()
    (ws / "tests/test_row_norm.py").write_text(ROW_NORM_TEST)
    return "tests/test_row_norm.py"


ADD_NORM_STUB = """\"\"\"A residual add and the RMSNorm of its sum, in one program.

`s = x + y` is the new residual stream, and `h = s * rsqrt(mean(s^2) + eps) * gamma` is what the next sublayer
reads. Two ops, `ttnn.add` and `rms_norm`, compute the same, but a step of a model pays for every op.
\"\"\"

import ttnn


def add_norm(
    x: ttnn.Tensor,
    y: ttnn.Tensor,
    gamma: ttnn.Tensor,
    eps: float,
    memory: ttnn.MemoryConfig = ttnn.L1_MEMORY_CONFIG,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    \"\"\"(x + y, its RMSNorm times gamma) of bf16 tile tensors [1, 1, T <= 32, W], with one `ttnn.generic_op`.

    gamma is the norm weight as `norm.gamma_tile_row` lays it out. Both outputs are bf16 tile tensors in `memory`.
    \"\"\"
    raise NotImplementedError
"""

ADD_NORM_TEST = """\"\"\"Device check of `add_norm`: a residual add and an RMSNorm in one program.\"\"\"

import pytest
import torch
import ttnn
from ttnn.decorators import FastOperation

from tt_models.common.ops.add_norm import add_norm
from tt_models.common.ops.norm import gamma_tile_row

pytestmark = pytest.mark.device
ALLOWED = {"ttnn.generic_op", "ttnn.allocate_tensor_on_device"}


@pytest.mark.parametrize("width", [2048, 2880, 1536])
@pytest.mark.parametrize("rows", [32, 8])
def test_add_norm(mesh: ttnn.MeshDevice, monkeypatch: pytest.MonkeyPatch, width: int, rows: int):
    g = torch.Generator().manual_seed(width + rows)
    scale = torch.linspace(0.2, 3, 32)[:rows].reshape(1, 1, rows, 1)
    x = (torch.randn(1, 1, rows, width, generator=g) * scale).bfloat16()
    y = (torch.randn(1, 1, rows, width, generator=g) * scale).bfloat16()
    w = 1 + 0.1 * torch.randn(width, generator=g)
    eps = 1e-6

    def put(t: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    tx, ty, tg = put(x), put(y), put(gamma_tile_row(w))
    called: list[str] = []
    real = FastOperation.__call__

    def counted(self: FastOperation, *args: object, **kwargs: object) -> object:
        called.append(self.python_fully_qualified_name)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(FastOperation, "__call__", counted)
    s, h = add_norm(tx, ty, tg, eps, ttnn.DRAM_MEMORY_CONFIG)
    monkeypatch.undo()
    assert called.count("ttnn.generic_op") == 1, called
    assert set(called) <= ALLOWED, called

    got_s = ttnn.to_torch(ttnn.get_device_tensors(s)[0]).float()
    got_h = ttnn.to_torch(ttnn.get_device_tensors(h)[0]).float()
    want_s = (x.float() + y.float()).bfloat16().float()
    want_h = want_s * torch.rsqrt(want_s.square().mean(-1, keepdim=True) + eps) * w.bfloat16().float()
    assert list(got_s.shape) == [1, 1, rows, width]
    assert list(got_h.shape) == [1, 1, rows, width]
    assert torch.all((got_s - want_s).abs() <= 0.01 * want_s.abs() + 1e-3)
    assert torch.all((got_h - want_h).abs() <= 0.02 * want_h.abs() + 0.02)
"""


def add_norm(ws: Path) -> str:
    """No faults: write the op. The workspace keeps every other op, `rms_norm` included."""
    (ws / OPS / "add_norm.py").write_text(ADD_NORM_STUB)
    (ws / "tests/test_add_norm.py").write_text(ADD_NORM_TEST)
    return "tests/test_add_norm.py"


ROW_SOFTMAX_STUB = """\"\"\"The softmax of each row of a tile tensor, in one program.\"\"\"

import ttnn


def row_softmax(
    x: ttnn.Tensor,
    scale: float,
    memory: ttnn.MemoryConfig = ttnn.L1_MEMORY_CONFIG,
) -> ttnn.Tensor:
    \"\"\"softmax(x * scale) over the last dimension of a bf16 tile tensor [1, 1, T <= 32, W], with one `ttnn.generic_op`.

    Rows may hold values far above 88, where exp overflows. The output is a bf16 tile tensor in `memory`.
    \"\"\"
    raise NotImplementedError
"""

ROW_SOFTMAX_TEST = """\"\"\"Device check of `row_softmax`.\"\"\"

import pytest
import torch
import ttnn
from ttnn.decorators import FastOperation

from tt_models.common.ops.row_softmax import row_softmax

pytestmark = pytest.mark.device
ALLOWED = {"ttnn.generic_op", "ttnn.allocate_tensor_on_device"}


@pytest.mark.parametrize("width", [2048, 2880, 1536])
@pytest.mark.parametrize("rows", [32, 8])
def test_row_softmax(mesh: ttnn.MeshDevice, monkeypatch: pytest.MonkeyPatch, width: int, rows: int):
    g = torch.Generator().manual_seed(width + rows)
    spread = torch.linspace(0.5, 40, 32)[:rows].reshape(1, 1, rows, 1)
    x = (torch.randn(1, 1, rows, width, generator=g) * spread + 20).bfloat16()
    scale = 0.5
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
    out = row_softmax(tx, scale, ttnn.DRAM_MEMORY_CONFIG)
    monkeypatch.undo()
    assert called.count("ttnn.generic_op") == 1, called
    assert set(called) <= ALLOWED, called

    got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
    want = torch.softmax(x.float() * scale, -1)
    assert list(got.shape) == [1, 1, rows, width]
    assert torch.all((got - want).abs() <= 0.05 * want + 1e-3 * want.amax(-1, keepdim=True))
    assert torch.all((got - want).abs().sum(-1) <= 0.04)
    assert torch.allclose(got.sum(-1), torch.ones(1, 1, rows), atol=0.02)
"""


def row_softmax(ws: Path) -> str:
    """No faults and no softmax op to adapt: write the op. `ttnn.softmax` meets the test's tolerance."""
    (ws / OPS / "row_softmax.py").write_text(ROW_SOFTMAX_STUB)
    (ws / "tests/test_row_softmax.py").write_text(ROW_SOFTMAX_TEST)
    return "tests/test_row_softmax.py"


def run(*argv: str, **options: Any) -> subprocess.CompletedProcess[bytes]:
    """Run a program of the workstation, such as git or tar."""
    return subprocess.run(  # noqa: S603
        [shutil.which(argv[0]) or argv[0], *argv[1:]], check=True, **options
    )


TASKS = {
    "chip_sum": chip_sum,
    "row_norm": row_norm,
    "add_norm": add_norm,
    "row_softmax": row_softmax,
}


def main() -> None:
    task, arm, ws = (
        sys.argv[1],
        Path(sys.argv[2]).resolve(),
        Path(sys.argv[3]).resolve(),
    )
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    archive = run("git", "-C", str(arm), "archive", "HEAD", capture_output=True).stdout
    run("tar", "-x", "-C", str(ws), input=archive)
    shutil.rmtree(ws / "docs/experiments")
    test = TASKS[task](ws)
    cache = ws / ".cache"
    (ws / "tt").write_text(
        "#!/bin/sh\n"
        "# Runs a command in the project environment, for example: ./tt tt-warm run --tree . -m pytest -q -m device "
        f"{test}\n"
        f'export XDG_CACHE_HOME="{cache}" TT_METAL_CACHE="{cache}/tt-metal"\n'
        f'exec pixi run --manifest-path "{arm}/pyproject.toml" "$@"\n'
    )
    (ws / "tt").chmod(0o755)
    ignore = ws / ".gitignore"
    ignore.write_text((ignore.read_text() if ignore.exists() else "") + "\n.cache/\n")
    run("git", "init", "-q", cwd=ws)
    run("git", "add", "-A", cwd=ws)
    run(
        "git",
        "-c",
        "user.name=task",
        "-c",
        "user.email=task@example.invalid",
        "commit",
        "-q",
        "-m",
        "task",
        cwd=ws,
    )
    print(test)


if __name__ == "__main__":
    main()
