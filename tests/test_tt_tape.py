"""tt-tape: comparison and tapes on the host, and recording, lockstep and replay on the card."""

from pathlib import Path

import pytest
import torch
import ttnn

from tt_tape.compare import Check, Diff, localize, measure
from tt_tape.explain import assert_close, explain
from tt_tape.tap import Event, Recorder, Tensor, _compact, _patch
from tt_tape.tape import Tape, Writer

# -- host --------------------------------------------------------------------------


def test_equal_nans_are_equal():
    a = torch.tensor([1.0, float("nan"), 3.0])
    assert measure("x", [a], [a.clone()]).exact


def test_measure_finds_the_first_change_and_its_chip():
    a = torch.zeros(2, 3)
    b = a.clone()
    b[1, 2] = 0.5
    diff = measure("x", [a, a], [a, b])
    assert (diff.exact, diff.changed, diff.where) == (False, 1, [1, 1, 2])


def test_other_shapes_never_count_as_equal():
    diff = measure("x", [torch.zeros(2)], [torch.zeros(3)])
    assert not diff.shape
    assert Check().bad(diff)


def test_a_nan_error_is_bad():
    assert Check(tol=1.0).bad(Diff("x", exact=False, rel=float("nan")))


def test_a_root_has_equal_inputs_and_another_output():
    event = Event(0, "op", "f", "", [])
    event.diff = [Diff("in0", exact=True), Diff("out0", exact=False, rel=1.0)]
    assert Check().diverges(event)
    event.diff[0] = Diff("in0", exact=False, rel=1.0)
    assert not Check().diverges(event)
    event.diff[0] = Diff("in0", exact=False, rel=1.0, note="weight a in place of b")
    assert Check().diverges(event)


def test_block_floats_keep_their_values_in_bfloat16():
    x = torch.tensor([1.5, -0.25, 3.0])
    assert _compact(x).dtype == torch.bfloat16
    assert _compact(torch.tensor([1.0 + 2**-20])).dtype == torch.float32
    assert _compact(torch.tensor([7], dtype=torch.uint32)).dtype == torch.int64


def test_a_patch_holds_only_the_changed_elements():
    old = [torch.zeros(4, 4)]
    new = [old[0].clone()]
    new[0][2, 1] = 5
    index, values = _patch(old, new) or []
    assert index.tolist() == [9]
    assert values.tolist() == [5.0]
    assert _patch(old, [old[0].clone()]) is None


def _event(tape: Writer, index: int, value: float, op: str = "ttnn.add") -> None:
    event = Event(index, op, "model.py:layer", "visit 0", ["model.py:3:layer"])
    out = Tensor("out0", [2], "BFLOAT16", "TILE", "L1", 64 + index, 1)
    out.value = [torch.tensor([value, 0.0])]
    event.outputs = [out]
    tape.add(event)


def test_offline_diff_finds_the_first_op_that_parts(tmp_path: Path):
    for name, values in (("a", [1.0, 2.0, 3.0]), ("b", [1.0, 2.5, 3.0])):
        writer = Writer(tmp_path / name)
        for n, v in enumerate(values):
            _event(writer, n, v)
        writer.close({})
    finding = localize(Tape(tmp_path / "a"), Tape(tmp_path / "b"), Check())
    assert finding.root is not None
    assert finding.root.index == 1


def test_an_inserted_op_does_not_shift_the_comparison(tmp_path: Path):
    writer = Writer(tmp_path / "a")
    for n, v in enumerate([1.0, 2.0]):
        _event(writer, n, v)
    writer.close({})
    writer = Writer(tmp_path / "b")
    _event(writer, 0, 1.0)
    _event(writer, 1, 9.0, op="ttnn.multiply")
    _event(writer, 2, 2.0)
    writer.close({})
    finding = localize(Tape(tmp_path / "a"), Tape(tmp_path / "b"), Check())
    assert finding.root is None
    assert finding.extra == ["ttnn.multiply @ model.py:layer [visit 0]"]


# -- device ------------------------------------------------------------------------


def step(x: ttnn.Tensor, wrong: bool = False) -> ttnn.Tensor:
    """Three ops, of which the second can be wrong."""
    y = ttnn.multiply(x, 2.0)
    y = ttnn.add(y, 1.5 if wrong else 1.0)
    return ttnn.multiply(y, y)


@pytest.mark.device
def test_lockstep_names_only_the_wrong_op(mesh: ttnn.MeshDevice, tmp_path: Path):
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    with Recorder(Writer(tmp_path / "base")):
        step(x)
    base = Tape(tmp_path / "base")
    assert [e.op for e in base.events] == ["ttnn.multiply", "ttnn.add", "ttnn.multiply"]
    with Recorder(Writer(tmp_path / "same"), base, Check(stop=False)) as again:
        step(x)
    assert again.first is None
    with Recorder(
        Writer(tmp_path / "wrong"), base, Check(stop=False), lockstep=True
    ) as wrong:
        step(x, wrong=True)
    assert [e.op for e in wrong.diverged] == ["ttnn.add"]


# -- explain -----------------------------------------------------------------------


def _expected() -> torch.Tensor:
    return torch.randn(2, 1, 64, 256, generator=torch.Generator().manual_seed(0))


def test_explain_finds_a_tile_in_the_wrong_place():
    want = _expected()
    got = want.clone()
    got[..., 32:64, 64:96] = want[..., 32:64, 32:64]
    text = explain(got, want).text()
    assert "tile (r, c) holds (r+0, c-1)" in text
    assert "       1 ..>....." in text


def test_explain_finds_unwritten_tiles_of_one_chip():
    want = _expected()
    got = want.clone()
    got[1, ..., 192:] = 7.0
    text = explain(got, want).text()
    assert "4 one value in the whole tile" in text
    assert "right in planes 0 of 2" in text


def test_explain_finds_wrong_faces_and_factors():
    want = _expected()
    got = want.clone()
    got[..., 16:32, :] = 0
    assert "only faces [2, 3] differ" in explain(got, want).text()
    assert "1.25 times" in explain(want * 1.25, want).text()


def test_explain_accepts_rounding():
    want = _expected()
    assert explain(want.to(torch.bfloat16).float(), want).ok
    got = want.clone()
    got[0, 0, 5, 7] = float("nan")
    with pytest.raises(AssertionError, match="NaN"):
        assert_close(got, want)


def test_explain_finds_a_factor_per_row():
    x = _expected()[:1]
    want = x * torch.rsqrt(x.square().mean(-1, keepdim=True))
    wrong = x.square().mean(-1, keepdim=True)
    wrong[..., 16:32, :] *= 4
    wrong[..., 32:, :] *= 9
    text = explain(x * torch.rsqrt(wrong), want).text()
    assert "each wrong row is the expected row times a factor of its own" in text
    assert "rows 16-23: 0.5;" in text
