"""The engine of Inkling 2 Mini, with the real checkpoint."""

import numpy as np
import pytest

from tt_models.common.mesh import open_n300
from tt_models.common.speculation import Sampling
from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.engine import Engine, Row
from tt_models.models.inkling2.model import Inkling2

pytestmark = pytest.mark.device
LANES = 4


def test_warm_up_compiles_everything() -> None:
    """A replay can overwrite a program that was compiled after the recording."""
    sampling = Sampling(1.0, 64, 1.0, 1)
    ids = np.random.default_rng(0).integers(1000, 50000, 1000).astype(np.int32)
    with open_n300(trace_region_size=400 << 20) as mesh:
        model = Inkling2(mesh, Checkpoint(), lanes=LANES, max_tokens=2048, drafter=True)
        model.reserve_all()
        engine = Engine(model)
        engine.warm_up()
        programs = mesh.num_program_cache_entries()
        for lane in range(LANES):
            engine.start(lane, ids[:0])
            engine.read(lane, ids[: 1000 - 333 * lane])
        for count in range(1, LANES + 1):
            lanes = range(count)
            engine.step([Row(x, [5], 0, sampling) for x in lanes])
            drafts = engine.draft(dict.fromkeys(lanes, (6, sampling)))
            engine.step([Row(x, [6, *d], len(d), sampling) for x, d in drafts.items()])
            results = engine.step([Row(x, [7], 0, None) for x in lanes])
            for lane, result in enumerate(results):
                assert result.logits is not None
                assert result.logits.shape == (1, model.cfg.unpadded_vocab_size)
                engine.accept(lane, [8])
        engine.close()
        assert mesh.num_program_cache_entries() == programs
