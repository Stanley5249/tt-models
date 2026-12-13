import pytest

from tt_models.common.mesh import open_n300


# One mesh per module: opening one takes about 3 s. Tests that keep traces or KV until
# the mesh closes, such as test_device.py, define a mesh per test instead.
@pytest.fixture(scope="module")
def mesh():
    with open_n300() as m:
        yield m
