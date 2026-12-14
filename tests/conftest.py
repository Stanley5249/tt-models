import pytest

from tt_models.common.mesh import open_n300


# One mesh per module: opening one takes about 3 s. Tests that keep traces or KV until
# the mesh closes, such as test_device.py, define a mesh per test instead.
@pytest.fixture(scope="module")
def mesh():
    with open_n300() as m:
        yield m


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("server", "the serve checks, `-m server`")
    group.addoption("--serve-url", default="http://127.0.0.1:8000")
    group.addoption("--serve-model", default="gemma4", help="the served model name")
