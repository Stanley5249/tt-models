"""Check the installed Pixi environment without opening a device."""

import sys
from importlib.metadata import distribution, version
from pathlib import Path


def test_ttnn_matches_native_release() -> None:
    native = Path(sys.prefix) / "conda-meta"
    assert list(native.glob(f"tt-metal-{version('ttnn')}-*.json")), (
        "Install TTNN and tt-metal from the same release"
    )


def test_triage_dependencies() -> None:
    # The wheel ships these pins separately from its package metadata.
    pins = (
        distribution("ttnn")
        .locate_file("triage/requirements.txt")
        .read_text()
        .splitlines()
    )
    installed = {
        f"{name}=={version(name)}" for name in ("tt-exalens", "tt-umd", "pycapnp")
    }
    assert installed <= set(pins), (
        f"Check the Pixi pins against TTNN's triage dependencies: {pins}"
    )
