"""Give every version of a kernel a path of its own.

tt-metal finds built kernels by the path of their source, and a live process never reads a kernel binary twice. So an
edited kernel needs a new path, and equal kernels in two worktrees need the same one. The path here names the contents
of the source and of every local header that it includes.
"""

import hashlib
import os
import re
import tempfile
from pathlib import Path

INCLUDE = re.compile(
    rb'^[ \t]*#[ \t]*include[ \t]+(?:"([^"\n]+)"|(<)|(\S))', re.MULTILINE
)


def store() -> Path:
    """The folder of all versions."""
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "tt-warm" / "kernels"


def closure(source: Path) -> dict[Path, bytes]:
    """The source and the local files that it can include, whatever its defines select."""
    found: dict[Path, bytes] = {}
    waiting = [source]
    while waiting:
        path = waiting.pop()
        if path in found:
            continue
        found[path] = path.read_bytes()
        for name, _system, macro in INCLUDE.findall(found[path]):
            if macro:
                # The name of the file is not known here, so any neighbor may be it.
                waiting += [p for p in path.parent.iterdir() if p.is_file()]
            elif (
                name and (target := _normal(path.parent / os.fsdecode(name))).is_file()
            ):
                waiting.append(target)
    return found


def freeze(source: Path) -> Path:
    """Copy a kernel with its local headers to the folder that its contents name."""
    files = closure(_normal(source))
    root = Path(os.path.commonpath([p.parent for p in files]))
    digest = hashlib.blake2b(digest_size=16)
    for path, data in sorted(files.items()):
        for part in (os.fsencode(path.relative_to(root)), data):
            digest.update(len(part).to_bytes(8, "little") + part)
    target = store() / digest.hexdigest()
    if not target.exists():
        store().mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=store()) as scratch:
            copy = Path(scratch) / "copy"
            for path, data in files.items():
                file = copy / path.relative_to(root)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
                file.chmod(0o444)
            try:
                copy.rename(target)
            except OSError:
                if (
                    not target.exists()
                ):  # else another process was faster, with the same contents
                    raise
    return target / _normal(source).relative_to(root)


def _normal(path: Path) -> Path:
    """Without `..`, which would name one file twice."""
    return Path(os.path.normpath(path))
