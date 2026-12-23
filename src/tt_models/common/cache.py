"""Where packed weights, reference logits and other results that can be made again are kept."""

import os
from pathlib import Path

CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tt-models"
