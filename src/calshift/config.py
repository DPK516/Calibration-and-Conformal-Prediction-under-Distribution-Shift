"""Configuration loading."""
from __future__ import annotations

from pathlib import Path
from typing import Union

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Union[str, Path, None] = None) -> dict:
    """Load a YAML experiment configuration (defaults to ``configs/default.yaml``)."""
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
