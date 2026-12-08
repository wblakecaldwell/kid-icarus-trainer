"""Reads the numbers the foundation code uses from rules/constants.yaml."""

from functools import lru_cache
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=None)
def _constants():
    text = (REPO / "rules" / "constants.yaml").read_text()
    return yaml.safe_load(text)["constants"]


def constant(name):
    """The value recorded for a constant; a missing name is an error."""
    return _constants()[name]["value"]
