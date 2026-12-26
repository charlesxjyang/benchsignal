"""The key used to look up vendor and instrument names in the mapping dictionaries."""

import re
from typing import Any


def normalize_name(name: Any) -> str:
    """Normalize a name by lowering case and stripping punctuation."""
    if not isinstance(name, str):
        return ""
    return re.sub(r"[^\w\s]", "", name.lower().strip())
