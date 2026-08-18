from __future__ import annotations

import os
import re


def get_secret(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    if value is None:
        return None
    return value.strip()


def validate_filename(filename: str) -> str:
    """
    Return a safe basename. User-controlled filenames must never be used
    directly as filesystem paths.
    """
    name = os.path.basename(filename)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    if not name or name in {".", ".."}:
        raise ValueError("Invalid filename.")
    return name


def is_safe_sql(sql: str) -> bool:
    normalized = sql.strip().lower()
    if not (normalized.startswith(("select", "with"))):
        return False

    forbidden = [
        "insert ", "update ", "delete ", "drop ", "alter ", "create ",
        "attach ", "copy ", "install ", "load ", "pragma ", "export ",
        "import ", "call ", "execute ",
    ]
    return not any(token in normalized for token in forbidden)
