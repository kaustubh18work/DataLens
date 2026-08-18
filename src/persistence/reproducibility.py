from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path


def environment_fingerprint() -> dict:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def save_run_manifest(
    path: str | Path,
    dataset_hash: str,
    config: dict,
    outputs: list[str],
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "dataset_hash": dataset_hash,
        "config_hash": config_hash(config),
        "config": config,
        "environment": environment_fingerprint(),
        "outputs": outputs,
    }

    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path
