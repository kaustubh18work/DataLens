from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import json


@dataclass
class ModelRecord:
    model_id: str
    name: str
    task: str
    version: int
    metrics: dict
    artifact_path: str
    created_at: str


class ModelRegistry:
    def __init__(self, path: str | Path = "models/registry.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def register(
        self,
        name: str,
        task: str,
        metrics: dict,
        artifact_path: str,
    ) -> ModelRecord:
        records = json.loads(self.path.read_text(encoding="utf-8"))
        versions = [r["version"] for r in records if r["name"] == name]
        version = max(versions, default=0) + 1
        model_id = f"{name.lower().replace(' ', '-')}-v{version}"

        record = ModelRecord(
            model_id=model_id,
            name=name,
            task=task,
            version=version,
            metrics=metrics,
            artifact_path=artifact_path,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        records.append(asdict(record))
        self.path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        return record

    def list(self) -> list[dict]:
        return json.loads(self.path.read_text(encoding="utf-8"))
