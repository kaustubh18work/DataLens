from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
import json


@dataclass
class LineageEvent:
    dataset_id: str
    stage: str
    action: str
    input_reference: str | None
    output_reference: str | None
    parameters: dict
    timestamp: str


class LineageStore:
    def __init__(self, path: str | Path = "data/lineage.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def record(
        self,
        dataset_id: str,
        stage: str,
        action: str,
        input_reference: str | None = None,
        output_reference: str | None = None,
        parameters: dict | None = None,
    ) -> None:
        events = json.loads(self.path.read_text(encoding="utf-8"))
        events.append(asdict(LineageEvent(
            dataset_id=dataset_id,
            stage=stage,
            action=action,
            input_reference=input_reference,
            output_reference=output_reference,
            parameters=parameters or {},
            timestamp=datetime.now(timezone.utc).isoformat(),
        )))
        self.path.write_text(json.dumps(events, indent=2), encoding="utf-8")

    def history(self, dataset_id: str) -> list[dict]:
        events = json.loads(self.path.read_text(encoding="utf-8"))
        return [e for e in events if e["dataset_id"] == dataset_id]
