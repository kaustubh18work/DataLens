from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
from typing import Any

from src.core.hashing import sha256_bytes


@dataclass
class DatasetRecord:
    dataset_id: str
    name: str
    file_type: str
    rows: int
    columns: int
    columns_list: list[str]
    created_at: str
    source_hash: str
    version: int
    quality_score: float | None = None
    description: str = ""


class DataCatalog:
    def __init__(self, path: str | Path = "data/catalog.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _read(self) -> list[dict[str, Any]]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, records: list[dict[str, Any]]) -> None:
        self.path.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")

    @staticmethod
    def hash_bytes(data: bytes) -> str:
        return sha256_bytes(data)

    def register(
        self,
        name: str,
        file_type: str,
        rows: int,
        columns: list[str],
        source_bytes: bytes,
        quality_score: float | None = None,
        description: str = "",
    ) -> DatasetRecord:
        records = self._read()
        dataset_id = sha256_bytes(
            f"{name}:{self.hash_bytes(source_bytes)}".encode()
        )[:16]

        previous = [
            r for r in records
            if r["name"] == name
        ]
        version = max((r["version"] for r in previous), default=0) + 1

        record = DatasetRecord(
            dataset_id=dataset_id,
            name=name,
            file_type=file_type,
            rows=rows,
            columns=len(columns),
            columns_list=columns,
            created_at=datetime.now(timezone.utc).isoformat(),
            source_hash=self.hash_bytes(source_bytes),
            version=version,
            quality_score=quality_score,
            description=description,
        )
        records.append(asdict(record))
        self._write(records)
        return record

    def list(self) -> list[dict[str, Any]]:
        return self._read()

    def get(self, dataset_id: str) -> dict[str, Any] | None:
        return next((r for r in self._read() if r["dataset_id"] == dataset_id), None)
