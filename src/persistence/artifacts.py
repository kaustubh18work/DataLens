from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import json

from src.core.hashing import sha256_bytes


@dataclass
class ArtifactRecord:
    artifact_id: str
    artifact_type: str
    path: str
    sha256: str
    created_at: str
    metadata: dict


class ArtifactStore:
    def __init__(self, root: str | Path = "artifacts"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "index.json"

        if not self.index.exists():
            self.index.write_text("[]", encoding="utf-8")

    @staticmethod
    def hash_bytes(data: bytes) -> str:
        """Return the canonical SHA-256 hash for source bytes."""
        return sha256_bytes(data)

    def save_bytes(
        self,
        data: bytes,
        artifact_type: str,
        filename: str,
        metadata: dict | None = None,
    ) -> ArtifactRecord:
        digest = self.hash_bytes(data)
        artifact_id = digest[:16]

        # Treat the supplied filename as an untrusted value. Only the
        # basename is allowed so artifact writes cannot escape the store root.
        safe_filename = Path(filename).name
        if not safe_filename or safe_filename in {".", ".."}:
            raise ValueError("Invalid artifact filename.")

        path = self.root / f"{artifact_id}_{safe_filename}"

        # Defense in depth: verify the resolved destination remains inside
        # the configured artifact root.
        root_resolved = self.root.resolve()
        path_resolved = path.resolve()
        try:
            path_resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError("Artifact path escapes the configured store root.") from exc

        path.write_bytes(data)

        record = ArtifactRecord(
            artifact_id=artifact_id,
            artifact_type=artifact_type,
            path=str(path),
            sha256=digest,
            created_at=datetime.now(timezone.utc).isoformat(),
            metadata=metadata or {},
        )

        records = json.loads(self.index.read_text(encoding="utf-8"))
        records.append(asdict(record))
        self.index.write_text(
            json.dumps(records, indent=2),
            encoding="utf-8",
        )

        return record

    def list(self) -> list[dict]:
        return json.loads(
            self.index.read_text(encoding="utf-8")
        )
