from dataclasses import dataclass, field
from typing import Any

@dataclass
class DatasetMetadata:
    name: str
    file_type: str
    rows: int
    columns: int
    metadata: dict[str, Any] = field(default_factory=dict)
