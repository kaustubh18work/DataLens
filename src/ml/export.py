from __future__ import annotations

from io import BytesIO
import json
import pickle
import zipfile
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class LoadedClassificationModel:
    """Prediction adapter that restores original target labels after reload."""

    def __init__(self, pipeline: Any, classes: Sequence[Any]):
        self.pipeline = pipeline
        self.classes = list(classes)

    def predict(self, X):
        encoded = self.pipeline.predict(X)
        return [self.classes[int(value)] for value in encoded]

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)


def export_model_bundle(
    pipeline,
    model_name: str,
    task: str,
    metrics: dict,
    feature_columns: list[str],
    target_classes: Sequence[Any] | None = None,
) -> bytes:
    """Create a self-contained, versioned model bundle.

    For classification models, target classes are stored so a reloaded bundle
    returns the same business labels as the original training workflow rather
    than the internal integer encoding used by tree/boosting models.
    """
    out = BytesIO()
    metadata = {
        "model_name": model_name,
        "task": task,
        "metrics": metrics,
        "feature_columns": feature_columns,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "format": "DataLens model bundle v2",
        "target_encoding": "label_encoder" if target_classes is not None else None,
    }
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("model.pkl", pickle.dumps(pipeline, protocol=pickle.HIGHEST_PROTOCOL))
        if target_classes is not None:
            z.writestr("target_classes.json", json.dumps(_jsonable(list(target_classes)), indent=2))
        z.writestr("metadata.json", json.dumps(_jsonable(metadata), indent=2))
        z.writestr(
            "README.md",
            "# DataLens AI model bundle\n\n"
            "The bundle contains the complete preprocessing + model pipeline, metadata, "
            "and (for classification) the original target classes required for production inference.\n",
        )
    return out.getvalue()


def validate_model_bundle(bundle: bytes) -> dict:
    """Validate and load an exported bundle, including target decoding."""
    with zipfile.ZipFile(BytesIO(bundle)) as z:
        names = set(z.namelist())
        required = {"model.pkl", "metadata.json", "README.md"}
        missing = required - names
        if missing:
            raise ValueError(f"Model bundle is incomplete: missing {sorted(missing)}")
        metadata = json.loads(z.read("metadata.json"))
        pipeline = pickle.loads(z.read("model.pkl"))
        classes = None
        if metadata.get("target_encoding") == "label_encoder":
            if "target_classes.json" not in names:
                raise ValueError("Classification model bundle is missing target_classes.json")
            classes = json.loads(z.read("target_classes.json"))
            if not classes:
                raise ValueError("Classification model bundle contains no target classes")
            model = LoadedClassificationModel(pipeline, classes)
        else:
            model = pipeline
    return {"metadata": metadata, "model": model}
