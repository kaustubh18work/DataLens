from __future__ import annotations

from pathlib import Path


def _mlflow():
    try:
        import mlflow
        return mlflow
    except ImportError as exc:
        raise RuntimeError("MLflow is not installed. Install project dependencies first.") from exc


def start_experiment(name: str, tracking_dir: str = "mlruns") -> None:
    mlflow = _mlflow()
    Path(tracking_dir).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(Path(tracking_dir).resolve().as_uri())
    mlflow.set_experiment(name)


def log_result(model_name: str, metrics: dict, params: dict | None = None):
    mlflow = _mlflow()
    with mlflow.start_run(run_name=model_name):
        if params:
            mlflow.log_params(params)
        mlflow.log_metrics({
            k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float)) and v is not None
        })
