"""Registro de experimentos en MLflow, local (informe de fase 2: datos locales).

Los experimentos quedan en ``models/mlflow.db`` (SQLite) y sus archivos en ``models/mlartifacts``.
Para verlos: ``mlflow ui --backend-store-uri sqlite:///models/mlflow.db`` y abrir
http://127.0.0.1:5000. Si MLflow no está instalado, el registro se omite sin error.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)
EXPERIMENT = "pulpeo"
TRACKING_URI = "sqlite:///models/mlflow.db"


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = v
    return out


def log_run(run_name: str, params: dict, metrics: dict, artifacts: list[Path] = ()) -> None:
    try:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow
    except ImportError:
        return
    try:
        Path("models").mkdir(exist_ok=True)
        mlflow.set_tracking_uri(TRACKING_URI)
        if mlflow.get_experiment_by_name(EXPERIMENT) is None:
            mlflow.create_experiment(EXPERIMENT,
                                     artifact_location=Path("models/mlartifacts").resolve()
                                     .as_uri())
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: (json.dumps(v, ensure_ascii=False)[:500]
                                   if isinstance(v, (dict, list)) else v)
                               for k, v in params.items()})
            mlflow.log_metrics(_flat(metrics))
            for a in artifacts:
                if Path(a).is_file():
                    mlflow.log_artifact(str(a))
    except Exception as exc:  # el registro nunca debe hacer fallar un entrenamiento
        log.warning("No se pudo registrar en MLflow: %s", exc)
