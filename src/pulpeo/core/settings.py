"""Ajustes globales de la aplicación (``config/app.yaml``).

A diferencia de ``config/cameras/*.yaml`` (uno por cámara), este archivo define qué
funcionalidades están activas en todo el servidor. Permite desactivar sin borrar la
medición de velocidad de rebose (etapa E5, objetivo opcional OE8), para concentrar el
trimestre en la detección de pulpeo con aprendizaje profundo (OE1, OE3 y OE4).

Si el archivo no existe se usan los valores por defecto de este módulo.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_SETTINGS_PATH = Path("config/app.yaml")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FeaturesConfig(_Model):
    """Funcionalidades que se pueden encender o apagar sin tocar el código."""

    measurement: bool = Field(
        False,
        description="Medición de velocidad de rebose, labio, zonas, segmentación y tendencia "
                    ". Desactivada por defecto: es el objetivo opcional OE8.",
    )
    detection: bool = Field(
        True,
        description="Detección de pulpeo con CNN + modelo temporal. Sin un modelo "
                    "entrenado, la cámara informa «sin modelo» y no emite alarmas.",
    )
    labeling: bool = Field(
        True,
        description="Vista de etiquetado de clips grabados en el panel.",
    )


class LabelingConfig(_Model):
    """Vista de etiquetado de clips grabados."""

    clips_dir: str = Field(
        "data",
        description="Carpeta donde se buscan los clips (recursivo). Las etiquetas de cada video "
                    "se guardan junto a él: <video>.etiquetas.csv",
    )
    cache_dir: str = Field("data/.cache/etiquetado",
                           description="Índices, cuadros reducidos y miniaturas de cada clip")
    proxy_width: int = Field(960, ge=320, le=1920,
                             description="Ancho de los cuadros que se muestran al etiquetar [px]")
    thumb_step_s: float = Field(1.0, gt=0, le=30,
                                description="Una miniatura de la tira cada tantos segundos")


class DetectionConfig(_Model):
    """Detección de pulpeo en vivo."""

    model_dir: str = Field("models/actual",
                           description="Carpeta del modelo exportado (pulpeo model export)")
    precision: str = Field("f32", pattern="^(f32|bf16)$",
                           description="Precisión de OpenVINO en CPU (f32 = igual a PyTorch)")


class AppSettings(_Model):
    features: FeaturesConfig = FeaturesConfig()
    labeling: LabelingConfig = LabelingConfig()
    detection: DetectionConfig = DetectionConfig()


def load_app_settings(path: str | Path | None = DEFAULT_SETTINGS_PATH) -> AppSettings:
    """Lee los ajustes; si ``path`` es ``None`` o no existe, devuelve los valores por defecto."""
    if path is None or not Path(path).is_file():
        return AppSettings()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return AppSettings.model_validate(data)
