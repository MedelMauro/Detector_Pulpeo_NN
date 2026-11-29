"""Configuración del registro de eventos de pulpeo (``config/eventos.yaml``).

A diferencia de ``config/app.yaml``, este archivo lo edita el panel (menú «Configuración de
eventos») y los cambios se aplican en caliente, sin reiniciar ``pulpeo serve``. Si no existe,
se usan los valores por defecto de este módulo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

EVENTS_FILE = "eventos.yaml"


class EventsConfig(BaseModel):
    """Qué se guarda cuando el sistema detecta un pulpeo, y cuánto espacio puede ocupar."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(True, description="Guardar eventos (automáticos y manuales)")
    dir: str = Field("data/eventos", description="Carpeta de los eventos (no editable en el panel)")
    pre_s: float = Field(5.0, ge=0, le=30, description="Segundos guardados antes del pulpeo")
    post_s: float = Field(5.0, ge=0, le=30, description="Segundos guardados después del pulpeo")
    max_event_s: float = Field(60.0, ge=10, le=300,
                               description="Duración máxima de un evento; si se supera, se cierra")
    fps_max: float = Field(10.0, ge=0, le=60,
                           description="Tope de cuadros por segundo guardados (0 = todos)")
    jpeg_quality: int = Field(90, ge=50, le=100,
                              description="Calidad JPEG si la fuente no entrega JPEG original")
    save_uncertain: bool = Field(True, description="Guardar también los casos dudosos")
    uncertain_threshold: float = Field(
        0.5, gt=0, lt=1,
        description="Probabilidad de pulpeo desde la que un caso se considera dudoso")
    manual_s: float = Field(10.0, ge=1, le=30,
                            description="Segundos previos que guarda el botón «Marcar pulpeo»")
    include_file_sources: bool = Field(
        True, description="Guardar eventos también de cámaras de archivo (videos grabados). "
                          "Solo en la primera pasada del video: al repetirse no se duplican")
    max_size_gb: float = Field(5.0, ge=0.1, le=10_000,
                               description="Espacio máximo de la carpeta de eventos [GB]")
    when_full: Literal["sobrescribir", "detener"] = Field(
        "sobrescribir",
        description="Al llegar al máximo: borrar los eventos más antiguos o dejar de guardar")
    protect_validated: bool = Field(
        True, description="Al sobrescribir, no borrar los eventos ya revisados (son datos de "
                          "entrenamiento)")

    @model_validator(mode="after")
    def _check(self) -> EventsConfig:
        if self.pre_s + self.post_s >= self.max_event_s:
            raise ValueError("pre_s + post_s debe ser menor que max_event_s")
        return self

    @property
    def buffer_s(self) -> float:
        """Segundos que debe cubrir el búfer en memoria de cada cámara."""
        return max(self.pre_s, self.manual_s) + 1.0

    @property
    def max_bytes(self) -> int:
        return int(self.max_size_gb * 1024**3)


def events_config_path(config_dir: str | Path) -> Path:
    """``config/eventos.yaml`` junto a la carpeta de cámaras (``config/cameras``)."""
    return Path(config_dir).parent / EVENTS_FILE


def load_events_config(path: str | Path) -> EventsConfig:
    path = Path(path)
    if not path.is_file():
        return EventsConfig()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return EventsConfig.model_validate(data)


def save_events_config(cfg: EventsConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("# Registro de eventos de pulpeo.\n"
              "# Lo edita el panel (Eventos → Configuración); se aplica en caliente.\n")
    body = yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(header + body, encoding="utf-8")
    tmp.replace(path)
