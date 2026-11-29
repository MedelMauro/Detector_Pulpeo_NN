"""Ajustes de visualización del panel, comunes a todas las pantallas (``config/panel.yaml``).

Por ahora, el borde de alarma de cada celda de video:
la celda se marca en rojo cuando la probabilidad de pulpeo alcanza ``threshold_pct`` y el borde
permanece ``hold_s`` segundos después de la última vez que la alcanzó.

Como ``config/eventos.yaml``, este archivo lo edita el panel y se aplica en caliente. Se guarda
en el servidor, y no en cada navegador, para que todas las pantallas de la sala de control
muestren la misma señal.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

PANEL_FILE = "panel.yaml"


class AlarmBorderConfig(BaseModel):
    """Borde rojo de la celda de video cuando hay pulpeo."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(True, description="Mostrar el borde rojo")
    threshold_pct: int = Field(
        100, ge=1, le=100,
        description="Probabilidad de pulpeo [%] desde la que aparece (redondeada como en el panel)")
    hold_s: float = Field(5.0, ge=0, le=600,
                          description="Segundos que permanece después de la última muestra que "
                                      "alcanzó el umbral")


class PanelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alarm_border: AlarmBorderConfig = Field(default_factory=AlarmBorderConfig)


def panel_config_path(config_dir: str | Path) -> Path:
    """``config/panel.yaml`` junto a la carpeta de cámaras (``config/cameras``)."""
    return Path(config_dir).parent / PANEL_FILE


def load_panel_config(path: str | Path) -> PanelConfig:
    path = Path(path)
    if not path.is_file():
        return PanelConfig()
    return PanelConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def save_panel_config(cfg: PanelConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("# Ajustes de visualización del panel, comunes a todas las pantallas\n"
              "#. Lo edita el panel; se aplica en caliente.\n")
    body = yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(header + body, encoding="utf-8")
    tmp.replace(path)


def create_router(path: Path) -> APIRouter:
    r = APIRouter()
    state = {"cfg": load_panel_config(path)}

    @r.get("/api/panel/config")
    def get_config() -> dict:
        return state["cfg"].model_dump(mode="json")

    @r.put("/api/panel/config")
    def put_config(body: dict) -> dict:
        try:
            cfg = PanelConfig.model_validate(body)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False)) \
                from None
        save_panel_config(cfg, path)
        state["cfg"] = cfg
        return cfg.model_dump(mode="json")

    return r
