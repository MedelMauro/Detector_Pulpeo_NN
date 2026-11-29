"""API del registro de eventos de pulpeo (tabla de endpoints).

Los eventos se identifican por su ruta relativa a la carpeta de eventos, sin extensión
(``C1/2026-11-25/C1_20261125_031542_alarma``), y se pasan como parámetro ``id``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from pulpeo.events.capture import KINDS
from pulpeo.events.config import EventsConfig
from pulpeo.events.store import STATUSES, EventFilter, EventStore
from pulpeo.pipeline.manager import CameraManager


class ReviewIn(BaseModel):
    id: str
    decision: Literal["aceptar", "rechazar"]
    reviewer: str = Field(..., max_length=6)
    state: str = "rebose_normal"
    quality: list[str] = []


class EventIdIn(BaseModel):
    id: str


class PurgeIn(BaseModel):
    scope: Literal["pendientes", "todos"]


# Filtros comunes del listado y de los conteos (panel lateral).
DAY = r"^\d{4}-\d{2}-\d{2}$"
CameraQ = Annotated[str | None, Query()]
KindQ = Annotated[str | None, Query(description="Tipos separados por coma")]
ProbQ = Annotated[float | None, Query(ge=0, le=1)]
DayQ = Annotated[str | None, Query(pattern=DAY)]


def create_router(store: EventStore, manager: CameraManager,
                  clips_dir: Path | None = None) -> APIRouter:
    r = APIRouter()

    def labeling_clip(eid: str) -> str | None:
        """Id del clip en la vista Etiquetado (si la carpeta de eventos está dentro de ella)."""
        if clips_dir is None:
            return None
        try:
            return store.video_path(eid).relative_to(clips_dir.resolve()).as_posix()
        except (KeyError, ValueError):
            return None

    def not_found(eid: str) -> HTTPException:
        return HTTPException(404, f"No existe el evento {eid}")

    @r.get("/api/events/config")
    def get_config() -> dict:
        return store.cfg.model_dump(mode="json")

    @r.put("/api/events/config")
    def put_config(body: dict) -> dict:
        try:
            cfg = EventsConfig.model_validate({**body, "dir": store.cfg.dir})
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False)) \
                from None
        return store.update_config(cfg).model_dump(mode="json")

    @r.get("/api/events/summary")
    def summary() -> dict:
        return store.summary()

    def make_filter(status: str | None, camera: str | None, kind: str | None,
                    p_min: float | None, p_max: float | None, since: str | None,
                    until: str | None) -> EventFilter:
        if status and status not in STATUSES:
            raise HTTPException(400, f"Estado inválido: {status}")
        kinds = tuple(k for k in (kind or "").split(",") if k)
        if any(k not in KINDS for k in kinds):
            raise HTTPException(400, f"Tipo inválido: {kind}")
        return EventFilter(status=status, camera=camera or None, kinds=kinds, p_min=p_min,
                           p_max=p_max, since=since, until=until)

    @r.get("/api/events")
    def list_events(status: str | None = None, camera: CameraQ = None, kind: KindQ = None,
                    p_min: ProbQ = None, p_max: ProbQ = None, since: DayQ = None,
                    until: DayQ = None, sort: Literal["fecha", "puntaje"] = "fecha",
                    limit: int = Query(500, ge=1, le=5000)) -> list[dict]:
        flt = make_filter(status, camera, kind, p_min, p_max, since, until)
        return store.list(limit=limit, flt=flt, sort=sort)

    @r.get("/api/events/counts")
    def counts(camera: CameraQ = None, kind: KindQ = None, p_min: ProbQ = None,
               p_max: ProbQ = None, since: DayQ = None, until: DayQ = None) -> dict:
        """Eventos por estado con los demás filtros (los números de las pestañas)."""
        return store.counts(make_filter(None, camera, kind, p_min, p_max, since, until))

    @r.post("/api/events/purge")
    def purge(body: PurgeIn) -> dict:
        """Borra todos los eventos pendientes (sin etiquetar) o todos los eventos."""
        return store.purge(body.scope)

    @r.get("/api/events/detail")
    def detail(id: str) -> dict:  # noqa: A002 (nombre del parámetro en la URL)
        try:
            return {**store.detail(id), "labeling_clip": labeling_clip(id)}
        except KeyError:
            raise not_found(id) from None

    @r.get("/api/events/frame")
    def frame(id: str, i: int = Query(..., ge=0)) -> Response:  # noqa: A002
        try:
            data = store.frame(id, i)
        except KeyError:
            raise not_found(id) from None
        except IndexError:
            raise HTTPException(404, f"El evento no tiene el cuadro {i}") from None
        return Response(data, media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=3600"})

    @r.get("/api/events/thumb")
    def thumb(id: str):  # noqa: A002
        try:
            return FileResponse(store.thumb(id), media_type="image/jpeg")
        except KeyError:
            raise not_found(id) from None

    @r.post("/api/events/review")
    def review(body: ReviewIn) -> dict:
        try:
            return store.review(body.id, body.decision, body.reviewer, body.state, body.quality)
        except KeyError:
            raise not_found(body.id) from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @r.post("/api/events/reopen")
    def reopen(body: EventIdIn) -> dict:
        try:
            return store.reopen(body.id)
        except KeyError:
            raise not_found(body.id) from None

    @r.delete("/api/events")
    def delete(id: str) -> dict:  # noqa: A002
        try:
            return {"ok": True, "bytes": store.delete(id)}
        except KeyError:
            raise not_found(id) from None

    @r.post("/api/cameras/{camera_id}/events/mark")
    def mark(camera_id: str) -> dict:
        """Botón «Marcar pulpeo»: guarda los últimos segundos de la cámara como evento."""
        try:
            manager.mark_event(camera_id)
        except KeyError:
            raise HTTPException(404, f"No existe la cámara {camera_id}") from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        cfg = store.cfg
        return {"ok": True, "message": f"Se guardarán los {cfg.manual_s:g} s previos y "
                                       f"{cfg.post_s:g} s posteriores como evento manual"}

    return r
