"""API de la vista de etiquetado.

El clip se identifica por su ruta relativa a ``labeling.clips_dir`` (parámetro ``clip``).
Los cuadros y las miniaturas se piden de a uno, como imágenes cortas: no son un *stream*
permanente, así que no ocupan una de las 6 conexiones que Chromium permite por servidor
(el video en vivo sigue usando el WebSocket único).
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from pulpeo.dataset.library import ClipLibrary
from pulpeo.detection.classes import ALL_CLASSES, DESCRIPTIONS, family


class IntervalIn(BaseModel):
    inicio: float = Field(ge=0)
    fin: float = Field(gt=0)
    clase: str
    etiquetador: str = Field("", max_length=20)
    revisor: str = Field("", max_length=20)
    notas: str = Field("", max_length=500)


class LabelsIn(BaseModel):
    intervals: list[IntervalIn]


def create_router(library: ClipLibrary) -> APIRouter:
    r = APIRouter(prefix="/api/labeling")

    def clip_or_404(clip: str):
        try:
            return library.resolve(clip)
        except KeyError:
            raise HTTPException(404, f"No existe el clip {clip}") from None

    def index_or_409(clip: str):
        idx = library.get_index(clip_or_404(clip))
        if idx is None:
            raise HTTPException(409, "El clip aún no está indexado")
        return idx

    def jpeg(data: bytes, cacheable: bool) -> Response:
        headers = {"Cache-Control": "private, max-age=86400" if cacheable else "no-store"}
        return Response(data, media_type="image/jpeg", headers=headers)

    @r.get("/classes")
    def classes() -> list[dict]:
        return [{"id": c, "family": family(c), "description": DESCRIPTIONS[c]}
                for c in ALL_CLASSES]

    @r.get("/clips")
    async def clips() -> list[dict]:
        return await asyncio.to_thread(library.list_clips)

    @r.get("/status")
    def status(clip: str) -> dict:
        return library.status(clip_or_404(clip))

    @r.post("/index")
    def request_index(clip: str) -> dict:
        return library.request_index(clip_or_404(clip))

    @r.get("/index")
    def get_index(clip: str) -> dict:
        return index_or_409(clip).summary()

    @r.get("/frame")
    def frame(clip: str, i: int = Query(ge=0), k: str | None = None) -> Response:
        idx = index_or_409(clip)
        if i >= len(idx.times):
            raise HTTPException(404, "Cuadro fuera del clip")
        return jpeg(idx.frame_jpeg(i), cacheable=k == idx.key)

    @r.get("/thumb")
    def thumb(clip: str, j: int = Query(ge=0), k: str | None = None) -> Response:
        idx = index_or_409(clip)
        if j >= len(idx.thumb_times):
            raise HTTPException(404, "Miniatura fuera del clip")
        return jpeg(idx.thumb_jpeg(j), cacheable=k == idx.key)

    @r.get("/labels")
    def get_labels(clip: str) -> dict:
        return library.labels(clip_or_404(clip))

    @r.put("/labels")
    def put_labels(clip: str, body: LabelsIn) -> dict:
        path = clip_or_404(clip)
        rows = [iv.model_dump() for iv in body.intervals]
        bad = [r for r in rows if r["clase"] not in ALL_CLASSES]
        if bad:
            raise HTTPException(422, f"Clase desconocida: {bad[0]['clase']}")
        return library.save(path, rows)

    return r
