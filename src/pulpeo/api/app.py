"""Aplicación FastAPI: REST para configuración y un WebSocket para video y estado.

Por qué un solo WebSocket para el video: los navegadores basados en Chromium
abren como máximo 6 conexiones HTTP/1.1 simultáneas por servidor. Con un stream MJPEG por
``<img>``, cada cámara ocuparía una conexión permanente: con 6 cámaras se agotarían y la
API quedaría bloqueada. Un único WebSocket multiplexa los cuadros de todas las cámaras.

Mensajes del canal ``/ws/live``:

- Cliente → servidor (texto JSON)::

      {"type": "subscribe", "cameras": {"<camera_id>": <ancho_px>, ...}, "max_fps": 10,
       "overlay": false}

- Servidor → cliente:
    * texto JSON ``{"type": "status", "cameras": [...]}`` una vez por segundo;
    * con ``segmentation: true``, texto JSON ``{"type": "segmentation", "camera_id": ...,
      "png": <bordes en PNG base64>, "box": [x0, y0, x1, y1], "stats": {...}}`` hasta 2 veces
      por segundo por cámara (contornos de las burbujas segmentadas en la ROI base);
    * con ``overlay: true``, texto JSON ``{"type": "vectors", "camera_id": ..., "image_size":
      [w, h], "zone": [[x, y], ...], "vectors": [[x, y, vx, vy], ...]}`` (px y px/s de la
      imagen original) hasta 5 veces por segundo por cámara, para dibujar las flechas;
    * texto JSON ``{"type": "lip", "camera_id": ..., "segments": [[x0, y0, x1, y1, visible],
      ...], "fraction", "detected", "visible_s", "sunk"}`` hasta 5 veces por segundo por
      cámara con labio, siempre (el labio a la vista se pinta en rojo);
    * los tres mensajes anteriores (``segmentation``, ``vectors`` y ``lip``) solo se envían si
      la medición está activa (``features.measurement`` en ``config/app.yaml``);
    * binario, un cuadro: ``[1 B tipo=1][2 B largo del id][id UTF-8][4 B seq][8 B t_ref]``
      ``[JPEG]`` (enteros y flotante en *big-endian*).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import struct
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from pulpeo import __version__
from pulpeo.analysis.bubbles import BubbleSegmenter, diameter_stats
from pulpeo.core.config import (
    AnalysisConfig,
    CalibrationConfig,
    CameraConfig,
    LipConfig,
    SegmentationConfig,
)
from pulpeo.core.settings import AppSettings
from pulpeo.dataset.library import ClipLibrary
from pulpeo.events.config import events_config_path, load_events_config
from pulpeo.events.store import EventStore
from pulpeo.pipeline.manager import CameraManager, blank_jpeg, probe_source

FRAME_MSG = 1
STATUS_PERIOD_S = 1.0
VECTORS_PERIOD_S = 0.2
SEGMENTATION_PERIOD_S = 0.5


def encode_frame(camera_id: str, seq: int, t_ref: float, jpeg: bytes) -> bytes:
    cid = camera_id.encode("utf-8")
    return struct.pack(">BH", FRAME_MSG, len(cid)) + cid + struct.pack(">Id", seq % 2**32, t_ref) \
        + jpeg


def create_app(config_dir: str | Path = "config/cameras",
               web_dist: str | Path | None = "web/dist",
               settings: AppSettings | None = None) -> FastAPI:
    settings = settings or AppSettings()
    measurement = settings.features.measurement
    # Registro de eventos de pulpeo: config/eventos.yaml, editable desde el panel.
    events = None
    if settings.features.detection:
        cfg_path = events_config_path(config_dir)
        events = EventStore(load_events_config(cfg_path), cfg_path)
    manager = CameraManager(config_dir, settings, events)
    library = ClipLibrary(settings.labeling, cameras_dir=config_dir) \
        if settings.features.labeling else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if events is not None:
            events.start()
        await asyncio.to_thread(manager.start)
        yield
        await asyncio.to_thread(manager.stop)
        if events is not None:
            await asyncio.to_thread(events.stop)
        if library is not None:
            library.stop()

    app = FastAPI(title="Pulpeo", version=__version__, lifespan=lifespan)
    app.state.manager = manager
    app.state.settings = settings
    app.state.library = library
    if library is not None:  # vista de etiquetado
        from pulpeo.api.labeling import create_router

        app.include_router(create_router(library))
    app.state.events = events
    if events is not None:  # eventos de pulpeo para revisar
        from pulpeo.api.events import create_router as events_router

        app.include_router(events_router(
            events, manager, Path(settings.labeling.clips_dir) if library is not None else None))
    # ajustes de visualización comunes a todas las pantallas: borde de alarma
    from pulpeo.api.panel import create_router as panel_router
    from pulpeo.api.panel import panel_config_path

    app.include_router(panel_router(panel_config_path(config_dir)))

    def cam_or_404(camera_id: str):
        try:
            return manager.get(camera_id)
        except KeyError:
            raise HTTPException(404, f"No existe la cámara {camera_id}") from None

    def require_measurement() -> None:
        if not measurement:
            raise HTTPException(404, "La medición de velocidad está desactivada "
                                     "(features.measurement en config/app.yaml)")

    @app.get("/api/settings")
    def get_settings() -> dict:
        """Funcionalidades activas: el panel oculta las que estén desactivadas.

        Solo se publican las funcionalidades: las rutas locales de ``labeling`` no salen del
        servidor.
        """
        return {"features": settings.features.model_dump(mode="json")}

    # -- REST: cámaras -------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "version": __version__, "cameras": len(manager.ids())}

    @app.get("/api/cameras")
    def list_cameras() -> list[dict]:
        return manager.statuses()

    @app.get("/api/cameras/{camera_id}")
    def get_camera(camera_id: str) -> dict:
        cam = cam_or_404(camera_id)
        return {"config": cam.cfg.model_dump(mode="json"), "status": cam.status()}

    @app.post("/api/cameras", status_code=201)
    def create_camera(cfg: CameraConfig) -> dict:
        try:
            cam = manager.create(cfg)
        except FileExistsError:
            raise HTTPException(409, f"Ya existe la cámara {cfg.camera_id}") from None
        return cam.status()

    @app.put("/api/cameras/{camera_id}")
    def update_camera(camera_id: str, cfg: CameraConfig) -> dict:
        cam_or_404(camera_id)
        try:
            return manager.update(camera_id, cfg).status()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.delete("/api/cameras/{camera_id}")
    def delete_camera(camera_id: str) -> dict:
        cam_or_404(camera_id)
        dest = manager.delete(camera_id)
        return {"ok": True, "archivo": dest.name}

    @app.post("/api/cameras/test")
    def test_camera(cfg: CameraConfig) -> dict:
        return probe_source(cfg)

    @app.get("/api/cameras/{camera_id}/snapshot.jpg")
    def snapshot(camera_id: str, width: int | None = Query(None, ge=32, le=4096)) -> Response:
        cam = cam_or_404(camera_id)
        result = cam.jpeg(width, quality=90)
        data = result[1] if result else blank_jpeg()
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # -- REST: calibración ---------------------------------------------------------------
    @app.get("/api/cameras/{camera_id}/calibration")
    def get_calibration(camera_id: str) -> dict:
        return cam_or_404(camera_id).cfg.calibration.model_dump(mode="json")

    @app.put("/api/cameras/{camera_id}/calibration")
    def put_calibration(camera_id: str, calib: CalibrationConfig) -> dict:
        cam_or_404(camera_id)
        try:
            new = manager.update_calibration(camera_id, calib)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors()) from None
        return new.model_dump(mode="json")

    @app.get("/api/cameras/{camera_id}/calibration/history")
    def calibration_history(camera_id: str) -> list[dict]:
        cam_or_404(camera_id)
        return manager.calibration_history(camera_id)

    @app.put("/api/cameras/{camera_id}/calibration/image")
    async def put_calibration_image(camera_id: str, request: Request,
                                    version: int = Query(..., ge=1)) -> dict:
        """Guarda la imagen (JPEG) sobre la que se hizo la versión indicada de la calibración."""
        cam_or_404(camera_id)
        try:
            path = manager.save_calibration_image(camera_id, version, await request.body())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"ok": True, "archivo": path.name}

    @app.get("/api/cameras/{camera_id}/calibration/image")
    def get_calibration_image(camera_id: str, version: int | None = Query(None, ge=1)):
        cam = cam_or_404(camera_id)
        path = manager.calibration_image_path(camera_id, version or cam.cfg.calibration.version)
        if not path.is_file():
            raise HTTPException(404, "No hay imagen guardada para esa versión")
        return FileResponse(path, media_type="image/jpeg")

    # -- REST: análisis y segmentación ---------------------------------------------------
    @app.put("/api/cameras/{camera_id}/analysis")
    def put_analysis(camera_id: str, analysis: AnalysisConfig) -> dict:
        cam_or_404(camera_id)
        return manager.update_analysis(camera_id, analysis).model_dump(mode="json")

    @app.post("/api/cameras/{camera_id}/segmentation/preview")
    def segmentation_preview(camera_id: str, params: SegmentationConfig) -> dict:
        """Segmenta el último cuadro con los parámetros dados (sin guardarlos), para ajustarlos."""
        require_measurement()
        cam = cam_or_404(camera_id)
        _, frame = cam.latest()
        if frame is None:
            raise HTTPException(409, "La cámara aún no entrega cuadros")
        calib = cam.cfg.calibration
        seg = BubbleSegmenter(params, (frame.width, frame.height), calib.roi_polygon) \
            .segment(frame.image)
        x0, y0 = seg.offset
        h, w = seg.labels.shape
        crop = frame.image[y0:y0 + round(h / seg.scale), x0:x0 + round(w / seg.scale)]
        vis = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
        vis[seg.labels == -1] = (10, 214, 255)
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return {"image": base64.b64encode(buf.tobytes()).decode("ascii"),
                "stats": diameter_stats(seg.bubbles), "ms": seg.ms,
                "mm_per_px": calib.mm_per_px}

    @app.get("/api/trend")
    def trends(seconds: float = 180.0) -> dict:
        """Tendencia de todas las cámaras (velocidad y alarmas del labio), para compararlas."""
        require_measurement()
        return manager.trends(min(max(seconds, 10.0), 600.0))

    @app.get("/api/cameras/{camera_id}/trend")
    def trend(camera_id: str, seconds: float = 180.0) -> dict:
        """Velocidad y alarmas del labio de los últimos ``seconds`` (máx. 600)."""
        require_measurement()
        cam = cam_or_404(camera_id)
        return cam.trend_snapshot(min(max(seconds, 10.0), 600.0))

    @app.post("/api/cameras/{camera_id}/lip/preview")
    def lip_preview(camera_id: str, params: LipConfig, zone: int = 0) -> dict:
        """Evalúa el labio (de la zona ``zone``) en el último cuadro, sin guardar los parámetros."""
        require_measurement()
        cam = cam_or_404(camera_id)
        try:
            return cam.lip_preview(params, zone)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    # -- WebSocket: video y estado -------------------------------------------------------
    @app.websocket("/ws/live")
    async def live(ws: WebSocket) -> None:
        await ws.accept()
        subs: dict[str, int] = {}
        opts = {"max_fps": 10.0, "overlay": False, "segmentation": False}
        sent_seq: dict[str, int] = {}
        last_sent: dict[str, float] = {}
        sent_vec: dict[str, int] = {}
        last_vec: dict[str, float] = {}
        sent_seg: dict[str, int] = {}
        last_seg: dict[str, float] = {}
        sent_lip: dict[str, int] = {}
        last_lip: dict[str, float] = {}

        async def receiver() -> None:
            while True:
                msg = json.loads(await ws.receive_text())
                if msg.get("type") == "subscribe":
                    subs.clear()
                    subs.update({str(k): int(v) for k, v in msg.get("cameras", {}).items()})
                    opts["max_fps"] = float(msg.get("max_fps", opts["max_fps"]))
                    opts["overlay"] = measurement and bool(msg.get("overlay", False))
                    opts["segmentation"] = measurement and bool(msg.get("segmentation", False))

        async def sender() -> None:
            loop = asyncio.get_running_loop()
            next_status = 0.0
            while True:
                now = loop.time()
                if now >= next_status:
                    await ws.send_text(json.dumps(
                        {"type": "status", "cameras": manager.statuses()}, default=str))
                    next_status = now + STATUS_PERIOD_S
                min_dt = 1.0 / max(opts["max_fps"], 0.1)
                for cid, width in list(subs.items()):
                    try:
                        cam = manager.get(cid)
                    except KeyError:
                        continue
                    if opts["segmentation"]:
                        cam.request_segmentation()
                        if now - last_seg.get(cid, 0) >= SEGMENTATION_PERIOD_S:
                            sseq, spay = cam.segmentation()
                            if spay is not None and sseq != sent_seg.get(cid):
                                await ws.send_text(json.dumps(
                                    {"type": "segmentation", "camera_id": cid, **spay}))
                                sent_seg[cid] = sseq
                                last_seg[cid] = now
                    if measurement and now - last_lip.get(cid, 0) >= VECTORS_PERIOD_S:
                        lseq, lpay = cam.lip()
                        if lpay is not None and lseq != sent_lip.get(cid):
                            await ws.send_text(json.dumps(
                                {"type": "lip", "camera_id": cid, **lpay}))
                            sent_lip[cid] = lseq
                            last_lip[cid] = now
                    if opts["overlay"] and now - last_vec.get(cid, 0) >= VECTORS_PERIOD_S:
                        vseq, payload = cam.vectors()
                        if vseq != sent_vec.get(cid):
                            await ws.send_text(json.dumps(
                                {"type": "vectors", "camera_id": cid, **payload}))
                            sent_vec[cid] = vseq
                            last_vec[cid] = now
                    # Tolerancia del 15 %: con la resolución del temporizador de Windows (~15,6 ms)
                    # un período exacto de 1/max_fps entregaría ~8 FPS en lugar de 10.
                    if cam.seq == sent_seq.get(cid) or now - last_sent.get(cid, 0) < 0.85 * min_dt:
                        continue
                    result = await asyncio.to_thread(cam.jpeg, width or None)
                    if result is None:
                        continue
                    seq, data = result
                    _, frame = cam.latest()
                    t_ref = frame.t_ref if frame is not None else 0.0
                    await ws.send_bytes(encode_frame(cid, seq, t_ref, data))
                    sent_seq[cid] = seq
                    last_sent[cid] = now
                await asyncio.sleep(0.01)

        tasks = [asyncio.create_task(receiver()), asyncio.create_task(sender())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        except WebSocketDisconnect:
            pass
        finally:
            for t in tasks:
                t.cancel()
            for t in tasks:
                with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, Exception):
                    await t

    # -- Frontend compilado --------------------------------------------------------------
    if web_dist and Path(web_dist, "index.html").is_file():
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="web")

    return app
