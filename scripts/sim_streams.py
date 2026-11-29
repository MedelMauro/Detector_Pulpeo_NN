"""Simula cámaras en vivo a partir de un clip de video.

- RTSP: ffmpeg recodifica el clip a H.264 y lo publica en MediaMTX
  → ``rtsp://127.0.0.1:8554/<nombre>``
- MJPEG: ffmpeg sirve el clip como ``multipart/x-mixed-replace`` por HTTP
  → ``http://127.0.0.1:8080/<nombre>.mjpg``

El clip se repite indefinidamente. ``--fps`` fija la frecuencia del stream (p. ej. 3 para
simular una cámara lenta) y ``--cut-every``/``--cut-duration`` cortan el stream
periódicamente para probar la reconexión. Ctrl+C detiene todo.

Requiere las herramientas de ``scripts/setup_tools.ps1``.

Uso:
    python scripts/sim_streams.py data/L9_C1.mp4 --rtsp --mjpeg --fps 10
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = ROOT / "tools/ffmpeg-9.0.2/ffmpeg-9.0.2-essentials_build/bin/ffmpeg.exe"
MEDIAMTX = ROOT / "tools/mediamtx-1.21.1/mediamtx.exe"
MEDIAMTX_CONF = ROOT / "scripts/mediamtx_sim.yml"


SRC_FPS = 30.0  # FPS base supuesto del clip de origen (L9_C1: ~30 FPS)


def video_filter(fps: float, width: int | None, src_fps: float = SRC_FPS) -> str:
    """Filtros de ffmpeg para simular una cámara con marcas de tiempo limpias.

    ``setpts`` regenera marcas uniformes en el orden de decodificación (ignora los PTS
    defectuosos del clip); ``fps`` fija la frecuencia del stream y
    ``realtime`` entrega los cuadros al ritmo de esas marcas, como una cámara real.
    """
    filters = [f"setpts=N/({src_fps}*TB)", f"fps={fps}"]
    if width:
        filters.append(f"scale={width}:-2")
    filters.append("realtime")
    return ",".join(filters)


def rtsp_publisher_cmd(video: Path, name: str, fps: float, width: int | None) -> list[str]:
    return [
        str(FFMPEG), "-hide_banner", "-loglevel", "error",
        "-stream_loop", "-1", "-i", str(video), "-an",
        "-vf", video_filter(fps, width),
        "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
        "-g", str(max(int(2 * fps), 1)), "-pix_fmt", "yuv420p",
        "-f", "rtsp", "-rtsp_transport", "tcp", f"rtsp://127.0.0.1:8554/{name}",
    ]


def mjpeg_server_cmd(video: Path, name: str, fps: float, width: int | None,
                     port: int) -> list[str]:
    # -listen 1: ffmpeg actúa como servidor HTTP para un cliente; al desconectarse el
    # cliente, ffmpeg termina (con un error de conexión esperable, por eso -loglevel fatal)
    # y este script lo vuelve a levantar. -content_type declara el tipo de una cámara real.
    return [
        str(FFMPEG), "-hide_banner", "-loglevel", "fatal",
        "-stream_loop", "-1", "-i", str(video), "-an",
        "-vf", video_filter(fps, width),
        "-c:v", "mjpeg", "-q:v", "4", "-pix_fmt", "yuvj420p",
        "-f", "mpjpeg", "-boundary_tag", "frontera",
        "-content_type", "multipart/x-mixed-replace;boundary=frontera",
        "-listen", "1", f"http://127.0.0.1:{port}/{name}.mjpg",
    ]


class Supervised:
    """Mantiene vivo un proceso (lo relanza si termina) y permite cortarlo a voluntad."""

    def __init__(self, label: str, cmd: list[str]) -> None:
        self.label, self.cmd = label, cmd
        self.proc: subprocess.Popen | None = None
        self.paused = threading.Event()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> Supervised:
        self.thread.start()
        return self

    def _loop(self) -> None:
        while not self.stopped.is_set():
            if self.paused.is_set():
                time.sleep(0.1)
                continue
            self.proc = subprocess.Popen(self.cmd)
            self.proc.wait()
            if not self.stopped.is_set() and not self.paused.is_set():
                time.sleep(0.3)  # p. ej. el cliente MJPEG se desconectó: volver a escuchar

    def cut(self, duration: float) -> None:
        print(f"[corte] {self.label}: {duration:.1f} s sin señal", flush=True)
        self.paused.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        time.sleep(duration)
        self.paused.clear()
        print(f"[corte] {self.label}: señal restablecida", flush=True)

    def stop(self) -> None:
        self.stopped.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--name", default=None, help="nombre del stream (por defecto, el del clip)")
    ap.add_argument("--rtsp", action="store_true", help="publicar por RTSP (MediaMTX)")
    ap.add_argument("--mjpeg", action="store_true", help="servir MJPEG por HTTP")
    ap.add_argument("--fps", type=float, default=10.0, help="FPS del stream (10)")
    ap.add_argument("--width", type=int, default=None, help="ancho de salida (p. ej. 960)")
    ap.add_argument("--mjpeg-port", type=int, default=8080)
    ap.add_argument("--cut-every", type=float, default=None, help="cortar cada N segundos")
    ap.add_argument("--cut-duration", type=float, default=3.0, help="duración del corte (3 s)")
    args = ap.parse_args()

    if not (args.rtsp or args.mjpeg):
        ap.error("indique --rtsp, --mjpeg o ambos")
    for tool in (FFMPEG, MEDIAMTX):
        if not tool.exists():
            sys.exit(f"Falta {tool}. Ejecute: powershell -File scripts\\setup_tools.ps1")
    name = args.name or args.video.stem

    server = None
    streams: list[Supervised] = []
    if args.rtsp:
        server = subprocess.Popen([str(MEDIAMTX), str(MEDIAMTX_CONF)])
        time.sleep(1.0)
        streams.append(Supervised("RTSP", rtsp_publisher_cmd(
            args.video, name, args.fps, args.width)).start())
        print(f"RTSP : rtsp://127.0.0.1:8554/{name}", flush=True)
    if args.mjpeg:
        streams.append(Supervised("MJPEG", mjpeg_server_cmd(
            args.video, name, args.fps, args.width, args.mjpeg_port)).start())
        print(f"MJPEG: http://127.0.0.1:{args.mjpeg_port}/{name}.mjpg", flush=True)
    print(f"FPS {args.fps:g}. Ctrl+C para detener.", flush=True)

    try:
        while True:
            if args.cut_every:
                time.sleep(args.cut_every)
                cutters = [threading.Thread(target=s.cut, args=(args.cut_duration,))
                           for s in streams]
                for c in cutters:
                    c.start()
                for c in cutters:
                    c.join()
            else:
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for s in streams:
            s.stop()
        if server:
            server.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
