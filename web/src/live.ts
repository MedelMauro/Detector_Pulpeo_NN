// Cliente del canal en vivo /ws/live: un único WebSocket para el video de todas las cámaras
// y su estado. Evita el límite de 6 conexiones HTTP/1.1 por servidor de Chromium.
import type { CameraStatus } from "./api";

type FrameListener = (bitmap: ImageBitmap) => void;
type StatusListener = (cams: CameraStatus[]) => void;
type ConnListener = (connected: boolean) => void;

/** Campo de velocidad de una cámara (posiciones en px de la imagen original, px/s). */
export interface VectorField {
  image_size: [number, number] | null;
  zone: [number, number][];
  flow_angle_deg: number | null;
  /** Labio de rebose (si hay) y si la velocidad cuenta solo los vectores que lo cruzan. */
  lip?: [number, number][];
  crossing?: boolean;
  approach_px?: number;
  /** Todas las zonas de rebose. */
  zones?: { name: string; lip: [number, number][]; flow_angle_deg: number | null;
            roi: [number, number][]; crossing: boolean }[];
  /** [x, y, vx, vy, cruza el labio (1/0)] */
  vectors: [number, number, number, number, number?][];
}
type VectorListener = (field: VectorField) => void;

/** Estado del labio de rebose: tramos a la vista, fracción y celda hundida. */
export interface LipLayer {
  image_size: [number, number] | null;
  polyline: [number, number][];
  segments: [number, number, number, number, number][];
  fraction: number | null;
  detected: boolean;
  visible_s: number;
  sunk: boolean;
  /** Cada zona de rebose con labio (``detected``/``sunk`` de arriba son de la celda). */
  zones?: { name: string; polyline: [number, number][]; segments: [number, number, number, number, number][];
            fraction: number | null; detected: boolean; visible_s: number; sunk: boolean }[];
}
type LipListener = (lip: LipLayer) => void;

/** Capa de segmentación: PNG con los bordes de las burbujas, ubicado en ``box`` (px). */
export interface SegmentationLayer {
  png: string;
  box: [number, number, number, number];
  image_size: [number, number] | null;
  roi: [number, number][];
  zone: [number, number][];
  stats: { n: number; d50: number | null };
}
type SegmentationListener = (layer: SegmentationLayer) => void;

const FRAME_MSG = 1;

class LiveChannel {
  private ws: WebSocket | null = null;
  private frameListeners = new Map<string, FrameListener>();
  private widths = new Map<string, number>();
  private statusListeners = new Set<StatusListener>();
  private connListeners = new Set<ConnListener>();
  private vectorListeners = new Map<string, VectorListener>();
  private segListeners = new Map<string, SegmentationListener>();
  private lipListeners = new Map<string, LipListener>();
  overlay = false;
  segmentation = false;
  private retry = 500;
  private subscribeTimer: number | undefined;
  private decoding = new Set<string>(); // evita acumular decodificaciones por cámara
  connected = false;
  maxFps = 10;

  start() {
    if (this.ws) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      this.retry = 500;
      this.setConnected(true);
      this.sendSubscription();
    };
    ws.onclose = () => {
      this.ws = null;
      this.setConnected(false);
      window.setTimeout(() => this.start(), this.retry);
      this.retry = Math.min(this.retry * 2, 5000);
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        const msg = JSON.parse(ev.data);
        if (msg.type === "status") this.statusListeners.forEach((l) => l(msg.cameras));
        else if (msg.type === "vectors") this.vectorListeners.get(msg.camera_id)?.(msg);
        else if (msg.type === "segmentation") this.segListeners.get(msg.camera_id)?.(msg);
        else if (msg.type === "lip") this.lipListeners.get(msg.camera_id)?.(msg);
      } else {
        this.onFrame(ev.data as ArrayBuffer);
      }
    };
    this.ws = ws;
  }

  private setConnected(c: boolean) {
    this.connected = c;
    this.connListeners.forEach((l) => l(c));
  }

  private onFrame(buf: ArrayBuffer) {
    const view = new DataView(buf);
    if (view.getUint8(0) !== FRAME_MSG) return;
    const n = view.getUint16(1);
    const id = new TextDecoder().decode(new Uint8Array(buf, 3, n));
    const listener = this.frameListeners.get(id);
    if (!listener || this.decoding.has(id)) return; // si aún decodifica, se salta el cuadro
    this.decoding.add(id);
    const jpeg = new Blob([new Uint8Array(buf, 3 + n + 12)], { type: "image/jpeg" });
    createImageBitmap(jpeg)
      .then((bmp) => listener(bmp))
      .catch(() => undefined)
      .finally(() => this.decoding.delete(id));
  }

  /** Registra una celda de video; ``width`` es el ancho en píxeles que necesita. */
  watch(id: string, width: number, listener: FrameListener): () => void {
    this.frameListeners.set(id, listener);
    this.widths.set(id, width);
    this.scheduleSubscription();
    return () => {
      if (this.frameListeners.get(id) === listener) {
        this.frameListeners.delete(id);
        this.widths.delete(id);
        this.scheduleSubscription();
      }
    };
  }

  resize(id: string, width: number) {
    if (this.widths.get(id) !== width) {
      this.widths.set(id, width);
      this.scheduleSubscription();
    }
  }

  /** Activa o desactiva el envío de vectores de velocidad (capa sobre el video). */
  setOverlay(on: boolean) {
    this.overlay = on;
    this.scheduleSubscription();
  }

  /** Activa o desactiva la capa de segmentación de burbujas. */
  setSegmentation(on: boolean) {
    this.segmentation = on;
    this.scheduleSubscription();
  }

  watchSegmentation(id: string, listener: SegmentationListener): () => void {
    this.segListeners.set(id, listener);
    return () => {
      if (this.segListeners.get(id) === listener) this.segListeners.delete(id);
    };
  }

  watchLip(id: string, listener: LipListener): () => void {
    this.lipListeners.set(id, listener);
    return () => {
      if (this.lipListeners.get(id) === listener) this.lipListeners.delete(id);
    };
  }

  watchVectors(id: string, listener: VectorListener): () => void {
    this.vectorListeners.set(id, listener);
    return () => {
      if (this.vectorListeners.get(id) === listener) this.vectorListeners.delete(id);
    };
  }

  setMaxFps(fps: number) {
    this.maxFps = fps;
    this.scheduleSubscription();
  }

  private scheduleSubscription() {
    window.clearTimeout(this.subscribeTimer);
    this.subscribeTimer = window.setTimeout(() => this.sendSubscription(), 150);
  }

  private sendSubscription() {
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    this.ws.send(JSON.stringify({
      type: "subscribe",
      cameras: Object.fromEntries(this.widths),
      max_fps: this.maxFps,
      overlay: this.overlay,
      segmentation: this.segmentation,
    }));
  }

  onStatus(l: StatusListener) {
    this.statusListeners.add(l);
    return () => void this.statusListeners.delete(l);
  }

  onConnection(l: ConnListener) {
    this.connListeners.add(l);
    l(this.connected);
    return () => void this.connListeners.delete(l);
  }
}

export const live = new LiveChannel();
