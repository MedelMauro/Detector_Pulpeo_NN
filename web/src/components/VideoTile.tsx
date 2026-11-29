// Celda de video: dibuja en un <canvas> los cuadros que llegan por el WebSocket único.
// El video no lleva datos superpuestos: bajo la imagen, junto al nombre, una línea pequeña
// con IP (o archivo), FPS, resolución y latencia; el resto, en el texto emergente del pie.
import { useEffect, useRef, useState } from "react";
import { Flag, LoaderCircle, VideoOff } from "lucide-react";
import { features } from "../api";
import type { AlarmBorderConfig, CameraStatus } from "../api";
import { live } from "../live";
import { eventsApi } from "../events";
import type { LipLayer, SegmentationLayer, VectorField } from "../live";
import { fmt, KindIcon, KIND_LABEL, ledOf, shortSource, stateLabel, velocityLabel } from "../ui";

interface Props {
  cam: CameraStatus;
  overlay: boolean;
  segmentation: boolean;
  /** borde rojo de la celda con pulpeo (config/panel.yaml); null mientras se carga */
  alarmBorder: AlarmBorderConfig | null;
  selected: boolean;
  onSelect: () => void;
  onToggleFocus: () => void;
}

/** Ancho a pedir al servidor: el de la celda en píxeles físicos, en pasos de 160 px. */
function requestWidth(cssWidth: number): number {
  const px = cssWidth * Math.min(window.devicePixelRatio || 1, 2);
  return Math.min(1920, Math.max(320, Math.ceil(px / 160) * 160));
}

const CLASS_LABEL: Record<string, string> = {
  rebose_normal: "Rebose normal", pulpeo: "Pulpeo", celda_hundida: "Celda hundida", celda_vacia: "Celda vacía",
};
const pct = (v: number | null | undefined) => (v == null ? "—" : `${Math.round(v * 100)} %`);

/** Línea de la detección de pulpeo para el texto emergente. */
function detectionLine(c: CameraStatus): string | null {
  const d = c.detection;
  if (!d) return null;
  if (d.state === "sin_modelo") return "Detección de pulpeo: sin modelo (pulpeo model export)";
  if (d.state === "error") return `Detección de pulpeo: error (${d.message})`;
  if (d.state !== "activo" || !d.probs) return `Detección de pulpeo: completando la ventana${d.model ? ` · modelo ${d.model}` : ""}`;
  const probs = Object.entries(d.probs).sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `${CLASS_LABEL[k] ?? k} ${pct(v)}`).join(", ");
  return `Detección de pulpeo: ${d.alarm ? `ALARMA (hace ${d.alarm_for_s ?? 0} s)` : "sin alarma"} · ${probs} · modelo ${d.model}`;
}

/** Estado de la detección junto al nombre: rojo con alarma de pulpeo; si no, la clase más probable. */
function DetectionBadge({ d }: { d?: CameraStatus["detection"] }) {
  if (!d || d.state !== "activo" || !d.probs) return null;
  if (d.alarm) return <span className="m-pulp alarm">PULPEO {pct(d.pulpeo)}</span>;
  return <span className="m-pulp">{CLASS_LABEL[d.label ?? ""] ?? d.label} {pct(d.label ? d.probs[d.label] : null)}</span>;
}

/** Detalle completo para el texto emergente del pie de la celda. */
function tooltip(c: CameraStatus): string {
  return [
    `${c.name} (${c.camera_id})`,
    `Estado: ${stateLabel(c)}`,
    `Fuente: ${KIND_LABEL[c.kind]} · ${c.uri}`,
    `FPS: ${fmt.fps(c.fps)}${c.expected_fps ? ` (esperado ${c.expected_fps})` : ""}`,
    `Resolución: ${fmt.size(c.size)} · Latencia interna: ${fmt.ms(c.latency_ms)}`,
    `Cuadros: ${fmt.int(c.frames)} · Descartados: ${fmt.int(c.dropped)} · Reconexiones: ${fmt.int(c.reconnections)}`,
    `Calibración: ${c.calibrated ? `versión ${c.calibration_version}` : "sin calibrar"}`,
    ...(c.lip_defined ? [`Labio: ${c.lip_fraction == null ? "—" : `${Math.round(c.lip_fraction * 100)} % a la vista`}${c.lip_detected ? ` · a la vista hace ${(c.lip_visible_s ?? 0).toFixed(0)} s` : ""}${c.cell_sunk ? " · CELDA HUNDIDA" : ""}`] : []),
    ...(c.analysis_fps ? [`Análisis: ${fmt.fps(c.analysis_fps)} FPS${c.velocity_low_fps ? " (bajo: la velocidad puede estar subestimada)" : ""}`] : []),
    ...((c.zones?.length ?? 0) > 1 ? [`Zonas de rebose: ${c.zones!.map((z) => z.name).join(" + ")} (una sola medición: mediana de los vectores de todas las zonas)`] : []),
    ...(features.measurement ? [`Velocidad de rebose: ${velocityLabel(c) ?? "—"}${c.velocity_window_s ? ` (ventana ${c.velocity_window_s.toFixed(1)} s, coherencia ${((c.velocity_coherence ?? 0) * 100).toFixed(0)} %)` : ""}${c.analysis_ms ? ` · análisis ${c.analysis_ms.toFixed(0)} ms/cuadro` : ""}`] : []),
    ...(detectionLine(c) ? [detectionLine(c)!] : []),
    ...(c.error ? [`Error: ${c.error}`] : []),
  ].join("\n");
}

/** Dibuja la zona de velocidad y las flechas del campo de velocidad (ajuste "contain"). */
function drawVectors(canvas: HTMLCanvasElement, field: VectorField | null) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.round(canvas.clientWidth * dpr), ch = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, cw, ch);
  if (!field?.image_size || !field.vectors.length) return;
  const [iw, ih] = field.image_size;
  const s = Math.min(cw / iw, ch / ih), ox = (cw - iw * s) / 2, oy = (ch - ih * s) / 2;
  const X = (x: number) => ox + x * s, Y = (y: number) => oy + y * s;

  // Con labio: franja de aproximación de cada zona (donde nacen los vectores que cuentan).
  // Sin labio: la zona de velocidad.
  const bands = (field.zones ?? [{ name: "", lip: field.lip ?? [], flow_angle_deg: field.flow_angle_deg,
    roi: [], crossing: !!field.crossing }]).filter((z) => z.crossing && z.lip.length >= 2 && z.flow_angle_deg != null);
  for (const zb of bands) {
    const a = (zb.flow_angle_deg! * Math.PI) / 180, ux = Math.cos(a), uy = Math.sin(a);
    const L = zb.lip, d = field.approach_px ?? 40;
    const up = L.map((_, i) => {
      // normal media de los tramos vecinos, orientada aguas arriba (contra el flujo)
      let nx = 0, ny = 0;
      for (const j of [i - 1, i]) {
        if (j < 0 || j + 1 >= L.length) continue;
        const ex = L[j + 1][0] - L[j][0], ey = L[j + 1][1] - L[j][1], n = Math.hypot(ex, ey) || 1;
        let px = -ey / n, py = ex / n;
        if (px * ux + py * uy > 0) { px = -px; py = -py; }
        nx += px; ny += py;
      }
      const n = Math.hypot(nx, ny) || 1;
      return [L[i][0] + (nx / n) * d, L[i][1] + (ny / n) * d] as [number, number];
    });
    ctx.beginPath();
    L.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
    [...up].reverse().forEach(([x, y]) => ctx.lineTo(X(x), Y(y)));
    ctx.closePath();
    ctx.fillStyle = "rgba(52, 211, 153, 0.16)";
    ctx.fill();
    ctx.setLineDash([6 * dpr, 4 * dpr]);
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    up.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if (!bands.length && field.zone.length >= 3) {
    ctx.beginPath();
    field.zone.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
    ctx.closePath();
    ctx.setLineDash([8 * dpr, 5 * dpr]);
    ctx.strokeStyle = "rgba(0, 0, 0, 0.55)";
    ctx.lineWidth = 4 * dpr;
    ctx.stroke();
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 2 * dpr;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Escala de las flechas: el percentil 90 de la rapidez ocupa ~90 % del paso entre flechas.
  const mags = field.vectors.map(([, , vx, vy]) => Math.hypot(vx, vy)).sort((a, b) => a - b);
  const p90 = mags[Math.floor(mags.length * 0.9)] || 1;
  let step: number;
  if (bands.length) {
    // a lo largo de los labios: largo total / cantidad de flechas (acotado a la franja)
    let len = 0;
    for (const zb of bands)
      for (let i = 1; i < zb.lip.length; i++)
        len += Math.hypot(zb.lip[i][0] - zb.lip[i - 1][0], zb.lip[i][1] - zb.lip[i - 1][1]);
    step = Math.min(len / Math.max(field.vectors.length, 1), 2 * (field.approach_px ?? 40)) * s;
  } else {
    // Separación típica: √(área de la zona / cantidad de vectores); vale para la grilla del
    // flujo óptico y para burbujas en posiciones arbitrarias.
    let area = 0;
    field.zone.forEach(([x, y], i) => {
      const [x2, y2] = field.zone[(i + 1) % field.zone.length];
      area += x * y2 - x2 * y;
    });
    area = Math.abs(area) / 2 || iw * ih;
    step = Math.sqrt(area / field.vectors.length) * s;
  }
  const k = (0.9 * step) / Math.max(p90, 1e-6);
  for (const [x, y, vx, vy, crosses] of field.vectors) {
    const m = Math.hypot(vx, vy);
    if (m * k < 1.5 * dpr) continue;
    // Con labio, solo los vectores que lo cruzan cuentan para la velocidad: los demás, tenues.
    ctx.globalAlpha = field.crossing && crosses === 0 ? 0.3 : 1;
    const x0 = X(x), y0 = Y(y), x1 = x0 + vx * k, y1 = y0 + vy * k;
    const t = Math.min(m / p90, 1); // color: de cian (lento) a ámbar (rápido)
    const color = `rgb(${Math.round(34 + t * 211)}, ${Math.round(211 - t * 53)}, ${Math.round(238 - t * 227)})`;
    const a = Math.atan2(y1 - y0, x1 - x0), head = Math.min(6 * dpr, 0.35 * m * k);
    ctx.strokeStyle = "rgba(0, 0, 0, 0.6)";
    ctx.lineWidth = 3.4 * dpr;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1.8 * dpr;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - head * Math.cos(a - 0.45), y1 - head * Math.sin(a - 0.45));
    ctx.lineTo(x1 - head * Math.cos(a + 0.45), y1 - head * Math.sin(a + 0.45));
    ctx.closePath(); ctx.fill();
  }
  ctx.globalAlpha = 1;
}

/** Labio de rebose: tramos a la vista en rojo; los tapados por espuma, en blanco discontinuo. */
function drawLip(canvas: HTMLCanvasElement, lip: LipLayer | null) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  if (!lip?.image_size || lip.polyline.length < 2) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    return;
  }
  const { s, ox, oy, dpr } = fit(canvas, lip.image_size[0], lip.image_size[1]);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const X = (x: number) => ox + x * s, Y = (y: number) => oy + y * s;
  const zones = lip.zones ?? [{ name: "", polyline: lip.polyline, segments: lip.segments,
    fraction: lip.fraction, detected: lip.detected, visible_s: lip.visible_s, sunk: lip.sunk }];
  ctx.lineCap = "round";
  for (const z of zones) {
  const segs = z.segments.length ? z.segments
    : z.polyline.slice(1).map(([x, y], i) => [...z.polyline[i], x, y, 0] as LipLayer["segments"][0]);
  for (const [x0, y0, x1, y1, vis] of segs) {
    const red = vis === 1 || z.detected;
    ctx.setLineDash(red ? [] : [6 * dpr, 4 * dpr]);
    ctx.strokeStyle = "rgba(0, 0, 0, 0.6)";
    ctx.lineWidth = (red ? 6 : 3.5) * dpr;
    ctx.beginPath(); ctx.moveTo(X(x0), Y(y0)); ctx.lineTo(X(x1), Y(y1)); ctx.stroke();
    ctx.strokeStyle = red ? (z.detected ? "#ef4444" : "rgba(239, 68, 68, 0.85)") : "rgba(255, 255, 255, 0.85)";
    ctx.lineWidth = (red ? (z.detected ? 4 : 3) : 1.6) * dpr;
    ctx.beginPath(); ctx.moveTo(X(x0), Y(y0)); ctx.lineTo(X(x1), Y(y1)); ctx.stroke();
  }
  ctx.setLineDash([]);
  // con varias zonas, el nombre de la zona junto a su labio (rojo si está a la vista)
  if (zones.length > 1 && z.polyline.length) {
    const [lx, ly] = z.polyline[0];
    ctx.font = `600 ${10 * dpr}px system-ui, sans-serif`;
    const label = z.detected ? `${z.name} · a la vista` : z.name;
    ctx.fillStyle = "rgba(0, 0, 0, 0.6)";
    ctx.fillRect(X(lx) - 2 * dpr, Y(ly) + 4 * dpr, ctx.measureText(label).width + 6 * dpr, 14 * dpr);
    ctx.fillStyle = z.detected ? "#fca5a5" : "#fff";
    ctx.fillText(label, X(lx) + 1 * dpr, Y(ly) + 15 * dpr);
  }
  }
  // etiqueta de la celda: labio a la vista / hundida solo si todas las zonas lo están
  if (lip.detected || lip.sunk) {
    const text = lip.sunk ? `CELDA HUNDIDA · ${lip.visible_s.toFixed(0)} s`
      : `LABIO A LA VISTA · ${Math.round((lip.fraction ?? 0) * 100)} %`;
    ctx.font = `600 ${11 * dpr}px system-ui, sans-serif`;
    const tw = ctx.measureText(text).width, pad = 6 * dpr;
    const [lx, ly] = lip.polyline[0];
    const bx = Math.max(4 * dpr, Math.min(X(lx), canvas.width - tw - 2 * pad - 4 * dpr));
    const by = Math.max(4 * dpr, Y(ly) - 26 * dpr);
    ctx.fillStyle = lip.sunk ? "#b91c1c" : "rgba(239, 68, 68, 0.92)";
    ctx.beginPath(); ctx.roundRect(bx, by, tw + 2 * pad, 18 * dpr, 5 * dpr); ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.fillText(text, bx + pad, by + 13 * dpr);
  }
}

/** Transformación de coordenadas de la imagen original al canvas (ajuste "contain"). */
function fit(canvas: HTMLCanvasElement, iw: number, ih: number) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.round(canvas.clientWidth * dpr), ch = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  const s = Math.min(cw / iw, ch / ih);
  return { s, ox: (cw - iw * s) / 2, oy: (ch - ih * s) / 2, dpr };
}

/** Dibuja los bordes de las burbujas segmentadas y el contorno de la ROI base. */
function drawSegmentation(canvas: HTMLCanvasElement, layer: SegmentationLayer | null,
                          bitmap: ImageBitmap | null) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  if (!layer?.image_size || !bitmap) { ctx.clearRect(0, 0, canvas.width, canvas.height); return; }
  const { s, ox, oy, dpr } = fit(canvas, layer.image_size[0], layer.image_size[1]);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const [x0, y0, x1, y1] = layer.box;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(bitmap, ox + x0 * s, oy + y0 * s, (x1 - x0) * s, (y1 - y0) * s);
  if (layer.roi.length >= 3) {
    ctx.beginPath();
    layer.roi.forEach(([x, y], i) => (i ? ctx.lineTo(ox + x * s, oy + y * s) : ctx.moveTo(ox + x * s, oy + y * s)));
    ctx.closePath();
    ctx.strokeStyle = "rgba(34, 211, 238, 0.9)";
    ctx.lineWidth = 1.5 * dpr;
    ctx.stroke();
  }
}

export function VideoTile({ cam, overlay, segmentation, alarmBorder, selected, onSelect, onToggleFocus }: Props) {
  const segRef = useRef<HTMLCanvasElement>(null);
  const segLayerRef = useRef<{ layer: SegmentationLayer; bitmap: ImageBitmap } | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const fieldRef = useRef<VectorField | null>(null);
  const lipRef = useRef<HTMLCanvasElement>(null);
  const lipLayerRef = useRef<LipLayer | null>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const lastBitmap = useRef<ImageBitmap | null>(null);
  const [hasFrame, setHasFrame] = useState(false);
  const [markMsg, setMarkMsg] = useState<{ ok: boolean; text: string } | null>(null);
  useEffect(() => {
    if (!markMsg) return;
    const t = window.setTimeout(() => setMarkMsg(null), 4000);
    return () => window.clearTimeout(t);
  }, [markMsg]);
  const markPulpeo = (e: React.MouseEvent) => {
    e.stopPropagation();
    eventsApi.mark(cam.camera_id)
      .then((r) => setMarkMsg({ ok: true, text: r.message }))
      .catch((err) => setMarkMsg({ ok: false, text: err instanceof Error ? err.message : String(err) }));
  };

  const draw = () => {
    const canvas = canvasRef.current;
    const bmp = lastBitmap.current;
    if (!canvas || !bmp) return;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    // Ajuste "contain": la imagen completa, sin deformar.
    const s = Math.min(canvas.width / bmp.width, canvas.height / bmp.height);
    const dw = bmp.width * s, dh = bmp.height * s;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, (canvas.width - dw) / 2, (canvas.height - dh) / 2, dw, dh);
  };

  useEffect(() => {
    const box = boxRef.current;
    if (!box || !cam.enabled) return;
    const unwatch = live.watch(cam.camera_id, requestWidth(box.clientWidth), (bmp) => {
      lastBitmap.current?.close();
      lastBitmap.current = bmp;
      setHasFrame(true);
      draw();
    });
    const ro = new ResizeObserver(() => {
      live.resize(cam.camera_id, requestWidth(box.clientWidth));
      draw();
      if (overlayRef.current) drawVectors(overlayRef.current, fieldRef.current);
      if (segRef.current) drawSegmentation(segRef.current, segLayerRef.current?.layer ?? null,
        segLayerRef.current?.bitmap ?? null);
      if (lipRef.current) drawLip(lipRef.current, lipLayerRef.current);
    });
    ro.observe(box);
    return () => {
      unwatch();
      ro.disconnect();
    };
  }, [cam.camera_id, cam.enabled]);

  // Capa de vectores de velocidad (solo si está activada)
  useEffect(() => {
    const canvas = overlayRef.current;
    if (!canvas) return;
    if (!overlay) { fieldRef.current = null; drawVectors(canvas, null); return; }
    return live.watchVectors(cam.camera_id, (field) => {
      fieldRef.current = field;
      drawVectors(canvas, field);
    });
  }, [cam.camera_id, overlay]);

  // Labio de rebose: siempre visible si la cámara lo tiene (rojo cuando está a la vista)
  useEffect(() => {
    const canvas = lipRef.current;
    if (!canvas) return;
    return live.watchLip(cam.camera_id, (lip) => {
      lipLayerRef.current = lip;
      drawLip(canvas, lip);
    });
  }, [cam.camera_id]);

  // Capa de segmentación de burbujas (solo si está activada)
  useEffect(() => {
    const canvas = segRef.current;
    if (!canvas) return;
    if (!segmentation) {
      segLayerRef.current?.bitmap.close();
      segLayerRef.current = null;
      drawSegmentation(canvas, null, null);
      return;
    }
    return live.watchSegmentation(cam.camera_id, (layer) => {
      const bytes = Uint8Array.from(atob(layer.png), (c) => c.charCodeAt(0));
      createImageBitmap(new Blob([bytes], { type: "image/png" })).then((bitmap) => {
        segLayerRef.current?.bitmap.close();
        segLayerRef.current = { layer, bitmap };
        drawSegmentation(canvas, layer, bitmap);
      }).catch(() => undefined);
    });
  }, [cam.camera_id, segmentation]);

  const led = ledOf(cam);
  const showOverlay = !hasFrame || !cam.enabled;
  const streaming = cam.enabled && cam.state === "TRANSMITIENDO";
  // Borde de alarma: aparece cuando la probabilidad de pulpeo, en % redondeado como
  // en el pie, alcanza el umbral, y se mantiene hold_s segundos después de la última vez. Se usa
  // el pico de los últimos 1,5 s: el estado llega cada 1 s y un pulpeo breve caería entre dos.
  const [pulpAlarm, setPulpAlarm] = useState(false);
  const hotUntil = useRef(0);
  useEffect(() => {
    const d = cam.detection;
    if (!alarmBorder?.enabled || !streaming) { hotUntil.current = 0; setPulpAlarm(false); return; }
    const p = d?.state === "activo" ? Math.max(d.pulpeo ?? -1, d.pulpeo_peak ?? -1) : -1;
    const pctNow = p >= 0 ? Math.round(p * 100) : -1;
    const hot = pctNow >= alarmBorder.threshold_pct;
    const now = performance.now();
    if (hot) hotUntil.current = now + alarmBorder.hold_s * 1000;
    const left = hotUntil.current - now;
    setPulpAlarm(hot || left > 0);
    if (!hot && left > 0) {
      const t = window.setTimeout(() => setPulpAlarm(false), left);
      return () => window.clearTimeout(t);
    }
  }, [cam.detection, alarmBorder, streaming]);

  return (
    <div className={`tile${selected ? " selected" : ""}${pulpAlarm ? " pulp-alarm" : ""}`} onClick={onSelect} onDoubleClick={onToggleFocus}>
      <div className="tile-video" ref={boxRef}>
        <canvas ref={canvasRef} />
        <canvas ref={segRef} className="vectors" />
        <canvas ref={overlayRef} className="vectors" />
        <canvas ref={lipRef} className="vectors" />
        {cam.events?.recording && streaming && (
          <span className="ev-rec" title="Guardando un evento de pulpeo (video y etiquetas)">● REC</span>
        )}
        {cam.events && streaming && (
          <button className="btn sm ev-mark" onClick={markPulpeo} onDoubleClick={(e) => e.stopPropagation()}
            disabled={!cam.events.enabled}
            title={cam.events.enabled
              ? "Marcar pulpeo: guarda los últimos segundos de esta cámara como evento, para revisarlo y reentrenar el modelo"
                + (cam.events.repeat ? ". El video se está repitiendo: los eventos automáticos ya se guardaron en la primera pasada" : "")
              : `No se guardan eventos: ${cam.events.reason}`}>
            <Flag size={13} /> Marcar pulpeo
          </button>
        )}
        {markMsg && <div className={`ev-mark-msg${markMsg.ok ? "" : " err"}`}>{markMsg.text}</div>}
        {showOverlay && (
          <div className="tile-placeholder">
            {cam.enabled && led !== "err"
              ? <LoaderCircle className="spin" size={22} />
              : <VideoOff size={22} />}
            <span>{cam.enabled ? stateLabel(cam) : "Cámara desactivada"}</span>
          </div>
        )}
      </div>
      <div className="tile-caption" title={tooltip(cam)}>
        <span className={`led ${led}`} />
        <span className="name">{cam.name}</span>
        <span className="kind" title={KIND_LABEL[cam.kind]}><KindIcon kind={cam.kind} size={15} /></span>
        <span className="tile-meta">
          {streaming ? (
            <>
              <DetectionBadge d={cam.detection} />
              {cam.cell_sunk ? <span className="m-lip sunk">Celda hundida</span>
                : cam.lip_detected ? <span className="m-lip">Labio a la vista</span> : null}
              {velocityLabel(cam) && <span className="m-vel">{velocityLabel(cam)}</span>}
              {cam.velocity_low_fps && (
                <span className="m-lowfps" title={`Se analizan ${fmt.fps(cam.analysis_fps ?? null)} FPS: con espuma real la velocidad se subestima bajo ~25 FPS`}>
                  FPS bajo</span>
              )}
              <span className="m-src mono">{shortSource(cam)}</span>
              <span className="m-fps">{fmt.fps(cam.fps)} FPS</span>
              {cam.size && <span className="m-res">{cam.size[0]}×{cam.size[1]}</span>}
              <span className="m-lat">{fmt.ms(cam.latency_ms)}</span>
            </>
          ) : (
            <span className={`m-state ${led}`}>{cam.enabled ? stateLabel(cam) : "Desactivada"}</span>
          )}
        </span>
      </div>
    </div>
  );
}
