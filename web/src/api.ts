// Tipos y llamadas REST de la API.
import type { CameraEvents } from "./events";

export type SourceKind = "file" | "rtsp" | "mjpeg";
export type Point = [number, number];

export interface FpsConfig {
  expected: number | null;
  min_valid: number;
  max_process: number | null;
}

export interface SourceConfig {
  type: SourceKind;
  uri: string;
  fps: FpsConfig;
  stale_timeout_s: number;
  open_timeout_s: number;
  mjpeg_backend: "http" | "opencv";
  pacing: "asfast" | "realtime";
  loop: boolean;
  timestamps: {
    mode: "sanitized" | "raw" | "nominal";
    max_gap_ms: number | null;
    max_gap_factor: number | null;
    nominal_fps?: number | null;
  };
}

export interface ScaleReference {
  p1: Point;
  p2: Point;
  length_mm: number;
  description?: string | null;
}

export interface Calibration {
  version: number;
  updated_at: string | null;
  image_size: [number, number] | null;
  roi_polygon: Point[];
  velocity_polygon: Point[];
  lip_polyline: Point[];
  lip_reference: boolean;
  zone_name?: string;
  extra_zones?: OverflowZone[];
  flow_angle_deg: number | null;
  scale_method: "reference" | "manual" | null;
  scale_refs: ScaleReference[];
  mm_per_px: number | null;
  mm_per_px_cv: number | null;
  scale_note: string | null;
}

/** Zona de rebose adicional: área, labio y flujo propios. */
export interface OverflowZone {
  name: string;
  roi_polygon: Point[];
  lip_polyline: Point[];
  lip_reference: boolean;
  flow_angle_deg: number | null;
}

export interface ZoneStatus {
  name: string;
  velocity_mm_s: number | null;
  velocity_px_s: number | null;
  lip_fraction: number | null;
  lip_detected: boolean | null;
  sunk: boolean | null;
}

export interface SegmentationConfig {
  border_polarity: "brillante" | "oscuro";
  proc_width: number;
  clahe_clip: number;
  blur_sigma: number;
  border_kernel: number;
  border_percentile: number;
  seed_min_distance: number;
  min_diameter_px: number;
  max_diameter_px: number;
  track_mode: "plantilla" | "centroide";
  track_min_corr: number;
  track_gate: number;
  track_max_area_ratio: number;
}

export type VelocityMethod = "burbujas" | "fase+farneback" | "farneback";

/** Detección del labio de rebose a la vista y cruce de vectores. */
export interface LipConfig {
  approach_px: number;
  min_crossing_fraction: number;
  band_px: number;
  segment_px: number;
  min_contrast: number;
  min_alignment: number;
  position_tol_px: number;
  ref_min_corr: number;
  visible_threshold: number;
  release_threshold: number;
  on_delay_s: number;
  off_delay_s: number;
  sunk_after_s: number;
}

export interface LipPreview {
  zone: string;
  zones: string[];
  lip: Point[];
  flow_angle_deg: number;
  image: string | null; // JPEG base64 del recorte ``box`` alrededor del labio
  box: [number, number, number, number];
  fraction: number;
  has_reference: boolean;
  ms: number;
  image_size: [number, number];
  segments: { p0: Point; p1: Point; visible: boolean; contrast: number; alignment: number;
              offset: number; corr: number | null }[];
}

export interface AnalysisConfig {
  velocity_method: VelocityMethod;
  velocity_window_s: number;
  velocity_proc_width: number;
  velocity_positive_only: boolean;
  velocity_reference: "labio" | "zona";
  lip: LipConfig;
  min_velocity_fps?: number;
  segmentation: SegmentationConfig;
}

export interface SegmentationStats { n: number; d10: number | null; d50: number | null; d90: number | null }

export interface SegmentationPreview {
  image: string; // JPEG base64
  stats: SegmentationStats;
  ms: number;
  mm_per_px: number | null;
}

/** Tendencia reciente: [t (s, reloj), velocidad, fracción del labio, labio a la vista, hundida]. */
export interface Trend {
  now: number;
  window_s: number;
  unit: "mm/s" | "px/s";
  lip_defined: boolean;
  points: [number, number | null, number | null, number, number][];
  events: { t: number; kind: "labio_visible" | "labio_cubierto" | "celda_hundida" | "celda_recuperada"; label: string }[];
  active: { lip_detected: boolean; sunk: boolean };
}

/** Tendencia de todas las cámaras (``GET /api/trend``). */
export interface TrendAll {
  now: number;
  window_s: number;
  cameras: (Omit<Trend, "now" | "window_s"> & { camera_id: string; name: string })[];
}

export interface CameraConfig {
  camera_id: string;
  name: string | null;
  enabled: boolean;
  source: SourceConfig;
  calibration?: Calibration;
  analysis?: AnalysisConfig;
}

/** Detección de pulpeo de la cámara; null si está desactivada. */
export interface DetectionStatus {
  state: "iniciando" | "sin_modelo" | "error" | "esperando" | "activo";
  model: string | null;
  message: string;
  probs?: Record<string, number> | null;
  label?: string | null;
  pulpeo?: number | null;
  /** máximo de la probabilidad de pulpeo en los últimos 1,5 s (el estado llega cada 1 s) */
  pulpeo_peak?: number | null;
  alarm?: boolean;
  alarm_for_s?: number | null;
}

/** Ajustes de visualización comunes a todas las pantallas (config/panel.yaml). */
export interface AlarmBorderConfig {
  enabled: boolean;
  /** probabilidad de pulpeo [%] desde la que aparece, redondeada como en el panel */
  threshold_pct: number;
  /** segundos que permanece después de la última muestra que alcanzó el umbral */
  hold_s: number;
}
export interface PanelConfig {
  alarm_border: AlarmBorderConfig;
}

export interface CameraStatus {
  camera_id: string;
  name: string;
  enabled: boolean;
  kind: SourceKind;
  uri: string;
  host: string | null;
  port: number | null;
  expected_fps: number | null;
  calibrated: boolean;
  calibration_version: number;
  detection?: DetectionStatus | null;
  /** Registro de eventos de la cámara; null si la detección está desactivada. */
  events?: CameraEvents | null;
  state: string;
  degraded: boolean;
  fps: number | null;
  size: [number, number] | null;
  latency_ms: number | null;
  frames: number;
  dropped: number;
  reconnections: number;
  ts_corrected: number;
  last_frame_age_s: number | null;
  error: string | null;
  analysis_fps?: number | null;
  velocity_low_fps?: boolean;
  lip_defined?: boolean;
  lip_fraction?: number | null;
  lip_detected?: boolean | null;
  lip_visible_s?: number | null;
  cell_sunk?: boolean | null;
  zones?: ZoneStatus[];
  velocity_mm_s: number | null;
  velocity_px_s: number | null;
  velocity_window_s: number | null;
  velocity_coherence: number | null;
  analysis_ms: number | null;
}

export interface ProbeResult {
  ok: boolean;
  error?: string;
  width?: number;
  height?: number;
  codec?: string | null;
  nominal_fps?: number | null;
  seconds?: number;
}

export const defaultSource = (type: SourceKind = "rtsp"): SourceConfig => ({
  type,
  uri: "",
  fps: { expected: 10, min_valid: 2, max_process: null },
  stale_timeout_s: 5,
  open_timeout_s: 10,
  mjpeg_backend: "http",
  pacing: "realtime",
  loop: true,
  timestamps: { mode: "sanitized", max_gap_ms: 1000, max_gap_factor: null },
});

export class ApiError extends Error {}

export async function request<T>(method: string, url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (typeof data.detail === "string") detail = data.detail;
      else if (Array.isArray(data.detail))
        detail = data.detail.map((d: { loc?: unknown[]; msg: string }) =>
          `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`).join(" · ");
    } catch {
      /* respuesta sin JSON */
    }
    throw new ApiError(detail);
  }
  return (await res.json()) as T;
}

/** Funcionalidades activas del servidor (config/app.yaml). Se cargan una vez, antes
 *  del primer dibujo (main.tsx): cambiarlas exige reiniciar `pulpeo serve`. */
export interface Features { measurement: boolean; detection: boolean; labeling: boolean }
export const features: Features = { measurement: false, detection: true, labeling: false };
export async function loadFeatures(): Promise<void> {
  try {
    const s = await request<{ features: Features }>("GET", "/api/settings");
    Object.assign(features, s.features);
  } catch {
    /* servidor antiguo o sin conexión: valores por defecto */
  }
}

export const api = {
  panelConfig: () => request<PanelConfig>("GET", "/api/panel/config"),
  savePanelConfig: (c: PanelConfig) => request<PanelConfig>("PUT", "/api/panel/config", c),
  listCameras: () => request<CameraStatus[]>("GET", "/api/cameras"),
  getCamera: (id: string) =>
    request<{ config: CameraConfig; status: CameraStatus }>("GET", `/api/cameras/${id}`),
  createCamera: (cfg: CameraConfig) => request<CameraStatus>("POST", "/api/cameras", cfg),
  updateCamera: (id: string, cfg: CameraConfig) =>
    request<CameraStatus>("PUT", `/api/cameras/${id}`, cfg),
  deleteCamera: (id: string) => request<{ ok: boolean }>("DELETE", `/api/cameras/${id}`),
  testCamera: (cfg: CameraConfig) => request<ProbeResult>("POST", "/api/cameras/test", cfg),
  saveCalibration: (id: string, c: Partial<Calibration>) =>
    request<Calibration>("PUT", `/api/cameras/${id}/calibration`, c),
  saveAnalysis: (id: string, a: AnalysisConfig) =>
    request<AnalysisConfig>("PUT", `/api/cameras/${id}/analysis`, a),
  segmentationPreview: (id: string, p: SegmentationConfig) =>
    request<SegmentationPreview>("POST", `/api/cameras/${id}/segmentation/preview`, p),
  trends: (seconds = 180) => request<TrendAll>("GET", `/api/trend?seconds=${seconds}`),
  trend: (id: string, seconds = 180) =>
    request<Trend>("GET", `/api/cameras/${id}/trend?seconds=${seconds}`),
  lipPreview: (id: string, p: LipConfig, zone = 0) =>
    request<LipPreview>("POST", `/api/cameras/${id}/lip/preview?zone=${zone}`, p),
  snapshotUrl: (id: string) => `/api/cameras/${id}/snapshot.jpg?t=${Date.now()}`,
  calibrationImageUrl: (id: string, version: number) =>
    `/api/cameras/${id}/calibration/image?version=${version}`,
  saveCalibrationImage: async (id: string, version: number, jpeg: Blob) => {
    const res = await fetch(`/api/cameras/${id}/calibration/image?version=${version}`, {
      method: "PUT", headers: { "Content-Type": "image/jpeg" }, body: jpeg,
    });
    if (!res.ok) throw new ApiError(`No se pudo guardar la imagen (${res.status})`);
  },
};
