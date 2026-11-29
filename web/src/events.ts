// Registro de eventos de pulpeo: tipos y llamadas REST (src/pulpeo/api/events.py).
import { request } from "./api";

export type EventKind = "alarma" | "dudoso" | "manual";
export type EventStatus = "pendiente" | "aceptado" | "rechazado";

export interface EventsConfig {
  enabled: boolean;
  dir: string;
  pre_s: number;
  post_s: number;
  max_event_s: number;
  fps_max: number;
  jpeg_quality: number;
  save_uncertain: boolean;
  uncertain_threshold: number;
  manual_s: number;
  include_file_sources: boolean;
  max_size_gb: number;
  when_full: "sobrescribir" | "detener";
  protect_validated: boolean;
}

export interface EventsSummary {
  enabled: boolean;
  counts: Record<EventStatus, number>;
  total: number;
  /** cámaras y días (locales, AAAA-MM-DD) con eventos, para los filtros */
  cameras: string[];
  days: string[];
  pending_bytes: number;
  size_bytes: number;
  max_bytes: number;
  full: boolean;
  when_full: "sobrescribir" | "detener";
  discarded: number;
  deleted: number;
  warning: string | null;
  last_saved: string | null;
  pending_writes: number;
}

export interface EventItem {
  id: string;
  camera_id: string;
  start_utc: string;
  day: string;
  duration_s: number;
  kind: EventKind;
  p_max: number | null;
  alarm: boolean;
  truncated: boolean;
  model: string | null;
  status: EventStatus;
  reviewer: string | null;
  bytes: number;
}

/** [inicio, fin, clase] en segundos desde el inicio del clip. */
export type Span = [number, number, string];

export interface EventDetail extends EventItem {
  times: number[];
  event: {
    tipo: EventKind; disparo_s: number; marca_manual_s: number | null; alarma: boolean;
    truncado: boolean; p_max: number | null; t_p_max_s: number; modelo: string | null;
    umbrales: { activacion: number | null; desactivacion: number | null; dudoso: number | null };
    pre_s: number; post_s: number;
  };
  curve: [number, number | null, number][];
  proposal: { base: "alarma" | "dudoso" | null; intervalos: Span[] };
  labels: Span[];
  revision: { decision: string; revisor: string; fecha_utc: string; clase: string; calidad: string[] } | null;
  width: number;
  height: number;
  source_kind: string;
  labeling_clip: string | null;
}

/** Estado de la captura de una cámara (``CameraStatus.events``). */
export interface CameraEvents {
  enabled: boolean;
  reason: string;
  recording: boolean;
  /** cámara de archivo en su segunda pasada o más: no se repiten los eventos automáticos */
  repeat?: boolean;
  kind: EventKind | null;
  buffer_s: number;
  saved: number;
  discarded: number;
}

/** Filtros del listado del panel (todos opcionales). */
export interface EventFilters {
  camera: string;
  kinds: EventKind[];
  /** puntaje = probabilidad máxima de pulpeo del evento, en % */
  pMin: number;
  pMax: number;
  since: string;
  until: string;
  sort: "fecha" | "puntaje";
}
export const NO_FILTERS: EventFilters = { camera: "", kinds: [], pMin: 0, pMax: 100, since: "", until: "", sort: "fecha" };

/** Cuántos filtros están activos (el orden no cuenta). */
export const activeFilters = (f: EventFilters) =>
  [f.camera, f.kinds.length, f.pMin > 0 || f.pMax < 100, f.since || f.until].filter(Boolean).length;

function filterQuery(f: EventFilters, status?: EventStatus): string {
  const p = new URLSearchParams();
  if (status) p.set("status", status);
  if (f.camera) p.set("camera", f.camera);
  if (f.kinds.length) p.set("kind", f.kinds.join(","));
  if (f.pMin > 0) p.set("p_min", String(f.pMin / 100));
  if (f.pMax < 100) p.set("p_max", String(f.pMax / 100));
  if (f.since) p.set("since", f.since);
  if (f.until) p.set("until", f.until);
  return p.toString();
}

const q = (id: string) => `id=${encodeURIComponent(id)}`;

export const eventsApi = {
  config: () => request<EventsConfig>("GET", "/api/events/config"),
  saveConfig: (c: EventsConfig) => request<EventsConfig>("PUT", "/api/events/config", c),
  summary: () => request<EventsSummary>("GET", "/api/events/summary"),
  list: (status?: EventStatus, f: EventFilters = NO_FILTERS) =>
    request<EventItem[]>("GET", `/api/events?${filterQuery(f, status)}&sort=${f.sort}`),
  counts: (f: EventFilters) =>
    request<Record<EventStatus, number> & { total: number }>("GET", `/api/events/counts?${filterQuery(f)}`),
  purge: (scope: "pendientes" | "todos") =>
    request<{ deleted: number; bytes: number }>("POST", "/api/events/purge", { scope }),
  detail: (id: string) => request<EventDetail>("GET", `/api/events/detail?${q(id)}`),
  frameUrl: (id: string, i: number) => `/api/events/frame?${q(id)}&i=${i}`,
  thumbUrl: (id: string) => `/api/events/thumb?${q(id)}`,
  review: (id: string, decision: "aceptar" | "rechazar", reviewer: string, state = "rebose_normal",
           quality: string[] = []) =>
    request<EventItem>("POST", "/api/events/review", { id, decision, reviewer, state, quality }),
  reopen: (id: string) => request<EventItem>("POST", "/api/events/reopen", { id }),
  remove: (id: string) => request<{ ok: boolean }>("DELETE", `/api/events?${q(id)}`),
  mark: (cameraId: string) =>
    request<{ ok: boolean; message: string }>("POST", `/api/cameras/${encodeURIComponent(cameraId)}/events/mark`),
};

export const KIND_INFO: Record<EventKind, { label: string; color: string; hint: string }> = {
  alarma: { label: "Alarma", color: "#e5484d", hint: "La alarma de pulpeo se activó" },
  dudoso: { label: "Dudoso", color: "#e8a317", hint: "Probabilidad alta, pero sin alarma" },
  manual: { label: "Manual", color: "#2f9fd8", hint: "Marcado por el operador" },
};

export const STATUS_INFO: Record<EventStatus, { label: string; color: string }> = {
  pendiente: { label: "Pendiente", color: "#8b95a7" },
  aceptado: { label: "Pulpeo", color: "#e5484d" },
  rechazado: { label: "Sin pulpeo", color: "#22a06b" },
};

export const fmtBytes = (b: number) =>
  b >= 1024 ** 3 ? `${(b / 1024 ** 3).toFixed(2)} GB` : b >= 1024 ** 2 ? `${(b / 1024 ** 2).toFixed(1)} MB`
    : `${Math.round(b / 1024)} KB`;

export const fmtLocal = (iso: string) => {
  const d = new Date(iso);
  return {
    date: d.toLocaleDateString("es-CL", { day: "2-digit", month: "2-digit" }),
    time: d.toLocaleTimeString("es-CL", { hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23" }),
  };
};
