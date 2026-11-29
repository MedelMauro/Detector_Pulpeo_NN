// Vista de etiquetado: tipos, llamadas a la API y edición de
// intervalos. Los tiempos están en segundos desde el primer cuadro del clip, calculados por el
// servidor igual que en la extracción del conjunto de datos.
import { request } from "./api";

export type ClassId =
  | "rebose_normal" | "pulpeo" | "celda_hundida" | "celda_vacia"
  | "camara_sucia" | "costrones" | "incierto";
export type Family = "estado" | "calidad" | "incierto";

export interface ClassDef {
  id: ClassId;
  label: string;
  family: Family;
  key: string; // atajo de teclado
  color: string;
  tag?: string; // abreviatura en el resumen de condiciones (naming.py)
}

// Colores con significado: rojo = pulpeo (la alarma), verde = normal, ámbar = hundida.
export const CLASSES: ClassDef[] = [
  { id: "rebose_normal", label: "Rebose normal", family: "estado", key: "N", color: "#22a06b" },
  { id: "pulpeo", label: "Pulpeo", family: "estado", key: "P", color: "#e5484d", tag: "pulpeo" },
  { id: "celda_hundida", label: "Celda hundida", family: "estado", key: "H", color: "#e8a317", tag: "hundida" },
  { id: "celda_vacia", label: "Celda vacía", family: "estado", key: "V", color: "#8e6cef", tag: "vacia" },
  { id: "incierto", label: "Incierto", family: "incierto", key: "U", color: "#8b95a7" },
  { id: "camara_sucia", label: "Cámara sucia", family: "calidad", key: "S", color: "#a47148", tag: "sucia" },
  { id: "costrones", label: "Costrones", family: "calidad", key: "C", color: "#2f9fd8", tag: "costrones" },
];
export const CLASS: Record<ClassId, ClassDef> = Object.fromEntries(CLASSES.map((c) => [c.id, c])) as Record<ClassId, ClassDef>;
/** El estado y el incierto comparten la pista "Estado": nunca se superponen. */
export const exclusive = (c: ClassId) => CLASS[c].family !== "calidad";

export interface ClipStatus {
  state: "sin_indice" | "en_cola" | "procesando" | "listo" | "error";
  progress: number;
  message: string;
}

export interface ClipItem {
  id: string;
  name: string;
  folder: string;
  size_mb: number;
  labeled: boolean;
  labels_file: string | null;
  camera_id: string | null;
  start: string | null; // ISO; termina en +00:00 si es UTC (si no, hora local del nombre)
  intervals: number;
  tag: string | null;
  key: string;
  status: ClipStatus;
  /** pendiente (sin etiquetas), etiquetado o evento (data/eventos). */
  group: "pendiente" | "etiquetado" | "evento";
  location: string;
  partition: "entrenamiento" | "validacion" | "prueba" | "reserva" | null;
}

export interface ClipIndex {
  key: string;
  frames: number;
  times: number[];
  duration_s: number;
  width: number;
  height: number;
  proxy_size: [number, number];
  fps_median: number | null;
  thumb_step_s: number;
  thumb_times: number[];
}

export interface LabelRow {
  inicio: number;
  fin: number;
  clase: ClassId;
  etiquetador: string;
  revisor: string;
  notas: string;
}
export interface Iv extends LabelRow { id: number }

export interface ClipLabels { clip: string; intervals: LabelRow[]; csv: string | null }
export interface SaveResult {
  clip: string; previous: string; moved: boolean; note: string | null;
  csv: string; intervals: number; issues: string[];
}

const q = (clip: string) => `clip=${encodeURIComponent(clip)}`;

export const labelingApi = {
  clips: () => request<ClipItem[]>("GET", "/api/labeling/clips"),
  status: (clip: string) => request<ClipStatus>("GET", `/api/labeling/status?${q(clip)}`),
  requestIndex: (clip: string) => request<ClipStatus>("POST", `/api/labeling/index?${q(clip)}`),
  index: (clip: string) => request<ClipIndex>("GET", `/api/labeling/index?${q(clip)}`),
  labels: (clip: string) => request<ClipLabels>("GET", `/api/labeling/labels?${q(clip)}`),
  save: (clip: string, intervals: LabelRow[]) =>
    request<SaveResult>("PUT", `/api/labeling/labels?${q(clip)}`, { intervals }),
  frameUrl: (clip: string, key: string, i: number) => `/api/labeling/frame?${q(clip)}&i=${i}&k=${key}`,
  thumbUrl: (clip: string, key: string, j: number) => `/api/labeling/thumb?${q(clip)}&j=${j}&k=${key}`,
};

// -- tiempo -------------------------------------------------------------------------------
/** Índice del último valor ≤ t (búsqueda binaria); 0 si t es anterior al primero. */
export function indexAt(times: number[], t: number): number {
  if (!times.length || t <= times[0]) return 0;
  let lo = 0, hi = times.length - 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (times[mid] <= t) lo = mid; else hi = mid - 1;
  }
  return lo;
}

/** Fin (excluido) del cuadro i: el inicio del siguiente o el fin del clip. */
export const frameEnd = (ix: ClipIndex, i: number) => (i + 1 < ix.frames ? ix.times[i + 1] : ix.duration_s);

export function fmtTime(s: number, decimals = 1): string {
  const sign = s < 0 ? "-" : "";
  s = Math.abs(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  const sec = (s % 60).toFixed(decimals).padStart(decimals ? 3 + decimals : 2, "0");
  return h ? `${sign}${h}:${String(m).padStart(2, "0")}:${sec}` : `${sign}${m}:${sec}`;
}

/** "75.5", "1:15.5" o "0:01:15,5" → segundos (igual que parse_time en labels.py). */
export function parseTime(text: string): number | null {
  const m = /^\s*(?:(\d+):)?(?:(\d+):)?(\d+(?:[.,]\d+)?)\s*$/.exec(text);
  if (!m) return null;
  const sec = parseFloat(m[3].replace(",", "."));
  if (m[1] !== undefined && m[2] !== undefined) return +m[1] * 3600 + +m[2] * 60 + sec;
  if (m[1] !== undefined) return +m[1] * 60 + sec;
  return sec;
}

// -- edición de intervalos ----------------------------------------------------------------
let nextId = 1;
export const withId = (r: LabelRow): Iv => ({ ...r, id: nextId++ });
const EPS = 1e-6;
const sortIvs = (l: Iv[]) => [...l].sort((a, b) => a.inicio - b.inicio || a.fin - b.fin);

/** Inserta un intervalo. En la pista de estado recorta, divide o reemplaza lo que pisa
 *  (como "sobrescribir" en un editor de video); en calidad se une con los de su misma clase. */
export function insertInterval(list: Iv[], iv: Iv): Iv[] {
  if (iv.fin - iv.inicio < EPS) return list;
  const out: Iv[] = [];
  if (exclusive(iv.clase)) {
    for (const o of list) {
      if (!exclusive(o.clase) || o.fin <= iv.inicio + EPS || o.inicio >= iv.fin - EPS) { out.push(o); continue; }
      if (o.inicio < iv.inicio - EPS) out.push({ ...o, fin: iv.inicio });
      if (o.fin > iv.fin + EPS) out.push({ ...o, id: o.inicio < iv.inicio - EPS ? nextId++ : o.id, inicio: iv.fin });
    }
    out.push(iv);
  } else {
    let merged = { ...iv };
    for (const o of list) {
      if (o.clase === iv.clase && o.fin >= merged.inicio - EPS && o.inicio <= merged.fin + EPS) {
        merged = { ...merged, inicio: Math.min(o.inicio, merged.inicio), fin: Math.max(o.fin, merged.fin),
          revisor: merged.revisor || o.revisor, notas: merged.notas || o.notas };
      } else out.push(o);
    }
    out.push(merged);
  }
  return sortIvs(out);
}

/** Completa con rebose normal los huecos de la pista de estado (todo el clip queda etiquetado). */
export function fillNormal(list: Iv[], duration: number, etiquetador: string): Iv[] {
  const ex = sortIvs(list.filter((l) => exclusive(l.clase)));
  const gaps: Iv[] = [];
  let t = 0;
  for (const o of ex) {
    if (o.inicio > t + 0.01) gaps.push(withId({ inicio: t, fin: o.inicio, clase: "rebose_normal", etiquetador, revisor: "", notas: "" }));
    t = Math.max(t, o.fin);
  }
  if (duration > t + 0.01) gaps.push(withId({ inicio: t, fin: duration, clase: "rebose_normal", etiquetador, revisor: "", notas: "" }));
  return sortIvs([...list, ...gaps]);
}

/** Límites para mover un borde sin pisar a los vecinos de la misma pista. */
export function edgeLimits(list: Iv[], iv: Iv, duration: number): [number, number] {
  let lo = 0, hi = duration;
  for (const o of list) {
    if (o.id === iv.id) continue;
    const same = exclusive(iv.clase) ? exclusive(o.clase) : o.clase === iv.clase;
    if (!same) continue;
    if (o.fin <= iv.inicio + EPS) lo = Math.max(lo, o.fin);
    if (o.inicio >= iv.fin - EPS) hi = Math.min(hi, o.inicio);
  }
  return [lo, hi];
}

/** Fracción del clip cubierta por la pista de estado. */
export function coverage(list: Iv[], duration: number): number {
  if (duration <= 0) return 0;
  return list.filter((l) => exclusive(l.clase)).reduce((s, l) => s + (l.fin - l.inicio), 0) / duration;
}
