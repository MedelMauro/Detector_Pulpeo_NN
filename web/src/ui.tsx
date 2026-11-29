// Utilidades de presentación compartidas por los componentes del panel.
import { Cctv, FileVideoCamera } from "lucide-react";
import type { CameraStatus, SourceKind } from "./api";

export type Led = "ok" | "warn" | "err" | "off";

/** Color del indicador: verde transmitiendo, ámbar conectando o degradada, rojo sin señal. */
export function ledOf(s?: CameraStatus): Led {
  if (!s || !s.enabled) return "off";
  if (s.state === "TRANSMITIENDO") return s.degraded ? "warn" : "ok";
  if (s.state === "CONECTANDO" || s.state === "RECONECTANDO") return "warn";
  return "err";
}

const STATE_LABEL: Record<string, string> = {
  TRANSMITIENDO: "Transmitiendo",
  CONECTANDO: "Conectando",
  RECONECTANDO: "Reconectando",
  FINALIZADO: "Finalizado",
  DETENIDO: "Detenido",
  DESACTIVADA: "Desactivada",
  ERROR: "Error",
};

export function stateLabel(s?: CameraStatus): string {
  if (!s) return "—";
  const base = STATE_LABEL[s.state] ?? s.state;
  return s.state === "TRANSMITIENDO" && s.degraded ? `${base} · degradada` : base;
}

export const KIND_LABEL: Record<SourceKind, string> = {
  file: "Archivo",
  rtsp: "RTSP",
  mjpeg: "MJPEG",
};

/** Ícono por tipo de fuente: cámara para streams, archivo de video para el disco. */
export function KindIcon({ kind, size = 18 }: { kind: SourceKind; size?: number }) {
  return kind === "file"
    ? <FileVideoCamera size={size} strokeWidth={1.8} />
    : <Cctv size={size} strokeWidth={1.8} />;
}

/** Dirección corta para la lista lateral: IP del stream o nombre del archivo. */
export function shortSource(s: CameraStatus): string {
  if (s.kind === "file") return s.uri.split(/[\\/]/).pop() ?? s.uri;
  return s.host ?? s.uri;
}

export function sourceLabel(s: CameraStatus): string {
  if (s.kind === "file") return s.uri.split(/[\\/]/).pop() ?? s.uri;
  return s.port ? `${s.host}:${s.port}` : s.host ?? s.uri;
}

/** Velocidad de rebose para mostrar: en mm/s si la cámara tiene escala; si no, en px/s. */
export function velocityLabel(s: CameraStatus): string | null {
  if (s.velocity_mm_s != null) return `${s.velocity_mm_s.toFixed(1)} mm/s`;
  if (s.velocity_px_s != null) return `${s.velocity_px_s.toFixed(1)} px/s`;
  return null;
}

export const fmt = {
  fps: (v: number | null | undefined) => (v == null ? "—" : v.toFixed(1)),
  ms: (v: number | null | undefined) => (v == null ? "—" : `${Math.round(v)} ms`),
  int: (v: number | null | undefined) => (v == null ? "—" : v.toLocaleString("es-CL")),
  size: (v: [number, number] | null | undefined) => (v ? `${v[0]} × ${v[1]}` : "—"),
  age: (v: number | null | undefined) => (v == null ? "—" : v < 1 ? "< 1 s" : `${v.toFixed(0)} s`),
};
