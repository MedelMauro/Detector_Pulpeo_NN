// Grilla de video con todas las cámaras configuradas. En modo "auto" elige el número de
// columnas que hace más grandes las celdas sin necesidad de desplazarse.
import { useLayoutEffect, useRef, useState } from "react";
import type { AlarmBorderConfig, CameraStatus } from "../api";
import { VideoTile } from "./VideoTile";

export type GridMode = "auto" | 1 | 2 | 3 | 4 | 5;

interface Props {
  cameras: CameraStatus[];
  mode: GridMode;
  overlay: boolean;
  segmentation: boolean;
  alarmBorder: AlarmBorderConfig | null;
  focusId: string | null;
  selectedId: string | null;
  onSelect: (id: string) => void;
  onToggleFocus: (id: string) => void;
}

const GAP = 12;
const CAPTION = 54; // alto del pie de cada celda (px), con los datos en dos líneas

function bestColumns(n: number, width: number, height: number): number {
  let best = 1, bestArea = 0;
  for (let cols = 1; cols <= n; cols++) {
    const rows = Math.ceil(n / cols);
    const tileW = (width - GAP * (cols - 1)) / cols;
    const maxVideoH = (height - GAP * (rows - 1)) / rows - CAPTION;
    const w = Math.min(tileW, maxVideoH * 16 / 9);
    if (w > bestArea) { bestArea = w; best = cols; }
  }
  return best;
}

export function VideoGrid({ cameras, mode, overlay, segmentation, alarmBorder, focusId, selectedId, onSelect, onToggleFocus }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 1200, h: 700 });

  useLayoutEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    // Se mide de inmediato (no se espera al primer aviso del observador) y en cada cambio.
    const measure = () => setSize({ w: el.clientWidth - 28, h: el.clientHeight - 18 });
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const shown = focusId ? cameras.filter((c) => c.camera_id === focusId) : cameras;
  const cols = shown.length === 0 ? 1
    : mode === "auto" ? bestColumns(shown.length, size.w, size.h) : Math.min(mode, shown.length);
  // En modo automático se limita el ancho para que todas las filas quepan en pantalla.
  const rows = Math.ceil(shown.length / cols);
  const maxTileW = ((size.h - GAP * (rows - 1)) / rows - CAPTION) * 16 / 9;
  const gridW = mode === "auto" ? Math.min(size.w, cols * maxTileW + GAP * (cols - 1)) : undefined;

  return (
    <div className="grid-wrap" ref={wrapRef}>
      <div
        className="video-grid"
        style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`, width: gridW, margin: "0 auto" }}
      >
        {shown.map((c) => (
          <VideoTile
            key={c.camera_id}
            cam={c}
            overlay={overlay}
            segmentation={segmentation}
            alarmBorder={alarmBorder}
            selected={c.camera_id === selectedId}
            onSelect={() => onSelect(c.camera_id)}
            onToggleFocus={() => onToggleFocus(c.camera_id)}
          />
        ))}
      </div>
    </div>
  );
}
