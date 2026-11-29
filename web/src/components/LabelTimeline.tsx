// Línea de tiempo de la vista de etiquetado, al estilo de un editor de
// video: regla, tira de miniaturas (con vista previa al pasar el puntero), pista de estado,
// pistas de calidad, marcas de inicio y fin, y cabezal. Rueda: desplaza; Ctrl + rueda: zoom.
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { PointerEvent as RPointerEvent } from "react";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import { CLASS, exclusive, fmtTime, indexAt, labelingApi } from "../labeling";
import type { ClipIndex, Iv } from "../labeling";

interface Props {
  clip: string;
  index: ClipIndex;
  ivs: Iv[];
  t: number; // tiempo del cuadro actual
  markIn: number | null;
  markOut: number | null;
  selected: number | null;
  follow: boolean; // seguir el cabezal (reproducción)
  onSeek: (t: number) => void;
  onSelect: (id: number | null) => void;
  onEdge: (id: number, edge: "inicio" | "fin", t: number, done: boolean) => void;
}

const RULER_H = 22, FILM_H = 56, STATE_H = 30, LANE_H = 18, GAP = 4;
const LANES: { id: string; label: string; top: number; h: number }[] = [
  { id: "ruler", label: "Tiempo", top: 0, h: RULER_H },
  { id: "film", label: "Vista previa", top: RULER_H + GAP, h: FILM_H },
  { id: "estado", label: "Estado", top: RULER_H + FILM_H + 2 * GAP, h: STATE_H },
  { id: "camara_sucia", label: "Cámara sucia", top: RULER_H + FILM_H + STATE_H + 3 * GAP, h: LANE_H },
  { id: "costrones", label: "Costrones", top: RULER_H + FILM_H + STATE_H + LANE_H + 4 * GAP, h: LANE_H },
];
const TOTAL_H = LANES[4].top + LANE_H + 6;
const MAX_PPS = 400;
const STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];

const laneOf = (iv: Iv) => (exclusive(iv.clase) ? LANES[2] : iv.clase === "camara_sucia" ? LANES[3] : LANES[4]);

export function LabelTimeline(p: Props) {
  const { index, ivs } = p;
  const dur = Math.max(index.duration_s, 0.1);
  const scrollRef = useRef<HTMLDivElement>(null);
  const [view, setView] = useState({ left: 0, width: 800 });
  const [pps, setPps] = useState<number | null>(null); // null: todo el clip a la vista
  const [hover, setHover] = useState<{ x: number; t: number } | null>(null);
  const fit = Math.max(view.width - 4, 50) / dur;
  const k = pps === null ? fit : Math.min(Math.max(pps, fit), MAX_PPS);
  const kRef = useRef(k), fitRef = useRef(fit), pendingScroll = useRef<number | null>(null);
  kRef.current = k;
  fitRef.current = fit;
  const scrub = useRef<"seek" | null>(null);

  // Tamaño visible y posición del desplazamiento.
  useEffect(() => {
    const el = scrollRef.current!;
    const update = () => setView({ left: el.scrollLeft, width: el.clientWidth });
    const ro = new ResizeObserver(update);
    ro.observe(el);
    update();
    return () => ro.disconnect();
  }, []);

  // Clip nuevo: todo el clip a la vista.
  useEffect(() => {
    setPps(null);
    if (scrollRef.current) scrollRef.current.scrollLeft = 0;
  }, [index.key]);

  // Rueda: desplazamiento horizontal; con Ctrl, zoom alrededor del puntero.
  useEffect(() => {
    const el = scrollRef.current!;
    const onWheel = (e: WheelEvent) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        const x = e.clientX - el.getBoundingClientRect().left;
        const tAt = (el.scrollLeft + x) / kRef.current;
        const nk = Math.min(Math.max(kRef.current * Math.exp(-e.deltaY * 0.0015), fitRef.current), MAX_PPS);
        pendingScroll.current = tAt * nk - x;
        setPps(nk);
      } else if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
        e.preventDefault();
        el.scrollLeft += e.deltaY;
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  useLayoutEffect(() => {
    if (pendingScroll.current !== null && scrollRef.current) {
      scrollRef.current.scrollLeft = Math.max(0, pendingScroll.current);
      pendingScroll.current = null;
    }
  }, [k]);

  // Durante la reproducción, el cabezal se mantiene a la vista.
  useEffect(() => {
    const el = scrollRef.current;
    if (!el || !p.follow) return;
    const x = p.t * k;
    if (x < el.scrollLeft || x > el.scrollLeft + el.clientWidth - 20) el.scrollLeft = x - el.clientWidth * 0.2;
  }, [p.t, p.follow, k]);

  const zoomBy = (f: number) => {
    const el = scrollRef.current!;
    const x = p.t * k - el.scrollLeft; // el cabezal queda en el mismo lugar
    const nk = Math.min(Math.max(k * f, fit), MAX_PPS);
    pendingScroll.current = p.t * nk - Math.min(Math.max(x, 0), el.clientWidth);
    setPps(nk);
  };

  const timeAt = (clientX: number) => {
    const el = scrollRef.current!;
    return Math.min(Math.max((clientX - el.getBoundingClientRect().left + el.scrollLeft) / k, 0), dur);
  };

  const onScrubDown = (e: RPointerEvent) => {
    if (e.button !== 0) return;
    (e.target as Element).setPointerCapture(e.pointerId);
    scrub.current = "seek";
    p.onSeek(timeAt(e.clientX));
  };
  const onScrubMove = (e: RPointerEvent, film: boolean) => {
    const t = timeAt(e.clientX);
    if (scrub.current) p.onSeek(t);
    if (film) setHover({ x: e.clientX - scrollRef.current!.getBoundingClientRect().left, t });
  };
  const onScrubUp = () => { scrub.current = null; };

  // Arrastre de un borde de intervalo (se ajusta al inicio de un cuadro).
  const snap = (t: number) => (t >= dur - 1e-6 ? index.duration_s : index.times[indexAt(index.times, t + 1e-6)]);
  const edgeDown = (e: RPointerEvent, iv: Iv, edge: "inicio" | "fin") => {
    e.stopPropagation();
    if (e.button !== 0) return;
    const target = e.target as Element;
    target.setPointerCapture(e.pointerId);
    p.onSelect(iv.id);
    const move = (ev: PointerEvent) => p.onEdge(iv.id, edge, snap(timeAt(ev.clientX)), false);
    const up = (ev: PointerEvent) => {
      p.onEdge(iv.id, edge, snap(timeAt(ev.clientX)), true);
      target.removeEventListener("pointermove", move as EventListener);
      target.removeEventListener("pointerup", up as EventListener);
    };
    target.addEventListener("pointermove", move as EventListener);
    target.addEventListener("pointerup", up as EventListener);
  };

  // Elementos visibles.
  const t0 = view.left / k, t1 = (view.left + view.width) / k;
  const step = STEPS.find((s) => s * k >= 80) ?? 3600;
  const ticks: number[] = [];
  for (let s = Math.floor(t0 / step) * step; s <= Math.min(t1, dur) + 1e-9; s += step) ticks.push(s);
  const [pw, ph] = index.proxy_size;
  const tileW = Math.max(24, Math.round((FILM_H - 4) * (pw / Math.max(ph, 1))));
  const tiles: { n: number; j: number }[] = [];
  for (let n = Math.floor(view.left / tileW); n * tileW <= Math.min(view.left + view.width, dur * k); n++) {
    const tc = Math.min((n + 0.5) * tileW / k, dur);
    tiles.push({ n, j: indexAt(index.thumb_times, tc) });
  }
  const innerW = Math.ceil(dur * k) + 2;
  const band = p.markIn !== null
    ? [Math.min(p.markIn, p.markOut ?? p.t), Math.max(p.markIn, p.markOut ?? p.t)] : null;
  const hoverThumb = hover ? indexAt(index.thumb_times, hover.t) : 0;

  return (
    <div className="tl">
      <div className="tl-head">
        <span className="section-title" style={{ margin: 0 }}>Línea de tiempo</span>
        <span className="muted mono">{fmtTime(p.t, 2)} / {fmtTime(index.duration_s, 1)}</span>
        <div className="spacer" />
        <span className="muted" style={{ fontSize: 11.5 }}>Rueda: desplazar · Ctrl + rueda: zoom · arrastre en la tira: buscar</span>
        <button className="btn icon sm" title="Alejar" onClick={() => zoomBy(1 / 1.6)}><ZoomOut size={14} /></button>
        <button className="btn icon sm" title="Acercar" onClick={() => zoomBy(1.6)}><ZoomIn size={14} /></button>
        <button className="btn sm" title="Todo el clip a la vista" onClick={() => setPps(null)}>
          <Maximize2 size={13} /> Ajustar
        </button>
      </div>
      <div className="tl-body" style={{ height: TOTAL_H }}>
        <div className="tl-gutter">
          {LANES.map((l) => (
            <div key={l.id} className="tl-lane-label" style={{ top: l.top, height: l.h }}>{l.label}</div>
          ))}
        </div>
        <div className="tl-scroll" ref={scrollRef}
          onScroll={(e) => setView({ left: e.currentTarget.scrollLeft, width: e.currentTarget.clientWidth })}>
          <div className="tl-inner" style={{ width: innerW, height: TOTAL_H }}>
            {/* regla */}
            <div className="tl-ruler" style={{ height: RULER_H }}
              onPointerDown={onScrubDown} onPointerMove={(e) => onScrubMove(e, false)} onPointerUp={onScrubUp}>
              {ticks.map((s) => (
                <div key={s} className="tl-tick" style={{ left: s * k }}><span>{fmtTime(s, step < 1 ? 1 : 0)}</span></div>
              ))}
            </div>
            {/* tira de miniaturas */}
            <div className="tl-film" style={{ top: LANES[1].top, height: FILM_H }}
              onPointerDown={onScrubDown} onPointerMove={(e) => onScrubMove(e, true)} onPointerUp={onScrubUp}
              onPointerLeave={() => setHover(null)}>
              {tiles.map(({ n, j }) => (
                <img key={n} src={labelingApi.thumbUrl(p.clip, index.key, j)} draggable={false} alt=""
                  style={{ left: n * tileW, width: tileW, height: FILM_H - 4 }} />
              ))}
            </div>
            {/* pistas */}
            {LANES.slice(2).map((l) => (
              <div key={l.id} className="tl-track" style={{ top: l.top, height: l.h }}
                onPointerDown={(e) => { if (e.button === 0) { p.onSelect(null); p.onSeek(timeAt(e.clientX)); } }} />
            ))}
            {ivs.map((iv) => {
              if (iv.fin < t0 - 1 || iv.inicio > t1 + 1) return null;
              const lane = laneOf(iv), c = CLASS[iv.clase];
              const w = Math.max((iv.fin - iv.inicio) * k, 3);
              return (
                <div key={iv.id} className={`tl-iv${iv.id === p.selected ? " sel" : ""}${iv.clase === "incierto" ? " hatch" : ""}`}
                  style={{ left: iv.inicio * k, width: w, top: lane.top + 1, height: lane.h - 2, ["--c" as string]: c.color }}
                  title={`${c.label}: ${fmtTime(iv.inicio, 2)} – ${fmtTime(iv.fin, 2)} (${(iv.fin - iv.inicio).toFixed(1)} s)${iv.revisor ? ` · revisado por ${iv.revisor}` : ""}`}
                  onPointerDown={(e) => { e.stopPropagation(); if (e.button === 0) p.onSelect(iv.id); }}
                  onDoubleClick={() => p.onSeek(iv.inicio)}>
                  {w > 56 && lane.h >= STATE_H && <span>{c.label}</span>}
                  <div className="tl-h l" onPointerDown={(e) => edgeDown(e, iv, "inicio")} />
                  <div className="tl-h r" onPointerDown={(e) => edgeDown(e, iv, "fin")} />
                </div>
              );
            })}
            {/* selección entre las marcas de inicio y fin */}
            {band && (
              <div className="tl-band" style={{ left: band[0] * k, width: Math.max((band[1] - band[0]) * k, 1), top: RULER_H, height: TOTAL_H - RULER_H }} />
            )}
            {p.markIn !== null && <div className="tl-mark" style={{ left: p.markIn * k }}><span>I</span></div>}
            {p.markOut !== null && <div className="tl-mark out" style={{ left: p.markOut * k }}><span>O</span></div>}
            {/* cabezal */}
            <div className="tl-playhead" style={{ left: p.t * k, height: TOTAL_H }} />
          </div>
        </div>
        {hover && (
          <div className="tl-preview" style={{ left: 96 + Math.min(Math.max(hover.x - 90, 0), view.width - 180), top: LANES[1].top - 118 }}>
            <img src={labelingApi.thumbUrl(p.clip, index.key, hoverThumb)} alt="" />
            <span className="mono">{fmtTime(hover.t, 1)}</span>
          </div>
        )}
      </div>
    </div>
  );
}
