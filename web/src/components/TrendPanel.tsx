// Tendencia de los últimos 3 minutos de TODAS las cámaras en un mismo gráfico, para
// compararlas: una línea por cámara con su color (orden fijo de la
// paleta categórica), leyenda que permite ocultar o mostrar cada una, etiqueta directa al final
// de cada línea, bandas del labio de la cámara seleccionada y alarmas de todas las cámaras.
// La señal puede verse cruda, filtrada (media móvil de X segundos) o ambas.
import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, CircleCheck } from "lucide-react";
import { api } from "../api";
import type { TrendAll } from "../api";

const WINDOW_S = 180;
const H = 190; // alto del gráfico [px]
const PAD = { l: 44, r: 118, t: 14, b: 22 };

// Paleta categórica validada (scripts/validate_palette.js de la guía dataviz): 7 espacios en
// orden fijo. El rojo (espacio 8) se reserva para las alarmas del labio.
const SERIES = {
  dark: ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9"],
  light: ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"],
};
const MAX_SERIES = SERIES.dark.length;

function ago(s: number): string {
  if (s < 60) return `hace ${Math.max(0, Math.round(s))} s`;
  const m = Math.floor(s / 60), r = Math.round(s % 60);
  return `hace ${m} min${r ? ` ${r} s` : ""}`;
}
const clock = (t: number) => new Date(t * 1000).toLocaleTimeString("es-CL", { hour12: false });

type Pts = TrendAll["cameras"][0]["points"];

/** Intervalos continuos en que ``flag`` vale 1 (índice 3 = labio, 4 = celda hundida). */
function runs(points: Pts, idx: 3 | 4): [number, number][] {
  const out: [number, number][] = [];
  let start: number | null = null;
  points.forEach((p, i) => {
    if (p[idx] && start === null) start = p[0];
    if (start !== null && (!p[idx] || i === points.length - 1)) { out.push([start, p[0]]); start = null; }
  });
  return out;
}

function niceTicks(max: number, n = 4): number[] {
  const raw = max / n, mag = 10 ** Math.floor(Math.log10(raw || 1));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= raw) ?? raw;
  const ticks = [];
  for (let v = 0; v <= max + 1e-9; v += step) ticks.push(Number(v.toFixed(6)));
  return ticks;
}

function loadHidden(): string[] {
  try { return JSON.parse(localStorage.getItem("pulpeo.trend.hidden") ?? "[]"); } catch { return []; }
}

type ShowMode = "cruda" | "filtrada" | "ambas";
function loadPref<T>(key: string, fallback: T): T {
  try { const v = localStorage.getItem(`pulpeo.trend.${key}`); return v === null ? fallback : JSON.parse(v); }
  catch { return fallback; }
}
function savePref(key: string, v: unknown) {
  try { localStorage.setItem(`pulpeo.trend.${key}`, JSON.stringify(v)); } catch { /* sin almacenamiento */ }
}

/** Media móvil por tiempo (ventana hacia atrás de ``win`` s): vale con FPS variable.
 * Se entrega solo donde la ventana tiene datos de al menos el 80 % de su duración. */
function movingAverage(points: Pts, win: number): Pts {
  const out: Pts = [];
  let j = 0, sum = 0, n = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (p[1] != null) { sum += p[1]; n++; }
    while (points[j][0] <= p[0] - win) {
      if (points[j][1] != null) { sum -= points[j][1] as number; n--; }
      j++;
    }
    const covered = p[0] - points[0][0] >= 0.8 * win;
    out.push([p[0], n > 0 && covered ? sum / n : null, p[2], p[3], p[4]]);
  }
  return out;
}

interface Props {
  cameraIds: string[]; // orden de la lista lateral: define el color de cada cámara
  selectedId: string | null;
  onSelect: (id: string) => void;
}

export function TrendPanel({ cameraIds, selectedId, onSelect }: Props) {
  const [data, setData] = useState<TrendAll | null>(null);
  const [w, setW] = useState(600);
  const [hoverT, setHoverT] = useState<number | null>(null);
  const [hidden, setHidden] = useState<string[]>(loadHidden);
  const [mode, setMode] = useState<ShowMode>(() => loadPref<ShowMode>("mode", "ambas"));
  const [maWin, setMaWin] = useState<number>(() => loadPref<number>("ma_s", 10));
  useEffect(() => savePref("mode", mode), [mode]);
  useEffect(() => savePref("ma_s", maWin), [maWin]);
  const boxRef = useRef<HTMLDivElement>(null);
  const theme = document.documentElement.dataset.theme === "light" ? "light" : "dark";

  useEffect(() => {
    let alive = true;
    // se piden además los ``maWin`` s anteriores, para que la media móvil cubra todo el gráfico
    const load = () => api.trends(Math.min(WINDOW_S + maWin, 600))
      .then((d) => { if (alive) setData(d); }).catch(() => undefined);
    load();
    const t = window.setInterval(load, 1000);
    return () => { alive = false; window.clearInterval(t); };
  }, [maWin]);

  useEffect(() => {
    try { localStorage.setItem("pulpeo.trend.hidden", JSON.stringify(hidden)); } catch { /* sin almacenamiento */ }
  }, [hidden]);

  useEffect(() => {
    const el = boxRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // El color sigue a la cámara (su posición en la lista), no a su visibilidad.
  const colorOf = useMemo(() => {
    const m = new Map<string, string | null>();
    cameraIds.forEach((id, i) => m.set(id, i < MAX_SERIES ? SERIES[theme][i] : null));
    return m;
  }, [cameraIds, theme]);

  const now = data?.now ?? Date.now() / 1000;
  const cams = (data?.cameras ?? []).filter((c) => colorOf.has(c.camera_id))
    .sort((a, b) => cameraIds.indexOf(a.camera_id) - cameraIds.indexOf(b.camera_id));
  // Un solo eje: se comparan las cámaras en mm/s; las que no tienen escala (px/s) se listan aparte.
  const comparable = cams.filter((c) => c.unit === "mm/s" && colorOf.get(c.camera_id));
  const visible = comparable.filter((c) => !hidden.includes(c.camera_id) && c.points.length);
  // Serie filtrada (media móvil) y recorte a la ventana mostrada.
  const inView = (pts: Pts) => pts.filter((p) => p[0] >= now - WINDOW_S);
  const series = new Map(visible.map((c) => [c.camera_id, {
    raw: inView(c.points), ma: inView(movingAverage(c.points, maWin)),
  }]));
  const showRaw = mode !== "filtrada", showMa = mode !== "cruda";
  const main = (id: string) => (showMa ? series.get(id)!.ma : series.get(id)!.raw);
  const noScale = cams.filter((c) => c.unit !== "mm/s");
  const overCap = cams.filter((c) => c.unit === "mm/s" && !colorOf.get(c.camera_id));

  const vals = visible.flatMap((c) => [...(showRaw ? series.get(c.camera_id)!.raw : []),
    ...(showMa ? series.get(c.camera_id)!.ma : [])].map((p) => p[1]).filter((v): v is number => v != null));
  const vmax = Math.max(1, ...vals) * 1.1;
  const vmin = Math.min(0, ...vals);
  const yTicks = useMemo(() => niceTicks(vmax), [vmax]);
  const iw = Math.max(w - PAD.l - PAD.r, 10), ih = H - PAD.t - PAD.b;
  const X = (t: number) => PAD.l + ((t - (now - WINDOW_S)) / WINDOW_S) * iw;
  const Y = (v: number) => PAD.t + ih - ((v - vmin) / (vmax - vmin || 1)) * ih;

  const pathOf = (pts: Pts) => {
    let d = "", pen = false;
    for (const p of pts) {
      if (p[1] == null) { pen = false; continue; }
      d += `${pen ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  const lastVal = (pts: Pts) => { for (let i = pts.length - 1; i >= 0; i--) if (pts[i][1] != null) return pts[i]; return null; };

  // Etiquetas directas al final de cada línea, separadas para que no se encimen.
  const labels = visible.map((c) => ({ c, p: lastVal(main(c.camera_id)) })).filter((l) => l.p)
    .map((l) => ({ ...l, y: Y(l.p![1] as number) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 13);

  const sel = cams.find((c) => c.camera_id === selectedId);
  const selPts = sel ? inView(sel.points) : [];
  const lipRuns = runs(selPts, 3), sunkRuns = runs(selPts, 4);
  const active = cams.filter((c) => c.active.lip_detected || c.active.sunk);
  const events = cams.flatMap((c) => c.events.map((e) => ({ ...e, cam: c.name })))
    .sort((a, b) => b.t - a.t);

  const nearest = (pts: Pts, t: number) => {
    let best: Pts[0] | null = null;
    for (const p of pts) if (!best || Math.abs(p[0] - t) < Math.abs(best[0] - t)) best = p;
    return best && Math.abs(best[0] - t) < 2 ? best : null;
  };
  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const t = now - WINDOW_S + ((e.clientX - r.left - PAD.l) / iw) * WINDOW_S;
    setHoverT(t >= now - WINDOW_S && t <= now ? t : null);
  };
  const tip = hoverT == null ? [] : visible
    .map((c) => ({ c, p: nearest(main(c.camera_id), hoverT), raw: nearest(series.get(c.camera_id)!.raw, hoverT) }))
    .filter((x) => x.p && x.p[1] != null)
    .sort((a, b) => (b.p![1] as number) - (a.p![1] as number));

  const toggle = (id: string) =>
    setHidden(hidden.includes(id) ? hidden.filter((h) => h !== id) : [...hidden, id]);

  return (
    <section className="trend">
      <div className="trend-head">
        <div className="section-title">Tendencia · últimos 3 min · velocidad de rebose [mm/s]</div>
        <div className="segmented trend-mode" title="Señal que se muestra">
          {(["cruda", "filtrada", "ambas"] as ShowMode[]).map((m) => (
            <button key={m} className={mode === m ? "active" : ""} onClick={() => setMode(m)}>
              {m === "cruda" ? "Cruda" : m === "filtrada" ? "Filtrada" : "Ambas"}</button>
          ))}
        </div>
        <label className="trend-ma" title="Media móvil por tiempo: cada punto promedia los X segundos anteriores">
          Media móvil
          <input className="input" type="number" min={1} max={120} step={1} value={maWin}
            disabled={mode === "cruda"}
            onChange={(e) => setMaWin(Math.min(120, Math.max(1, Number(e.target.value) || 1)))} /> s
        </label>
        <div className="spacer" />
        {active.length ? (
          <span className="trend-state lip"><AlertTriangle size={14} />
            {active.map((c) => `${c.name}: ${c.active.sunk ? "celda hundida" : "labio a la vista"}`).join(" · ")}</span>
        ) : cams.some((c) => c.lip_defined) ? (
          <span className="trend-state ok"><CircleCheck size={14} /> Sin alarmas del labio</span>
        ) : null}
      </div>

      <div className="trend-legend" role="group" aria-label="Cámaras en el gráfico">
        {comparable.map((c) => {
          const off = hidden.includes(c.camera_id);
          const lv = lastVal(showMa ? movingAverage(c.points, maWin) : c.points);
          return (
            <button key={c.camera_id} className={`legend-item${off ? " off" : ""}${c.camera_id === selectedId ? " sel" : ""}`}
              onClick={() => toggle(c.camera_id)} onDoubleClick={() => onSelect(c.camera_id)}
              title={`${off ? "Mostrar" : "Ocultar"} ${c.name} (doble clic: seleccionar y ver sus bandas del labio)`}>
              <span className="sw" style={{ background: colorOf.get(c.camera_id) ?? undefined }} />
              <span className="nm">{c.name}</span>
              <span className="vl">{lv?.[1] != null ? lv[1].toFixed(1) : "—"}</span>
            </button>
          );
        })}
        {noScale.length > 0 && <span className="muted legend-note" title="Sin escala mm/px no se pueden comparar en mm/s">
          Sin escala (no se comparan): {noScale.map((c) => c.name).join(", ")}</span>}
        {overCap.length > 0 && <span className="muted legend-note">
          Más de {MAX_SERIES} cámaras: {overCap.map((c) => c.name).join(", ")} no se grafican</span>}
      </div>

      <div className="trend-body">
        <div className="trend-chart" ref={boxRef}>
          <svg width={w} height={H} onMouseMove={onMove} onMouseLeave={() => setHoverT(null)}
            role="img" aria-label="Velocidad de rebose de las cámaras en los últimos 3 minutos">
            {yTicks.map((v) => (
              <g key={v}>
                <line x1={PAD.l} x2={PAD.l + iw} y1={Y(v)} y2={Y(v)} className="grid" />
                <text x={PAD.l - 6} y={Y(v) + 4} textAnchor="end" className="tick">{v}</text>
              </g>
            ))}
            {[180, 120, 60, 0].map((s) => (
              <text key={s} x={X(now - s)} y={H - 6} textAnchor={s === 0 ? "end" : s === 180 ? "start" : "middle"}
                className="tick">{s === 0 ? "ahora" : `−${s / 60} min`}</text>
            ))}
            {lipRuns.map(([a, b], i) => (
              <rect key={`l${i}`} x={X(a)} y={PAD.t} width={Math.max(X(b) - X(a), 2)} height={ih} className="band lip" />
            ))}
            {sunkRuns.map(([a, b], i) => (
              <rect key={`s${i}`} x={X(a)} y={PAD.t} width={Math.max(X(b) - X(a), 2)} height={ih} className="band sunk" />
            ))}
            {[...lipRuns, ...sunkRuns].length > 0 && sel && (
              <text x={PAD.l + 4} y={PAD.t + 11} className="band-label">
                Bandas: labio de {sel.name} (rojo claro: a la vista · oscuro: celda hundida)</text>
            )}
            <line x1={PAD.l} x2={PAD.l + iw} y1={Y(0)} y2={Y(0)} className="axis" />
            {/* cruda (tenue si también se muestra la filtrada) y filtrada, del mismo color */}
            {showRaw && visible.map((c) => (
              <path key={`r${c.camera_id}`} d={pathOf(series.get(c.camera_id)!.raw)} fill="none"
                stroke={colorOf.get(c.camera_id) ?? undefined} strokeLinejoin="round"
                strokeWidth={showMa ? 1 : c.camera_id === selectedId ? 2.6 : 1.8}
                opacity={showMa ? 0.35 : selectedId && c.camera_id !== selectedId ? 0.85 : 1} />
            ))}
            {showMa && visible.map((c) => (
              <path key={`m${c.camera_id}`} d={pathOf(series.get(c.camera_id)!.ma)} fill="none"
                stroke={colorOf.get(c.camera_id) ?? undefined} strokeLinejoin="round"
                strokeWidth={c.camera_id === selectedId ? 3 : 2.2} />
            ))}
            {labels.map(({ c, p, y }) => (
              <g key={c.camera_id}>
                <circle cx={X(p![0])} cy={Y(p![1] as number)} r={3.5} fill={colorOf.get(c.camera_id) ?? undefined}
                  stroke="var(--panel-solid, #0f1626)" strokeWidth={2} />
                <text x={PAD.l + iw + 8} y={y + 4} className="direct-label">
                  {c.name.length > 14 ? `${c.name.slice(0, 13)}…` : c.name}</text>
              </g>
            ))}
            {hoverT != null && (
              <g>
                <line x1={X(hoverT)} x2={X(hoverT)} y1={PAD.t} y2={PAD.t + ih} className="cross" />
                {tip.map(({ c, p }) => (
                  <circle key={c.camera_id} cx={X(p![0])} cy={Y(p![1] as number)} r={4}
                    fill={colorOf.get(c.camera_id) ?? undefined} stroke="var(--panel-solid, #0f1626)" strokeWidth={2} />
                ))}
              </g>
            )}
          </svg>
          {hoverT != null && tip.length > 0 && (
            <div className="trend-tip" style={{ left: Math.min(X(hoverT) + 12, w - 200), top: 6 }}>
              <span>{clock(hoverT)} · {ago(now - hoverT)}</span>
              {tip.map(({ c, p, raw }) => (
                <span key={c.camera_id} className="tip-row">
                  <i style={{ background: colorOf.get(c.camera_id) ?? undefined }} />
                  {c.name}<b>{(p![1] as number).toFixed(1)} mm/s
                    {mode === "ambas" && raw?.[1] != null ? <small> (cruda {raw[1].toFixed(1)})</small> : null}</b>
                  {p![4] ? <em className="t-sunk">hundida</em> : p![3] ? <em className="t-lip">labio</em> : null}
                </span>
              ))}
            </div>
          )}
          {!visible.length && <div className="trend-empty">
            {comparable.length ? "Todas las cámaras están ocultas: actívelas en la leyenda."
              : "Sin datos aún: las cámaras necesitan dirección del flujo y escala calibradas."}</div>}
        </div>
        <div className="trend-alarms">
          <div className="section-title">Alarmas del labio</div>
          {!cams.some((c) => c.lip_defined) ? (
            <span className="muted">Ninguna cámara tiene labio dibujado.</span>
          ) : !events.length ? (
            <span className="muted">Sin alarmas en los últimos 3 min.</span>
          ) : (
            <ul>
              {events.map((e, i) => (
                <li key={i} className={e.kind}>
                  <span className="dot" />
                  <span className="lbl"><b>{e.cam}</b> · {e.label}</span>
                  <span className="when" title={clock(e.t)}>{ago(now - e.t)}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </section>
  );
}
