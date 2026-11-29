// Pestaña "Análisis" del popup de la cámara: método de
// velocidad, labio de rebose (cruce y detección a la vista) y ajuste de la
// segmentación de burbujas, con vista previa sobre el último cuadro de la cámara.
// Las cámaras difieren en iluminación, resolución y calidad: los parámetros se ajustan por cámara.
import { useEffect, useRef, useState } from "react";
import { LoaderCircle, RefreshCw, RotateCcw, Save } from "lucide-react";
import { api, ApiError } from "../api";
import type {
  AnalysisConfig, LipConfig, LipPreview, Point, SegmentationConfig, SegmentationPreview, VelocityMethod,
} from "../api";

const DEFAULT_SEG: SegmentationConfig = {
  border_polarity: "brillante", proc_width: 640, clahe_clip: 2, blur_sigma: 1.5, border_kernel: 7,
  border_percentile: 80, seed_min_distance: 3, min_diameter_px: 4, max_diameter_px: 400,
  track_mode: "plantilla", track_min_corr: 0.6, track_gate: 0.6, track_max_area_ratio: 2.5,
};

const DEFAULT_LIP: LipConfig = {
  approach_px: 40, min_crossing_fraction: 0.1, band_px: 12, segment_px: 40, min_contrast: 12,
  min_alignment: 0.55, position_tol_px: 4, ref_min_corr: 0.8, visible_threshold: 0.8,
  release_threshold: 0.6, on_delay_s: 2, off_delay_s: 2, sunk_after_s: 10,
};

interface SliderProps {
  label: string; hint: string; value: number; min: number; max: number; step: number;
  unit?: string; onChange: (v: number) => void;
}

function Slider({ label, hint, value, min, max, step, unit, onChange }: SliderProps) {
  return (
    <div className="slider" title={hint}>
      <div className="slider-head"><span>{label}</span><b>{value}{unit ?? ""}</b></div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(Number(e.target.value))} />
    </div>
  );
}

interface Props {
  cameraId: string;
  onSaved: (message: string) => void;
}

export function AnalysisEditor({ cameraId, onSaved }: Props) {
  const [cfg, setCfg] = useState<AnalysisConfig | null>(null);
  const [preview, setPreview] = useState<SegmentationPreview | null>(null);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const lipTimer = useRef<number | undefined>(undefined);
  // zonas de rebose analizables (con dirección del flujo), en el orden del servidor
  const [lipZones, setLipZones] = useState<{ name: string; lip: Point[] }[]>([]);
  const [lipZone, setLipZone] = useState(0);
  const [lipPrev, setLipPrev] = useState<LipPreview | null>(null);

  useEffect(() => {
    api.getCamera(cameraId).then(({ config }) => {
      const c = config.calibration;
      setLipZones(c ? [{ name: c.zone_name ?? "Zona 1", lip: c.lip_polyline ?? [] },
        ...(c.extra_zones ?? []).filter((z) => z.flow_angle_deg != null)
          .map((z) => ({ name: z.name, lip: z.lip_polyline }))] : []);
      const a = config.analysis;
      setCfg(a ? { ...a, lip: a.lip ?? DEFAULT_LIP, velocity_reference: "labio" } : {
        velocity_method: "fase+farneback", velocity_window_s: 2, velocity_proc_width: 480,
        velocity_positive_only: false, velocity_reference: "labio", lip: DEFAULT_LIP,
        segmentation: DEFAULT_SEG,
      });
    }).catch((e) => setError(String(e)));
  }, [cameraId]);

  const runLipPreview = (p: LipConfig, zone = lipZone) => {
    if ((lipZones[zone]?.lip.length ?? 0) < 2) { setLipPrev(null); return; }
    api.lipPreview(cameraId, p, zone)
      .then((r) => setLipPrev(r))
      .catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  };

  // Vista previa del labio con cada cambio de sus parámetros o de la zona elegida.
  useEffect(() => {
    if (!cfg || !lipZones.some((z) => z.lip.length >= 2)) return;
    window.clearTimeout(lipTimer.current);
    lipTimer.current = window.setTimeout(() => runLipPreview(cfg.lip, lipZone), 300);
    return () => window.clearTimeout(lipTimer.current);
  }, [cfg?.lip, lipZones, lipZone]);

  const runPreview = (seg: SegmentationConfig) => {
    setLoading(true);
    api.segmentationPreview(cameraId, seg)
      .then((p) => { setPreview(p); setError(null); })
      .catch((e) => setError(e instanceof ApiError ? e.message : String(e)))
      .finally(() => setLoading(false));
  };

  // Vista previa con cada cambio de parámetros (con espera de 300 ms entre cambios).
  useEffect(() => {
    if (!cfg) return;
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => runPreview(cfg.segmentation), 300);
    return () => window.clearTimeout(timer.current);
  }, [cfg?.segmentation]);

  if (!cfg) return <div className="modal-body"><LoaderCircle className="spin" /></div>;
  const seg = cfg.segmentation;
  const setSeg = (patch: Partial<SegmentationConfig>) => setCfg({ ...cfg, segmentation: { ...seg, ...patch } });
  const lp = cfg.lip;
  const setLp = (patch: Partial<LipConfig>) => setCfg({ ...cfg, lip: { ...lp, ...patch } });
  const hasLip = lipZones.some((z) => z.lip.length >= 2);
  const mm = preview?.mm_per_px;
  const fmtD = (d: number | null | undefined) =>
    d == null ? "—" : `${d.toFixed(1)} px${mm ? ` · ${(d * mm).toFixed(1)} mm` : ""}`;

  const save = async () => {
    setBusy(true); setError(null);
    try {
      await api.saveAnalysis(cameraId, cfg);
      onSaved("Parámetros de análisis guardados");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const methods: [VelocityMethod, string][] = [
    ["burbujas", "Seguimiento de burbujas"], ["fase+farneback", "Flujo óptico"], ["farneback", "Flujo (base)"],
  ];

  return (
    <>
      <div className="modal-body">
        <div className="analysis">
          <div>
            <div className="calib-stage" style={{ minHeight: 300 }}>
              {preview
                ? <img className="seg-preview" src={`data:image/jpeg;base64,${preview.image}`} alt="Vista previa de la segmentación" />
                : <div className="tile-placeholder"><LoaderCircle className="spin" /> Segmentando…</div>}
              {loading && preview && <LoaderCircle className="spin seg-busy" size={18} />}
            </div>
            <div className="calib-live">
              <button className="btn sm" onClick={() => { runPreview(seg); if (hasLip) runLipPreview(lp); }}>
                <RefreshCw size={14} /> Nuevo cuadro</button>
              <span className="muted">Vista previa de la ROI base con los parámetros actuales (sin guardar).</span>
            </div>
            {hasLip && lipZones.length > 1 && (
              <div className="segmented" style={{ marginTop: 10 }} title="Zona de rebose cuyo labio se previsualiza">
                {lipZones.map((z, i) => (
                  <button key={i} className={lipZone === i ? "active" : ""} disabled={z.lip.length < 2}
                    onClick={() => setLipZone(i)}>{z.name}</button>
                ))}
              </div>
            )}
            {hasLip && lipPrev?.image && (() => {
              const [x0, y0, x1, y1] = lipPrev.box;
              return (
                <div className="lip-preview">
                  <svg viewBox={`${x0} ${y0} ${x1 - x0} ${y1 - y0}`} preserveAspectRatio="xMidYMid meet">
                    <image href={`data:image/jpeg;base64,${lipPrev.image}`} x={x0} y={y0} width={x1 - x0} height={y1 - y0} />
                    {(() => {
                      // Bandas a partir de la misma línea del labio: detección (± band_px, roja)
                      // y medición (approach_px aguas arriba, verde).
                      const L = lipPrev.lip;
                      if (L.length < 2) return null;
                      const a = (lipPrev.flow_angle_deg * Math.PI) / 180, ux = Math.cos(a), uy = Math.sin(a);
                      const nrm = L.map((_, i) => {
                        let nx = 0, ny = 0;
                        for (const j of [i - 1, i]) {
                          if (j < 0 || j + 1 >= L.length) continue;
                          const ex = L[j + 1][0] - L[j][0], ey = L[j + 1][1] - L[j][1], n = Math.hypot(ex, ey) || 1;
                          let px = -ey / n, py = ex / n;
                          if (px * ux + py * uy < 0) { px = -px; py = -py; } // hacia afuera (sentido del flujo)
                          nx += px; ny += py;
                        }
                        const n = Math.hypot(nx, ny) || 1;
                        return [nx / n, ny / n];
                      });
                      const off = (d: number) => L.map(([x, y], i) => [x + nrm[i][0] * d, y + nrm[i][1] * d]);
                      const poly = (p: number[][], q: number[][]) =>
                        [...p, ...[...q].reverse()].map(([x, y]) => `${x},${y}`).join(" ");
                      return (<>
                        <polygon points={poly(off(-lp.approach_px), off(0))} fill="rgba(52,211,153,0.22)"
                          stroke="#34d399" strokeDasharray="6 4" vectorEffect="non-scaling-stroke">
                          <title>{`Franja de medición: ${lp.approach_px} px antes del labio`}</title></polygon>
                        <polygon points={poly(off(-lp.band_px), off(lp.band_px))} fill="rgba(239,68,68,0.18)"
                          stroke="rgba(239,68,68,0.8)" strokeDasharray="3 3" vectorEffect="non-scaling-stroke">
                          <title>{`Banda de detección del labio: ±${lp.band_px} px`}</title></polygon>
                      </>);
                    })()}
                    {lipPrev.segments.map((s, i) => (
                      <line key={i} x1={s.p0[0]} y1={s.p0[1]} x2={s.p1[0]} y2={s.p1[1]}
                        stroke={s.visible ? "#ef4444" : "#ffffff"} strokeWidth={s.visible ? 4 : 2}
                        strokeDasharray={s.visible ? undefined : "6 4"} vectorEffect="non-scaling-stroke">
                        <title>{`Tramo ${i + 1}: contraste ${s.contrast}, alineación ${s.alignment}, posición ${s.offset} px${s.corr != null ? `, parecido ${s.corr}` : ""}`}</title>
                      </line>
                    ))}
                  </svg>
                  <div className="seg-stats">
                    <div className="metric"><div className="v" style={{ color: lipPrev.fraction >= lp.visible_threshold ? "var(--err)" : undefined }}>
                      {Math.round(lipPrev.fraction * 100)} %</div><div className="l">labio a la vista</div></div>
                    <div className="metric"><div className="v small">{lipPrev.fraction >= lp.visible_threshold ? "Sí → v = 0" : "No"}</div>
                      <div className="l">a la vista (umbral {Math.round(lp.visible_threshold * 100)} %)</div></div>
                    <div className="metric"><div className="v small">{lipPrev.has_reference ? "Con referencia" : "Sin referencia"}</div>
                      <div className="l">apariencia del labio</div></div>
                    <div className="metric"><div className="v small">{lipPrev.ms.toFixed(1)} ms</div><div className="l">tiempo por cuadro</div></div>
                  </div>
                </div>
              );
            })()}
            {preview && (
              <div className="seg-stats">
                <div className="metric"><div className="v">{preview.stats.n}</div><div className="l">burbujas</div></div>
                <div className="metric"><div className="v small">{fmtD(preview.stats.d50)}</div><div className="l">diámetro mediano (D50)</div></div>
                <div className="metric"><div className="v small">{fmtD(preview.stats.d10)} – {fmtD(preview.stats.d90)}</div><div className="l">D10 – D90</div></div>
                <div className="metric"><div className="v small">{preview.ms.toFixed(0)} ms</div><div className="l">tiempo por cuadro</div></div>
              </div>
            )}
          </div>

          <div className="calib-tools">
            <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div className="section-title">Velocidad de rebose</div>
              <div className="segmented wrap">
                {methods.map(([m, label]) => (
                  <button key={m} className={cfg.velocity_method === m ? "active" : ""}
                    onClick={() => setCfg({ ...cfg, velocity_method: m })}>{label}</button>
                ))}
              </div>
              <Slider label="Ventana de tiempo" hint="La velocidad es el desplazamiento acumulado en esta ventana dividido por su duración"
                value={cfg.velocity_window_s} min={0.5} max={10} step={0.5} unit=" s"
                onChange={(v) => setCfg({ ...cfg, velocity_window_s: v })} />
              <label className="switch" title="Un valor neto hacia atrás en la ventana (espuma que retrocede) se informa como 0">
                <input type="checkbox" checked={cfg.velocity_positive_only ?? false}
                  onChange={(e) => setCfg({ ...cfg, velocity_positive_only: e.target.checked })} />
                <span className="track" /> Solo velocidades positivas (en la dirección del flujo)
              </label>
            </div>

            <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div className="section-title">Labio de rebose</div>
              {!hasLip ? (
                <span className="muted" style={{ fontSize: 12 }}>
                  Dibuje el labio en la pestaña Calibración para medir solo lo que lo cruza y detectar cuándo queda a la vista.
                </span>
              ) : (<>
                <span className="muted" style={{ fontSize: 12 }}>
                  La línea del labio dibujada en Calibración se usa para las dos cosas: la velocidad cuenta solo los vectores que la cruzan en la dirección del flujo, y se detecta cuándo queda a la vista.
                </span>
                <div className="section-title" style={{ marginTop: 6 }}>Bandas del labio</div>
                <Slider label="Banda de detección del labio (roja)" hint="Ancho a cada lado de la línea donde se busca el borde del labio para saber si está a la vista"
                  value={lp.band_px} min={2} max={60} step={1} unit=" px (±)" onChange={(v) => setLp({ band_px: v, position_tol_px: Math.min(lp.position_tol_px, v) })} />
                <Slider label="Franja de medición (verde)" hint="Ancho antes de la línea donde nacen los vectores que se revisan: un vector cuenta si, prolongado hasta este largo, cruza el labio en la dirección del flujo (0 = solo el cruce literal entre dos cuadros)"
                  value={lp.approach_px} min={0} max={200} step={5} unit=" px" onChange={(v) => setLp({ approach_px: v })} />
                <div className="section-title" style={{ marginTop: 6 }}>Labio a la vista (sin rebose)</div>
                <Slider label="Umbral a la vista" hint="Fracción del labio a la vista para declarar que no hay rebose (velocidad 0)"
                  value={lp.visible_threshold} min={0.3} max={1} step={0.05} onChange={(v) => setLp({ visible_threshold: v, release_threshold: Math.min(lp.release_threshold, v - 0.05) })} />
                <Slider label="Umbral de salida" hint="Histéresis: deja de estar a la vista bajo esta fracción (evita parpadeos)"
                  value={lp.release_threshold} min={0} max={0.95} step={0.05} onChange={(v) => setLp({ release_threshold: Math.min(v, lp.visible_threshold - 0.05) })} />
                <Slider label="Retardo de alarma" hint="La alarma de labio a la vista se activa (y se apaga) solo si la condición se mantiene estos segundos: evita alarmas intermitentes"
                  value={lp.on_delay_s ?? 2} min={0} max={15} step={0.5} unit=" s" onChange={(v) => setLp({ on_delay_s: v, off_delay_s: v })} />
                <Slider label="Celda hundida tras" hint="Segundos seguidos con el labio a la vista para declarar la celda hundida"
                  value={lp.sunk_after_s} min={1} max={120} step={1} unit=" s" onChange={(v) => setLp({ sunk_after_s: v })} />
                <details className="advanced">
                  <summary>Ajustes avanzados</summary>
                <Slider label="Fracción mínima que cruza" hint="Si menos de esta fracción de los vectores cercanos cruza el labio, el par cuenta como 0 (descarta movimientos laterales)"
                  value={lp.min_crossing_fraction} min={0} max={0.6} step={0.02} onChange={(v) => setLp({ min_crossing_fraction: v })} />
                <Slider label="Posición del borde" hint="Distancia máxima entre el borde encontrado y la línea dibujada (el labio es fijo)"
                  value={lp.position_tol_px} min={0.5} max={20} step={0.5} unit=" px" onChange={(v) => setLp({ position_tol_px: v })} />
                <Slider label="Contraste mínimo" hint="Intensidad mínima del borde del labio (niveles de gris)"
                  value={lp.min_contrast} min={0} max={80} step={1} onChange={(v) => setLp({ min_contrast: v })} />
                <Slider label="Alineación mínima" hint="El borde debe ser recto y paralelo a la línea (1 = perfecto)"
                  value={lp.min_alignment} min={0} max={1} step={0.05} onChange={(v) => setLp({ min_alignment: v })} />
                <Slider label="Parecido con la referencia" hint="Solo si la calibración tiene imagen de referencia del labio a la vista"
                  value={lp.ref_min_corr} min={0} max={1} step={0.05} onChange={(v) => setLp({ ref_min_corr: v })} />
                <Slider label="Largo de tramo" hint="El labio se evalúa por tramos de este largo"
                  value={lp.segment_px} min={10} max={200} step={5} unit=" px" onChange={(v) => setLp({ segment_px: v })} />
                </details>
              </>)}
            </div>

            <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div className="section-title">Segmentación de burbujas</div>
              <div className="segmented">
                <button className={seg.border_polarity === "brillante" ? "active" : ""}
                  onClick={() => setSeg({ border_polarity: "brillante" })}>Bordes brillantes</button>
                <button className={seg.border_polarity === "oscuro" ? "active" : ""}
                  onClick={() => setSeg({ border_polarity: "oscuro" })}>Bordes oscuros</button>
              </div>
              <Slider label="Resolución de proceso" hint="Ancho al que se reduce la ROI base: más = más detalle y más tiempo"
                value={seg.proc_width} min={160} max={1920} step={32} unit=" px" onChange={(v) => setSeg({ proc_width: v })} />
              <Slider label="Contraste local (CLAHE)" hint="0 = desactivado. Ayuda con iluminación despareja"
                value={seg.clahe_clip} min={0} max={6} step={0.5} onChange={(v) => setSeg({ clahe_clip: v })} />
              <Slider label="Suavizado" hint="Reduce el ruido y los artefactos de compresión"
                value={seg.blur_sigma} min={0} max={6} step={0.25} unit=" px" onChange={(v) => setSeg({ blur_sigma: v })} />
              <Slider label="Grosor de borde" hint="Tamaño del elemento que detecta los bordes; mayor para bordes gruesos o burbujas grandes"
                value={seg.border_kernel} min={3} max={31} step={2} unit=" px" onChange={(v) => setSeg({ border_kernel: v })} />
              <Slider label="Umbral de bordes" hint="Percentil del mapa de bordes: mayor = menos píxeles se consideran borde"
                value={seg.border_percentile} min={50} max={99} step={1} unit=" %" onChange={(v) => setSeg({ border_percentile: v })} />
              <Slider label="Separación de semillas" hint="Mayor = menos división de burbujas (contra la sobresegmentación)"
                value={seg.seed_min_distance} min={0.5} max={20} step={0.5} unit=" px" onChange={(v) => setSeg({ seed_min_distance: v })} />
              <div className="form" style={{ gap: 10 }}>
                <div className="field span-6"><label>Diámetro mín. [px]</label>
                  <input className="input" type="number" min={0} value={seg.min_diameter_px}
                    onChange={(e) => setSeg({ min_diameter_px: Number(e.target.value) })} /></div>
                <div className="field span-6"><label>Diámetro máx. [px]</label>
                  <input className="input" type="number" min={1} value={seg.max_diameter_px}
                    onChange={(e) => setSeg({ max_diameter_px: Number(e.target.value) })} /></div>
              </div>
              <div className="section-title" style={{ marginTop: 6 }}>Seguimiento</div>
              <div className="segmented">
                <button className={seg.track_mode === "plantilla" ? "active" : ""}
                  title="Busca la apariencia de cada burbuja en el cuadro siguiente (recomendado)"
                  onClick={() => setSeg({ track_mode: "plantilla" })}>Por apariencia</button>
                <button className={seg.track_mode === "centroide" ? "active" : ""}
                  title="Asocia los centros de las burbujas segmentadas en ambos cuadros"
                  onClick={() => setSeg({ track_mode: "centroide" })}>Por centroide</button>
              </div>
              <Slider label="Tolerancia de posición" hint="Distancia máxima a la posición predicha, en diámetros de la burbuja"
                value={seg.track_gate} min={0.1} max={3} step={0.1} unit=" ×D" onChange={(v) => setSeg({ track_gate: v })} />
              {seg.track_mode === "plantilla" ? (
                <Slider label="Correlación mínima" hint="Parecido mínimo entre la burbuja y su posición nueva: mayor = menos asociaciones, más seguras"
                  value={seg.track_min_corr} min={0} max={1} step={0.05} onChange={(v) => setSeg({ track_min_corr: v })} />
              ) : (
                <Slider label="Cambio de área máximo" hint="Una burbuja no se asocia si su área cambia más que este factor"
                  value={seg.track_max_area_ratio} min={1.1} max={6} step={0.1} unit=" ×" onChange={(v) => setSeg({ track_max_area_ratio: v })} />
              )}
            </div>
            {error && <div className="alert">{error}</div>}
          </div>
        </div>
      </div>
      <div className="modal-foot">
        <button className="btn" onClick={() => setCfg({ ...cfg, segmentation: DEFAULT_SEG, lip: DEFAULT_LIP })}>
          <RotateCcw size={15} /> Valores por defecto
        </button>
        <div className="spacer" />
        <button className="btn primary" onClick={save} disabled={busy}>
          {busy ? <LoaderCircle size={15} className="spin" /> : <Save size={15} />} Guardar análisis
        </button>
      </div>
    </>
  );
}
