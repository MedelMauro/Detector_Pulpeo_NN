// Editor gráfico de calibración: ROI poligonal, zona de velocidad, labio
// de rebose (polilínea), dirección del flujo y escala. La escala se obtiene midiendo un objeto de dimensiones conocidas colocado sobre la
// espuma (una o más líneas, promediadas) o ingresando directamente los mm/px.
// Coordenadas en píxeles de la imagen original.
import { useEffect, useMemo, useRef, useState } from "react";
import { Arrow, Circle, Group, Image as KImage, Layer, Line, Stage, Text } from "react-konva";
import type { KonvaEventObject } from "konva/lib/Node";
import {
  Check, Eraser, ExternalLink, LoaderCircle, MoveUpRight, Pause, Pentagon, Play, Plus, Ruler, Save, ScanLine, Spline, Trash2, Undo2,
} from "lucide-react";
import { api, ApiError, features } from "../api";
import type { Calibration, Point } from "../api";

type Tool = "roi" | "zone" | "lip" | "flow" | "scale";
type Seg = { p1: Point; p2: Point };
type Ref = Seg & { mm: string; description: string };
type ScaleMethod = "reference" | "manual";
/** Una zona de rebose en edición: área, labio y flujo propios; la escala es común. */
type ZoneDraft = {
  name: string; roi: Point[]; roiClosed: boolean; lip: Point[]; lipDone: boolean; lipRef: boolean;
  flow: Seg | null;
};
const emptyZone = (name: string): ZoneDraft =>
  ({ name, roi: [], roiClosed: false, lip: [], lipDone: false, lipRef: false, flow: null });

/** Flecha de flujo para mostrar un ángulo guardado, centrada en la zona (o en la imagen). */
function flowSeg(angle: number | null | undefined, pts: Point[], size: [number, number] | null): Seg | null {
  if (angle == null || !size) return null;
  const [w, h] = size;
  const c: Point = pts.length
    ? [pts.reduce((s, p) => s + p[0], 0) / pts.length, pts.reduce((s, p) => s + p[1], 0) / pts.length]
    : [w / 2, h / 2];
  const a = (angle * Math.PI) / 180, r = Math.min(w, h) * 0.12;
  return { p1: c, p2: [c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)] };
}

// Herramientas propias de la medición de velocidad (zonas, labio y flujo): se ocultan si la
// medición está desactivada (config/app.yaml). Lo ya calibrado se conserva al guardar.
const MEASUREMENT = features.measurement;

const COLORS: Record<Tool, string> = { roi: "#22d3ee", zone: "#34d399", lip: "#f87171", flow: "#f59e0b", scale: "#e879f9" };
const LIVE_PERIOD_MS = 350;
const HINTS: Record<Tool, string> = {
  roi: MEASUREMENT
    ? "ROI base: zona amplia de espuma donde se segmentan las burbujas. Clic para agregar vértices; clic en el primer vértice para cerrar; arrastre para ajustar."
    : "ROI de la celda: zona de espuma y labio que se recorta para el modelo de detección. Clic para agregar vértices; clic en el primer vértice para cerrar; arrastre para ajustar.",
  zone: "Zona de velocidad (solo para cámaras sin labio): franja donde se mide la velocidad dentro de la ROI base. Si dibuja el labio, la velocidad se mide en el cruce de esa misma línea y esta zona no se usa.",
  lip: "Labio de rebose: haga clic sobre el borde por donde cae la espuma, vértice a vértice (polilínea abierta; sirve para celdas circulares, cuadradas o irregulares, o un rebose por una esquina). Termine con «Terminar labio» o clic en el último vértice. Conviene trazarlo en pausa, con zoom del navegador, justo sobre el borde.",
  flow: "Arrastre desde un punto hacia la dirección en que rebosa la espuma.",
  scale: "Coloque sobre la espuma un objeto de medidas conocidas. Con la vista en vivo, pause cuando el objeto se vea nítido y trace una línea sobre una de sus medidas (p. ej. el largo y luego el ancho).",
};

const dist = (a: Point, b: Point) => Math.hypot(b[0] - a[0], b[1] - a[1]);
const angleOf = (s: Seg) => ((Math.atan2(s.p2[1] - s.p1[1], s.p2[0] - s.p1[0]) * 180) / Math.PI + 360) % 360;
const num = (s: string) => Number(s.replace(",", "."));

/** Promedio y coeficiente de variación de las razones mm/px de las mediciones válidas. */
function scaleStats(refs: Ref[]) {
  const ratios = refs.filter((r) => num(r.mm) > 0 && dist(r.p1, r.p2) >= 2)
    .map((r) => num(r.mm) / dist(r.p1, r.p2));
  if (!ratios.length) return { mean: null as number | null, cv: null as number | null, n: 0 };
  const mean = ratios.reduce((a, b) => a + b, 0) / ratios.length;
  if (ratios.length < 2) return { mean, cv: null, n: 1 };
  const sd = Math.sqrt(ratios.reduce((a, r) => a + (r - mean) ** 2, 0) / (ratios.length - 1));
  return { mean, cv: sd / mean, n: ratios.length };
}

interface Props {
  cameraId: string;
  onSaved: (version: number) => void;
}

export function CalibrationEditor({ cameraId, onSaved }: Props) {
  const boxRef = useRef<HTMLDivElement>(null);
  const blobRef = useRef<Blob | null>(null); // JPEG mostrado (se guarda como evidencia)
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  const [live, setLive] = useState(false);
  const [boxW, setBoxW] = useState(700);
  const [tool, setTool] = useState<Tool>(() => {
    const q = new URLSearchParams(location.search).get("tool"); // enlace directo (?tool=scale)
    if (q === "scale") return q;
    return MEASUREMENT && (q === "flow" || q === "zone" || q === "lip") ? q : "roi";
  });
  const [roi, setRoi] = useState<Point[]>([]);
  const [roiClosed, setRoiClosed] = useState(false);
  const [zone, setZone] = useState<Point[]>([]);
  const [zoneClosed, setZoneClosed] = useState(false);
  const [lip, setLip] = useState<Point[]>([]);
  const [lipDone, setLipDone] = useState(false);
  const [lipRef, setLipRef] = useState(false);
  const [flow, setFlow] = useState<Seg | null>(null);
  // Zonas de rebose: los estados de arriba son la zona activa; ``zones`` guarda todas.
  const [zones, setZones] = useState<ZoneDraft[]>([emptyZone("Zona 1")]);
  const [cur, setCur] = useState(0);
  const [zoneName, setZoneName] = useState("Zona 1");
  const [method, setMethod] = useState<ScaleMethod>("reference");
  const [refs, setRefs] = useState<Ref[]>([]);
  const [manual, setManual] = useState("");
  const [note, setNote] = useState("");
  const [drag, setDrag] = useState<Seg | null>(null);
  const [saved, setSaved] = useState<Calibration | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Toma un cuadro de la cámara y conserva su JPEG.
  const grab = async () => {
    try {
      const res = await fetch(api.snapshotUrl(cameraId));
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const im = new window.Image();
      im.onload = () => {
        setImg((old) => { if (old?.src.startsWith("blob:")) URL.revokeObjectURL(old.src); return im; });
        blobRef.current = blob;
      };
      im.src = url;
    } catch {
      /* se reintenta en el próximo ciclo */
    }
  };

  // Vista en vivo: renueva el cuadro periódicamente hasta que se pausa.
  useEffect(() => {
    if (!live) return;
    grab();
    const t = window.setInterval(grab, LIVE_PERIOD_MS);
    return () => window.clearInterval(t);
  }, [live, cameraId]);

  // Carga un cuadro y la calibración vigente.
  useEffect(() => {
    grab();
    api.getCamera(cameraId).then(({ config }) => {
      const c = config.calibration;
      if (!c) return;
      setSaved(c);
      const z1: ZoneDraft = {
        name: c.zone_name ?? "Zona 1", roi: c.roi_polygon, roiClosed: c.roi_polygon.length >= 3,
        lip: c.lip_polyline ?? [], lipDone: (c.lip_polyline ?? []).length >= 2, lipRef: !!c.lip_reference,
        flow: flowSeg(c.flow_angle_deg, c.roi_polygon, c.image_size),
      };
      const extra: ZoneDraft[] = (c.extra_zones ?? []).map((z) => ({
        name: z.name, roi: z.roi_polygon, roiClosed: z.roi_polygon.length >= 3, lip: z.lip_polyline,
        lipDone: z.lip_polyline.length >= 2, lipRef: z.lip_reference,
        flow: flowSeg(z.flow_angle_deg, z.roi_polygon.length ? z.roi_polygon : z.lip_polyline, c.image_size),
      }));
      setZones([z1, ...extra]);
      setCur(0);
      setZoneName(z1.name);
      setRoi(c.roi_polygon);
      setRoiClosed(c.roi_polygon.length >= 3);
      setZone(c.velocity_polygon ?? []);
      setZoneClosed((c.velocity_polygon ?? []).length >= 3);
      setLip(c.lip_polyline ?? []);
      setLipDone((c.lip_polyline ?? []).length >= 2);
      setLipRef(!!c.lip_reference);
      if (c.scale_method === "manual" && c.mm_per_px) {
        setMethod("manual");
        setManual(String(c.mm_per_px));
      }
      setRefs(c.scale_refs.map((r) => ({ p1: r.p1, p2: r.p2, mm: String(r.length_mm), description: r.description ?? "" })));
      setNote(c.scale_note ?? "");
      setFlow(z1.flow);
    }).catch(() => undefined);
  }, [cameraId]);

  useEffect(() => {
    const el = boxRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setBoxW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const k = img ? boxW / img.width : 1; // escala imagen → pantalla
  const stageH = img ? img.height * k : 360;
  const toImg = (e: KonvaEventObject<MouseEvent>): Point | null => {
    const pos = e.target.getStage()?.getPointerPosition();
    return pos ? [pos.x / k, pos.y / k] : null;
  };

  const onDown = (e: KonvaEventObject<MouseEvent>) => {
    const p = toImg(e);
    if (!p || e.target.name() === "handle") return;
    if (tool === "roi") {
      if (!roiClosed) setRoi([...roi, p]);
    } else if (tool === "zone") {
      if (!zoneClosed) setZone([...zone, p]);
    } else if (tool === "lip") {
      if (!lipDone) { setLive(false); setLip([...lip, p]); }
    } else if (tool === "flow" || method === "reference") {
      if (tool === "scale") setLive(false); // se mide sobre una imagen fija
      setDrag({ p1: p, p2: p });
    }
  };
  const onMove = (e: KonvaEventObject<MouseEvent>) => {
    if (!drag) return;
    const p = toImg(e);
    if (p) setDrag({ ...drag, p2: p });
  };
  const onUp = () => {
    if (!drag) return;
    if (dist(drag.p1, drag.p2) > 4) {
      if (tool === "flow") setFlow(drag);
      else setRefs([...refs, { ...drag, mm: "", description: refs.length === 0 ? "largo" : refs.length === 1 ? "ancho" : "" }]);
    }
    setDrag(null);
  };

  // -- zonas de rebose ----------------------------------------------------------------
  const snapshot = (): ZoneDraft => ({ name: zoneName.trim() || `Zona ${cur + 1}`, roi, roiClosed, lip, lipDone, lipRef, flow });
  const load = (z: ZoneDraft) => {
    setRoi(z.roi); setRoiClosed(z.roiClosed); setLip(z.lip); setLipDone(z.lipDone);
    setLipRef(z.lipRef); setFlow(z.flow); setZoneName(z.name);
  };
  const allZones = () => { const all = [...zones]; all[cur] = snapshot(); return all; };
  const switchZone = (i: number) => {
    if (i === cur) return;
    const all = allZones();
    setZones(all); setCur(i); load(all[i]);
  };
  const addZone = () => {
    const all = allZones();
    const z = emptyZone(`Zona ${all.length + 1}`);
    setZones([...all, z]); setCur(all.length); load(z); setTool("roi");
  };
  const removeZone = () => {
    if (cur === 0) return;
    const all = allZones().filter((_, i) => i !== cur);
    setZones(all); setCur(0); load(all[0]);
  };

  const stats = scaleStats(refs);
  const mmPerPx = method === "manual" ? (num(manual) > 0 ? num(manual) : null) : stats.mean;
  const cvColor = stats.cv == null ? "var(--muted)" : stats.cv < 0.02 ? "var(--ok)" : stats.cv < 0.05 ? "var(--warn)" : "var(--err)";
  const pts = useMemo(() => roi.flatMap(([x, y]) => [x * k, y * k]), [roi, k]);

  const save = async () => {
    if (!img) return;
    setBusy(true); setError(null);
    try {
      const validRefs = refs.filter((r) => num(r.mm) > 0);
      const scale = method === "manual"
        ? { scale_method: mmPerPx ? "manual" as const : null, mm_per_px: mmPerPx, scale_refs: [] }
        : { scale_method: validRefs.length ? "reference" as const : null, mm_per_px: null,
            scale_refs: validRefs.map((r) => ({ p1: r.p1, p2: r.p2, length_mm: num(r.mm), description: r.description || null })) };
      const all = allZones();
      setZones(all);
      const [z1, ...extra] = all;
      const c = await api.saveCalibration(cameraId, {
        image_size: [img.width, img.height],
        roi_polygon: z1.roiClosed ? z1.roi : [],
        // Con labio, la velocidad se mide en el cruce de esa misma línea: la zona no se usa.
        velocity_polygon: z1.lip.length >= 2 ? [] : (zoneClosed ? zone : []),
        lip_polyline: z1.lip.length >= 2 ? z1.lip : [],
        lip_reference: z1.lip.length >= 2 && z1.lipRef,
        flow_angle_deg: z1.flow ? angleOf(z1.flow) : null,
        zone_name: z1.name,
        extra_zones: extra.map((z) => ({
          name: z.name, roi_polygon: z.roiClosed ? z.roi : [], lip_polyline: z.lip.length >= 2 ? z.lip : [],
          lip_reference: z.lip.length >= 2 && z.lipRef, flow_angle_deg: z.flow ? angleOf(z.flow) : null,
        })),
        scale_note: note.trim() || null,
        ...scale,
      });
      if (blobRef.current) await api.saveCalibrationImage(cameraId, c.version, blobRef.current);
      setSaved(c);
      onSaved(c.version);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handle = (p: Point, color: string, onMoveTo: (q: Point) => void, key: string, r = 6) => (
    <Circle key={key} name="handle" x={p[0] * k} y={p[1] * k} radius={r} fill="#0b1220"
      stroke={color} strokeWidth={2.5} draggable
      onDragMove={(e) => onMoveTo([e.target.x() / k, e.target.y() / k])}
      onMouseEnter={(e) => { const s = e.target.getStage(); if (s) s.container().style.cursor = "grab"; }}
      onMouseLeave={(e) => { const s = e.target.getStage(); if (s) s.container().style.cursor = "crosshair"; }} />
  );
  const setRef = (i: number, patch: Partial<Ref>) => setRefs(refs.map((r, j) => (j === i ? { ...r, ...patch } : r)));

  return (
    <>
      <div className="modal-body">
        <div className="calib">
          <div>
            <div className="calib-stage" ref={boxRef} style={{ height: stageH }}>
              {!img && <div className="tile-placeholder"><LoaderCircle className="spin" /> Cargando imagen…</div>}
              {img && (
                <Stage width={boxW} height={stageH} style={{ cursor: "crosshair" }}
                  onMouseDown={onDown} onMouseMove={onMove} onMouseUp={onUp} onMouseLeave={onUp}>
                  <Layer>
                    <KImage image={img} width={boxW} height={stageH} />
                    {zones.map((z, i) => i === cur ? null : (
                      <Group key={`oz${i}`} opacity={0.45} listening={false}>
                        {z.roi.length > 0 && <Line points={z.roi.flatMap(([x, y]) => [x * k, y * k])} closed={z.roiClosed}
                          stroke={COLORS.roi} strokeWidth={1.5} dash={[5, 4]} />}
                        {z.lip.length > 1 && <Line points={z.lip.flatMap(([x, y]) => [x * k, y * k])}
                          stroke={COLORS.lip} strokeWidth={3} lineCap="round" />}
                        {z.flow && <Arrow points={[z.flow.p1[0] * k, z.flow.p1[1] * k, z.flow.p2[0] * k, z.flow.p2[1] * k]}
                          stroke={COLORS.flow} fill={COLORS.flow} strokeWidth={3} pointerLength={12} pointerWidth={12} />}
                        {(z.roi[0] ?? z.lip[0]) && <Text x={(z.roi[0] ?? z.lip[0])[0] * k + 6} y={(z.roi[0] ?? z.lip[0])[1] * k + 4}
                          text={z.name} fontSize={13} fontStyle="bold" fill="#fff" />}
                      </Group>
                    ))}
                    {roi.length > 0 && (
                      <Line points={pts} closed={roiClosed} stroke={COLORS.roi} strokeWidth={2}
                        fill={roiClosed ? "rgba(34,211,238,0.16)" : undefined} lineJoin="round"
                        dash={roiClosed ? undefined : [6, 4]} />
                    )}
                    {roi.map((p, i) => handle(p, COLORS.roi, (q) => {
                      const next = [...roi]; next[i] = q; setRoi(next);
                    }, `r${i}`, i === 0 && !roiClosed && roi.length >= 3 ? 9 : 6))}
                    {!roiClosed && roi.length >= 3 && (
                      <Circle name="handle" x={roi[0][0] * k} y={roi[0][1] * k} radius={12}
                        fill="rgba(34,211,238,0.25)" onClick={() => setRoiClosed(true)} />
                    )}
                    {cur === 0 && lip.length < 2 && zone.length > 0 && (
                      <Line points={zone.flatMap(([x, y]) => [x * k, y * k])} closed={zoneClosed}
                        stroke={COLORS.zone} strokeWidth={2} lineJoin="round"
                        fill={zoneClosed ? "rgba(52,211,153,0.16)" : undefined}
                        dash={zoneClosed ? [10, 4] : [6, 4]} />
                    )}
                    {lip.length < 2 && zone.map((p, i) => handle(p, COLORS.zone, (q) => {
                      const next = [...zone]; next[i] = q; setZone(next);
                    }, `z${i}`, i === 0 && !zoneClosed && zone.length >= 3 ? 9 : 6))}
                    {lip.length < 2 && !zoneClosed && zone.length >= 3 && (
                      <Circle name="handle" x={zone[0][0] * k} y={zone[0][1] * k} radius={12}
                        fill="rgba(52,211,153,0.25)" onClick={() => setZoneClosed(true)} />
                    )}
                    {lip.length > 0 && (<>
                      <Line points={lip.flatMap(([x, y]) => [x * k, y * k])} stroke="rgba(0,0,0,0.6)"
                        strokeWidth={6} lineCap="round" lineJoin="round" />
                      <Line points={lip.flatMap(([x, y]) => [x * k, y * k])} stroke={COLORS.lip}
                        strokeWidth={3} lineCap="round" lineJoin="round" dash={lipDone ? undefined : [6, 4]} />
                    </>)}
                    {lip.map((p, i) => handle(p, COLORS.lip, (q) => {
                      const next = [...lip]; next[i] = q; setLip(next);
                    }, `b${i}`, i === lip.length - 1 && !lipDone && lip.length >= 2 ? 9 : 5))}
                    {!lipDone && lip.length >= 2 && (
                      <Circle name="handle" x={lip[lip.length - 1][0] * k} y={lip[lip.length - 1][1] * k} radius={12}
                        fill="rgba(248,113,113,0.25)" onClick={() => setLipDone(true)} />
                    )}
                    {(tool === "flow" && drag ? drag : flow) && (() => {
                      const s = (tool === "flow" && drag ? drag : flow)!;
                      return (<>
                        <Arrow points={[s.p1[0] * k, s.p1[1] * k, s.p2[0] * k, s.p2[1] * k]}
                          stroke={COLORS.flow} fill={COLORS.flow} strokeWidth={4} pointerLength={16} pointerWidth={16} />
                        {flow && !drag && handle(flow.p1, COLORS.flow, (q) => setFlow({ ...flow, p1: q }), "f1")}
                        {flow && !drag && handle(flow.p2, COLORS.flow, (q) => setFlow({ ...flow, p2: q }), "f2")}
                      </>);
                    })()}
                    {method === "reference" && refs.map((r, i) => (
                      <Line key={`l${i}`} points={[r.p1[0] * k, r.p1[1] * k, r.p2[0] * k, r.p2[1] * k]}
                        stroke={COLORS.scale} strokeWidth={3} dash={[10, 5]} />
                    ))}
                    {method === "reference" && refs.map((r, i) => (
                      <Text key={`t${i}`} x={((r.p1[0] + r.p2[0]) / 2) * k + 6} y={((r.p1[1] + r.p2[1]) / 2) * k - 18}
                        text={`${i + 1}`} fontSize={14} fontStyle="bold" fill={COLORS.scale} />
                    ))}
                    {method === "reference" && !drag && refs.flatMap((r, i) => [
                      handle(r.p1, COLORS.scale, (q) => setRef(i, { p1: q }), `s${i}a`),
                      handle(r.p2, COLORS.scale, (q) => setRef(i, { p2: q }), `s${i}b`),
                    ])}
                    {tool === "scale" && drag && (
                      <Line points={[drag.p1[0] * k, drag.p1[1] * k, drag.p2[0] * k, drag.p2[1] * k]}
                        stroke={COLORS.scale} strokeWidth={3} dash={[10, 5]} />
                    )}
                  </Layer>
                </Stage>
              )}
              <div className="calib-hint">{HINTS[tool]}</div>
            </div>
            <div className="calib-live">
              <button className={`btn sm${live ? " primary" : ""}`} onClick={() => setLive(!live)}>
                {live ? <><Pause size={14} /> Pausar</> : <><Play size={14} /> Ver en vivo</>}
              </button>
              <span className="muted">
                {live ? "La imagen se actualiza en vivo. Pause para medir." : "Imagen fija: las mediciones se hacen sobre este cuadro."}
              </span>
            </div>
          </div>

          <div className="calib-tools">
            {MEASUREMENT && (
            <div className="card zone-bar">
              <div className="section-title">Zonas de rebose</div>
              <div className="segmented wrap">
                {zones.map((z, i) => (
                  <button key={i} className={i === cur ? "active" : ""} onClick={() => switchZone(i)}>
                    {i === cur ? (zoneName || `Zona ${i + 1}`) : z.name}</button>
                ))}
                <button onClick={addZone} title="Otra zona: otra línea de labio, área y sentido del flujo (p. ej. el segundo lado de una celda cuadrada)">
                  <Plus size={13} /> Zona</button>
              </div>
              {zones.length > 1 && (
                <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  <input className="input" value={zoneName} onChange={(e) => setZoneName(e.target.value)}
                    placeholder="Nombre de la zona" style={{ flex: 1 }} />
                  {cur > 0 && <button className="btn sm danger" onClick={removeZone}><Trash2 size={13} /> Quitar</button>}
                </div>
              )}
              <span className="muted" style={{ fontSize: 11.5 }}>
                ROI, labio y dirección del flujo son de la zona activa; la escala es común a todas.
              </span>
            </div>
            )}
            <button className={`tool${tool === "roi" ? " active" : ""}`} style={{ ["--tool-color" as string]: COLORS.roi }}
              onClick={() => setTool("roi")}>
              <span className="ico"><Pentagon size={17} /></span>
              <span><div className="t">{MEASUREMENT ? "ROI base (segmentación)" : "ROI de la celda (recorte para el modelo)"}</div>
                <div className="s">{roiClosed ? `Cerrada · ${roi.length} vértices` : roi.length ? `${roi.length} vértices (abierta)` : "Sin definir"}</div></span>
            </button>
            {tool === "roi" && (
              <div style={{ display: "flex", gap: 6 }}>
                <button className="btn sm" disabled={!roi.length}
                  onClick={() => { setRoi(roi.slice(0, -1)); setRoiClosed(false); }}><Undo2 size={14} /> Deshacer</button>
                <button className="btn sm danger" disabled={!roi.length}
                  onClick={() => { setRoi([]); setRoiClosed(false); }}><Eraser size={14} /> Borrar</button>
              </div>
            )}

            {MEASUREMENT && lip.length < 2 && cur === 0 && (
            <button className={`tool${tool === "zone" ? " active" : ""}`} style={{ ["--tool-color" as string]: COLORS.zone }}
              onClick={() => setTool("zone")}>
              <span className="ico"><ScanLine size={17} /></span>
              <span><div className="t">Zona de velocidad (sin labio)</div>
                <div className="s">{zoneClosed ? `Cerrada · ${zone.length} vértices` : zone.length ? `${zone.length} vértices (abierta)` : "Opcional · se usa la ROI base"}</div></span>
            </button>
            )}
            {MEASUREMENT && tool === "zone" && lip.length < 2 && cur === 0 && (
              <div style={{ display: "flex", gap: 6 }}>
                <button className="btn sm" disabled={!zone.length}
                  onClick={() => { setZone(zone.slice(0, -1)); setZoneClosed(false); }}><Undo2 size={14} /> Deshacer</button>
                <button className="btn sm danger" disabled={!zone.length}
                  onClick={() => { setZone([]); setZoneClosed(false); }}><Eraser size={14} /> Borrar</button>
              </div>
            )}

            {MEASUREMENT && (<>
            <button className={`tool${tool === "lip" ? " active" : ""}`} style={{ ["--tool-color" as string]: COLORS.lip }}
              onClick={() => setTool("lip")}>
              <span className="ico"><Spline size={17} /></span>
              <span><div className="t">Labio de rebose</div>
                <div className="s">{lip.length >= 2 ? `${lipDone ? "Terminado" : "En edición"} · ${lip.length} vértices` : "Sin definir · la velocidad se mide en la zona"}</div></span>
            </button>
            {tool === "lip" && (
              <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <button className="btn sm" disabled={lip.length < 2 || lipDone} onClick={() => setLipDone(true)}>
                    <Check size={14} /> Terminar labio</button>
                  <button className="btn sm" disabled={!lip.length}
                    onClick={() => { setLip(lip.slice(0, -1)); setLipDone(false); }}><Undo2 size={14} /> Deshacer</button>
                  <button className="btn sm danger" disabled={!lip.length}
                    onClick={() => { setLip([]); setLipDone(false); setLipRef(false); }}><Eraser size={14} /> Borrar</button>
                </div>
                <label className="switch" title="Se usará esta imagen como la apariencia del labio a la vista (recomendado: mejora mucho la detección)">
                  <input type="checkbox" checked={lipRef} disabled={lip.length < 2}
                    onChange={(e) => setLipRef(e.target.checked)} />
                  <span className="track" /> El labio está a la vista en esta imagen (usarla como referencia)
                </label>
                <span className="muted" style={{ fontSize: 12 }}>
                  Esta misma línea sirve para las dos cosas: la velocidad cuenta solo los vectores que la cruzan en la dirección del flujo, y es 0 mientras el labio está a la vista (sin rebose). No hace falta otra zona.
                </span>
              </div>
            )}

            <button className={`tool${tool === "flow" ? " active" : ""}`} style={{ ["--tool-color" as string]: COLORS.flow }}
              onClick={() => setTool("flow")}>
              <span className="ico"><MoveUpRight size={17} /></span>
              <span><div className="t">Dirección del flujo</div>
                <div className="s">{flow ? `${angleOf(flow).toFixed(1)}° (0° → derecha, 90° → abajo)` : "Sin definir"}</div></span>
            </button>
            </>)}

            <button className={`tool${tool === "scale" ? " active" : ""}`} style={{ ["--tool-color" as string]: COLORS.scale }}
              onClick={() => setTool("scale")}>
              <span className="ico"><Ruler size={17} /></span>
              <span><div className="t">Escala</div>
                <div className="s">{mmPerPx ? `${mmPerPx.toFixed(4)} mm/px` : "Sin definir"}</div></span>
            </button>

            {tool === "scale" && (
              <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div className="segmented">
                  <button className={method === "reference" ? "active" : ""} onClick={() => setMethod("reference")}>Objeto de referencia</button>
                  <button className={method === "manual" ? "active" : ""} onClick={() => setMethod("manual")}>Valor conocido</button>
                </div>

                {method === "reference" ? (<>
                  {refs.length === 0 && <span className="muted" style={{ fontSize: 12 }}>Trace una línea sobre el objeto en la imagen.</span>}
                  {refs.map((r, i) => (
                    <div key={i} className="ref-row">
                      <span className="ref-n">{i + 1}</span>
                      <input className="input" placeholder="medida" value={r.description}
                        onChange={(e) => setRef(i, { description: e.target.value })} />
                      <input className="input" inputMode="decimal" placeholder="mm" value={r.mm}
                        onChange={(e) => setRef(i, { mm: e.target.value })} />
                      <button className="btn icon sm danger" title="Quitar medición"
                        onClick={() => setRefs(refs.filter((_, j) => j !== i))}><Trash2 size={13} /></button>
                      <span className="ref-px">
                        {dist(r.p1, r.p2).toFixed(1)} px{num(r.mm) > 0 ? ` → ${(num(r.mm) / dist(r.p1, r.p2)).toFixed(4)} mm/px` : ""}
                      </span>
                    </div>
                  ))}
                  {stats.n >= 1 && (
                    <dl className="kv">
                      <dt>Promedio ({stats.n})</dt><dd>{stats.mean!.toFixed(4)} mm/px</dd>
                      <dt>Dispersión (CV)</dt>
                      <dd style={{ color: cvColor }}>{stats.cv == null ? "mida al menos 2 veces" : `${(stats.cv * 100).toFixed(1)} %`}</dd>
                    </dl>
                  )}
                </>) : (
                  <div className="field">
                    <label>Relación conocida (mm/px)</label>
                    <input className="input" inputMode="decimal" value={manual} placeholder="p. ej. 0,85"
                      onChange={(e) => setManual(e.target.value)} />
                  </div>
                )}
                <div className="field">
                  <label>Nota</label>
                  <input className="input" value={note} placeholder={method === "manual" ? "Origen del valor" : "Objeto usado (p. ej. placa de 200 × 100 mm)"}
                    onChange={(e) => setNote(e.target.value)} />
                </div>
              </div>
            )}

            <div className="card">
              <dl className="kv">
                <dt>Escala</dt><dd>{mmPerPx ? `${mmPerPx.toFixed(4)} mm/px` : "—"}</dd>
                <dt>Imagen</dt><dd>{img ? `${img.width} × ${img.height}` : "—"}</dd>
                <dt>Versión vigente</dt><dd>{saved?.version ? `v${saved.version}` : "sin calibrar"}</dd>
                {saved?.updated_at && (<><dt>Guardada</dt>
                  <dd>{new Date(saved.updated_at).toLocaleString("es-CL")}</dd></>)}
              </dl>
              {!!saved?.version && (
                <a className="link" href={api.calibrationImageUrl(cameraId, saved.version)} target="_blank" rel="noreferrer">
                  <ExternalLink size={13} /> Imagen usada en la v{saved.version}
                </a>
              )}
            </div>
            {error && <div className="alert">{error}</div>}
          </div>
        </div>
      </div>
      <div className="modal-foot">
        <span className="muted" style={{ fontSize: 12 }}>
          Cada guardado crea una nueva versión con su imagen; las anteriores quedan en el historial.
        </span>
        <div className="spacer" />
        <button className="btn primary" onClick={save} disabled={busy || !img}>
          {busy ? <LoaderCircle size={15} className="spin" /> : <Save size={15} />} Guardar calibración
        </button>
      </div>
    </>
  );
}
