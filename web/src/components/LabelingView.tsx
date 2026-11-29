// Vista "Etiquetado": lista de clips grabados, visor con
// reproducción en tiempo real, línea de tiempo con miniaturas e intervalos, y guardado con
// etiquetas en un archivo con el nombre del video: clip.mp4 → clip.etiquetas.csv.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle, CheckCircle2, ChevronLeft, ChevronRight, ChevronsLeft, ChevronsRight, CircleDot,
  Eraser, FileVideo, Film, Keyboard, LoaderCircle, Pause, Play, RefreshCw, Redo2, Save, Search,
  Trash2, Undo2, Wand2,
} from "lucide-react";
import {
  CLASS, CLASSES, coverage, edgeLimits, fillNormal, fmtTime, frameEnd, indexAt,
  insertInterval, labelingApi, parseTime, withId,
} from "../labeling";
import type { ClassId, ClipIndex, ClipItem, ClipStatus, Iv, LabelRow, SaveResult } from "../labeling";
import { LabelTimeline } from "./LabelTimeline";

function pref(key: string, fallback: string): string {
  try { return localStorage.getItem(`pulpeo.${key}`) ?? fallback; } catch { return fallback; }
}
function savePref(key: string, value: string) {
  try { localStorage.setItem(`pulpeo.${key}`, value); } catch { /* sin almacenamiento */ }
}

type Filter = "pendientes" | "etiquetados" | "eventos" | "todos";
const FILTERS: { id: Filter; label: string; group?: ClipItem["group"] }[] = [
  { id: "pendientes", label: "Pendientes", group: "pendiente" },
  { id: "etiquetados", label: "Etiquetados", group: "etiquetado" },
  { id: "eventos", label: "Eventos del panel", group: "evento" },
  { id: "todos", label: "Todos" },
];
const PARTITION_LABEL: Record<string, string> = {
  entrenamiento: "entrenamiento", validacion: "validación", prueba: "prueba", reserva: "reserva",
};
const SPEEDS = [0.5, 1, 2, 4, 8];

// =========================================================================================
export function LabelingView({ onToast }: { onToast: (m: string) => void }) {
  const [clips, setClips] = useState<ClipItem[]>([]);
  const [filter, setFilter] = useState<Filter>(() => {
    const f = pref("labFilter", "pendientes");
    return FILTERS.some((x) => x.id === f) ? (f as Filter) : "pendientes";
  });
  const [search, setSearch] = useState("");
  const [clipId, setClipId] = useState<string | null>(() => new URLSearchParams(location.search).get("clip"));
  const [status, setStatus] = useState<ClipStatus | null>(null);
  const [index, setIndex] = useState<ClipIndex | null>(null);
  const [ivs, setIvs] = useState<Iv[]>([]);
  const [labeler, setLabeler] = useState(() => pref("labeler", ""));
  const [cur, setCur] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [epoch, setEpoch] = useState(0); // cambia al buscar durante la reproducción
  const [markIn, setMarkIn] = useState<number | null>(null);
  const [markOut, setMarkOut] = useState<number | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [result, setResult] = useState<SaveResult | null>(null);
  const [showKeys, setShowKeys] = useState(false);
  const undo = useRef<Iv[][]>([]), redo = useRef<Iv[][]>([]);
  const curRef = useRef(cur);
  curRef.current = cur;

  // -- lista de clips ---------------------------------------------------------------------
  const refresh = useCallback(() => labelingApi.clips().then(setClips).catch(() => undefined), []);
  useEffect(() => {
    refresh();
  }, [refresh]);
  const busy = clips.some((c) => c.status.state === "en_cola" || c.status.state === "procesando");
  useEffect(() => {
    if (!busy) return;
    const t = window.setInterval(refresh, 1500);
    return () => window.clearInterval(t);
  }, [busy, refresh]);
  useEffect(() => savePref("labeler", labeler), [labeler]);
  useEffect(() => savePref("labFilter", filter), [filter]);
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (dirty) e.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  const clip = clips.find((c) => c.id === clipId) ?? null;

  const openClip = (id: string) => {
    if (id === clipId) return;
    if (dirty && !window.confirm("Hay cambios sin guardar en este clip. ¿Descartarlos?")) return;
    setClipId(id);
  };

  // -- carga de un clip: etiquetas e índice (lo prepara si hace falta) ----------------------
  // Al guardar, un video pendiente pasa a etiquetados/ y cambia su id: no se recarga.
  const movedTo = useRef<string | null>(null);
  useEffect(() => {
    if (!clipId) return;
    if (movedTo.current === clipId) {
      movedTo.current = null;
      const url = new URL(location.href);
      url.searchParams.set("clip", clipId);
      history.replaceState(null, "", url);
      return;
    }
    let alive = true, timer = 0;
    setIndex(null); setStatus(null); setPlaying(false); setCur(0);
    setMarkIn(null); setMarkOut(null); setSelected(null); setResult(null);
    const url = new URL(location.href);
    url.searchParams.set("clip", clipId);
    history.replaceState(null, "", url);
    (async () => {
      try {
        const lab = await labelingApi.labels(clipId);
        if (!alive) return;
        setIvs(lab.intervals.map(withId));
        setDirty(false);
        undo.current = []; redo.current = [];
        let st = await labelingApi.status(clipId);
        if (st.state === "sin_indice" || st.state === "error") st = await labelingApi.requestIndex(clipId);
        const poll = async () => {
          if (!alive) return;
          st = await labelingApi.status(clipId);
          setStatus(st);
          if (st.state === "listo") {
            const ix = await labelingApi.index(clipId);
            if (alive) { setIndex(ix); refresh(); }
          } else if (st.state !== "error") timer = window.setTimeout(poll, 500);
        };
        setStatus(st);
        await poll();
      } catch (e) {
        if (alive) onToast(`No se pudo abrir el clip: ${String(e)}`);
      }
    })();
    return () => { alive = false; window.clearTimeout(timer); };
  }, [clipId, refresh, onToast]);

  // -- edición con deshacer ------------------------------------------------------------------
  const commit = useCallback((next: Iv[]) => {
    undo.current.push(ivs);
    if (undo.current.length > 200) undo.current.shift();
    redo.current = [];
    setIvs(next);
    setDirty(true);
    setResult(null);
  }, [ivs]);
  const doUndo = () => {
    const prev = undo.current.pop();
    if (!prev) return;
    redo.current.push(ivs); setIvs(prev); setDirty(true);
  };
  const doRedo = () => {
    const next = redo.current.pop();
    if (!next) return;
    undo.current.push(ivs); setIvs(next); setDirty(true);
  };

  // -- tiempo y reproducción -----------------------------------------------------------------
  const tCur = index ? index.times[Math.min(cur, index.frames - 1)] : 0;
  const seekFrame = useCallback((i: number) => {
    if (!index) return;
    setCur(Math.min(Math.max(i, 0), index.frames - 1));
    setEpoch((e) => e + 1);
  }, [index]);
  const seekTime = useCallback((t: number) => { if (index) seekFrame(indexAt(index.times, t)); }, [index, seekFrame]);

  useEffect(() => {
    if (!playing || !index) return;
    let raf = 0;
    const w0 = performance.now(), start = index.times[curRef.current];
    const tick = () => {
      const t = start + ((performance.now() - w0) / 1000) * speed;
      if (t >= index.duration_s) { setCur(index.frames - 1); setPlaying(false); return; }
      const i = indexAt(index.times, t);
      if (i !== curRef.current) setCur(i);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, index, epoch]);

  // -- acciones de etiquetado ----------------------------------------------------------------
  const sel = ivs.find((v) => v.id === selected) ?? null;
  const doMarkIn = () => {
    if (!index) return;
    setMarkIn(tCur);
    if (markOut !== null && markOut <= tCur) setMarkOut(null);
  };
  const doMarkOut = () => { if (index) setMarkOut(frameEnd(index, cur)); };

  const applyClass = (c: ClassId) => {
    if (!index) return;
    if (markIn !== null) {
      let a = markIn, b = markOut ?? frameEnd(index, cur);
      if (b <= a + 1e-6) { a = tCur; b = frameEnd(index, indexAt(index.times, markIn)); }
      const iv = withId({ inicio: a, fin: b, clase: c, etiquetador: labeler, revisor: "", notas: "" });
      commit(insertInterval(ivs, iv));
      setSelected(iv.id); setMarkIn(null); setMarkOut(null);
    } else if (sel) {
      if (sel.clase === c) return;
      const iv = { ...sel, clase: c };
      commit(insertInterval(ivs.filter((v) => v.id !== sel.id), iv));
    } else {
      onToast("Marque el inicio (I) y el fin (O) del tramo, o seleccione un intervalo");
    }
  };
  const removeSelected = () => {
    if (!sel) return;
    commit(ivs.filter((v) => v.id !== sel.id));
    setSelected(null);
  };
  const patchSelected = (patch: Partial<LabelRow>) => {
    if (!sel || !index) return;
    const next = { ...sel, ...patch };
    if (patch.inicio !== undefined || patch.fin !== undefined) {
      const [lo, hi] = edgeLimits(ivs, sel, index.duration_s);
      next.inicio = Math.max(lo, Math.min(next.inicio, hi));
      next.fin = Math.min(hi, Math.max(next.fin, lo));
      if (next.fin - next.inicio < 0.01) { onToast("El fin debe ser posterior al inicio"); return; }
    }
    commit(ivs.map((v) => (v.id === sel.id ? next : v)));
  };
  const dragging = useRef(false);
  const onEdge = (id: number, edge: "inicio" | "fin", t: number, done: boolean) => {
    if (!index) return;
    const iv = ivs.find((v) => v.id === id);
    if (!iv) return;
    const [lo, hi] = edgeLimits(ivs, iv, index.duration_s);
    const minLen = 0.01;
    const v = edge === "inicio" ? Math.min(Math.max(t, lo), iv.fin - minLen) : Math.max(Math.min(t, hi), iv.inicio + minLen);
    const next = ivs.map((o) => (o.id === id ? { ...o, [edge]: v } : o));
    if (!dragging.current) { undo.current.push(ivs); redo.current = []; dragging.current = true; }
    setIvs(next); setDirty(true); setResult(null);
    seekTime(edge === "inicio" ? v : Math.max(v - 1e-3, 0));
    if (done) dragging.current = false;
  };
  const fill = () => {
    if (!index) return;
    commit(fillNormal(ivs, index.duration_s, labeler));
  };

  const save = async () => {
    if (!clipId || !index || saving) return;
    if (!labeler.trim()) { onToast("Escriba sus iniciales (etiquetador) antes de guardar"); return; }
    setSaving(true);
    try {
      const rows: LabelRow[] = ivs.map(({ id: _id, ...r }) => ({ ...r, etiquetador: r.etiquetador || labeler }));
      const r = await labelingApi.save(clipId, rows);
      setResult(r);
      setDirty(false);
      if (r.moved) { movedTo.current = r.clip; setClipId(r.clip); }
      const where = r.moved ? (r.clip.includes("/") ? " (el video pasó a etiquetados/)" : " (el video volvió a pendientes)") : "";
      onToast(r.note ?? (r.issues.length ? `Guardado con ${r.issues.length} observaciones${where}` : `Etiquetas guardadas en ${r.csv}${where}`));
      refresh();
    } catch (e) {
      onToast(`No se pudo guardar: ${String(e)}`);
    } finally {
      setSaving(false);
    }
  };

  // -- teclado ---------------------------------------------------------------------------
  const handler = useRef<(e: KeyboardEvent) => void>(() => undefined);
  handler.current = (e: KeyboardEvent) => {
    const tag = (e.target as HTMLElement).tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (!index) return;
    const k = e.key, ctrl = e.ctrlKey || e.metaKey;
    const fpsStep = (s: number) => seekTime(tCur + s);
    if (ctrl && k.toLowerCase() === "s") { e.preventDefault(); void save(); return; }
    if (ctrl && k.toLowerCase() === "z") { e.preventDefault(); doUndo(); return; }
    if (ctrl && k.toLowerCase() === "y") { e.preventDefault(); doRedo(); return; }
    if (ctrl) return;
    const cls = CLASSES.find((c) => c.key === k.toUpperCase());
    if (k === " ") { e.preventDefault(); setPlaying((p) => !p); }
    else if (k === "ArrowRight") { e.preventDefault(); if (e.shiftKey) fpsStep(5); else seekFrame(cur + 1); }
    else if (k === "ArrowLeft") { e.preventDefault(); if (e.shiftKey) fpsStep(-5); else seekFrame(cur - 1); }
    else if (k === "PageDown") { e.preventDefault(); fpsStep(60); }
    else if (k === "PageUp") { e.preventDefault(); fpsStep(-60); }
    else if (k === "Home") seekFrame(0);
    else if (k === "End") seekFrame(index.frames - 1);
    else if (k.toLowerCase() === "i") doMarkIn();
    else if (k.toLowerCase() === "o") doMarkOut();
    else if (k === "Escape") { setMarkIn(null); setMarkOut(null); setSelected(null); }
    else if (k === "Delete" || k === "Backspace") removeSelected();
    else if (cls) applyClass(cls.id);
    else return;
  };
  useEffect(() => {
    const fn = (e: KeyboardEvent) => handler.current(e);
    window.addEventListener("keydown", fn);
    return () => window.removeEventListener("keydown", fn);
  }, []);

  // -- derivados -------------------------------------------------------------------------
  const groupOf = FILTERS.find((f) => f.id === filter)?.group;
  const nGroup = (g?: ClipItem["group"]) => (g ? clips.filter((c) => c.group === g).length : clips.length);
  const visible = useMemo(() => clips.filter((c) =>
    (!groupOf || c.group === groupOf)
    && (!search || `${c.folder}/${c.name}`.toLowerCase().includes(search.toLowerCase()))), [clips, groupOf, search]);
  const active = ivs.filter((v) => v.inicio <= tCur + 1e-6 && tCur < v.fin - 1e-6);
  const cov = index ? coverage(ivs, index.duration_s) : 0;
  const counts = CLASSES.map((c) => ({ c, n: ivs.filter((v) => v.clase === c.id).length, s: ivs.filter((v) => v.clase === c.id).reduce((a, v) => a + v.fin - v.inicio, 0) }));

  // =======================================================================================
  return (
    <>
      <aside className="sidebar glass lab-clips">
        <div className="panel-head">
          <div className="panel-title">Clips<span className="count">{clips.length}</span></div>
          <button className="btn icon sm" title="Actualizar la lista" onClick={refresh}><RefreshCw size={14} /></button>
        </div>
        <div className="lab-filter">
          <select className="input lab-source" value={filter} title="Qué videos se listan"
            onChange={(e) => setFilter(e.target.value as Filter)}>
            {FILTERS.map((f) => <option key={f.id} value={f.id}>{f.label} ({nGroup(f.group)})</option>)}
          </select>
          <div className="lab-search">
            <Search size={14} />
            <input className="input" placeholder="Buscar" value={search} onChange={(e) => setSearch(e.target.value)} />
          </div>
        </div>
        <div className="cam-list">
          {visible.length === 0 && (
            <div className="empty">
              {clips.length === 0
                ? <>No hay videos en <span className="mono">data/</span>.<br />Grabe clips con <span className="mono">pulpeo record</span> o copie los videos ahí.</>
                : search ? "Ningún clip coincide con la búsqueda."
                : filter === "etiquetados" ? "Aún no hay clips etiquetados."
                : filter === "eventos" ? "No hay eventos registrados por el panel."
                : "No quedan clips por etiquetar."}
            </div>
          )}
          {visible.map((c) => <ClipRow key={c.id} c={c} active={c.id === clipId}
            onOpen={() => openClip(c.id)}
            onPrepare={() => labelingApi.requestIndex(c.id).then(refresh).catch(() => undefined)} />)}
        </div>
        <div className="sidebar-foot">
          <span>{nGroup("pendiente")} pendientes · {nGroup("etiquetado")} etiquetados · {nGroup("evento")} eventos</span>
          <span className="mono">*.etiquetas.csv</span>
        </div>
      </aside>

      <main className="main glass lab-main">
        {!clipId ? (
          <div className="empty" style={{ margin: "auto", maxWidth: 460 }}>
            <Film size={28} /><br />Elija un clip de la lista para etiquetarlo.<br />
            Al abrirlo por primera vez se prepara (una sola vez): se leen sus cuadros con el tiempo real de captura y se generan las miniaturas.
          </div>
        ) : (
          <>
            <div className="lab-top">
              <div className="lab-video">
                {index ? <FrameView clip={clipId} index={index} cur={cur} /> : <Preparing status={status} />}
                {index && (
                  <div className="lab-osd">
                    <span className="mono">{fmtTime(tCur, 2)}</span>
                    <span className="mono muted">cuadro {cur + 1} / {index.frames}</span>
                    {active.map((v) => (
                      <span key={v.id} className="chip" style={{ ["--c" as string]: CLASS[v.clase].color }}>{CLASS[v.clase].label}</span>
                    ))}
                  </div>
                )}
                {index && (
                  <div className="lab-transport">
                    <button className="btn icon sm" title="Inicio (Inicio)" onClick={() => seekFrame(0)}><ChevronsLeft size={15} /></button>
                    <button className="btn icon sm" title="Cuadro anterior (←) · 5 s (Mayús + ←)" onClick={() => seekFrame(cur - 1)}><ChevronLeft size={15} /></button>
                    <button className="btn primary sm" style={{ width: 70 }} onClick={() => setPlaying(!playing)} title="Reproducir / pausar (espacio)">
                      {playing ? <><Pause size={14} /> Pausa</> : <><Play size={14} /> Play</>}
                    </button>
                    <button className="btn icon sm" title="Cuadro siguiente (→) · 5 s (Mayús + →)" onClick={() => seekFrame(cur + 1)}><ChevronRight size={15} /></button>
                    <button className="btn icon sm" title="Fin (Fin)" onClick={() => seekFrame(index.frames - 1)}><ChevronsRight size={15} /></button>
                    <div className="segmented" title="Velocidad de reproducción">
                      {SPEEDS.map((s) => (
                        <button key={s} className={speed === s ? "active" : ""} onClick={() => setSpeed(s)}>{s}×</button>
                      ))}
                    </div>
                    <div className="spacer" />
                    <button className="btn sm" title="Marcar el inicio del tramo en este cuadro (I)" onClick={doMarkIn}>
                      <CircleDot size={13} /> Inicio <kbd>I</kbd></button>
                    <button className="btn sm" title="Marcar el fin del tramo, incluyendo este cuadro (O)" onClick={doMarkOut}>
                      <CircleDot size={13} /> Fin <kbd>O</kbd></button>
                  </div>
                )}
              </div>

              <SidePanel
                clip={clip} clipId={clipId} index={index}
                labeler={labeler} onLabeler={setLabeler}
                markIn={markIn} markOut={markOut} onClearMarks={() => { setMarkIn(null); setMarkOut(null); }}
                ivs={ivs} sel={sel} onSelect={(v) => { setSelected(v.id); seekTime(v.inicio); }}
                onClass={applyClass} onPatch={patchSelected} onDelete={removeSelected}
                onReviewed={() => patchSelected({ revisor: labeler })}
                counts={counts} cov={cov}
                dirty={dirty} saving={saving} result={result} onSave={save} onFill={fill}
                onUndo={doUndo} onRedo={doRedo} showKeys={showKeys} onKeys={() => setShowKeys(!showKeys)}
              />
            </div>
            {index && (
              <LabelTimeline clip={clipId} index={index} ivs={ivs} t={tCur} markIn={markIn} markOut={markOut}
                selected={selected} follow={playing} onSeek={seekTime}
                onSelect={setSelected} onEdge={onEdge} />
            )}
          </>
        )}
      </main>
    </>
  );
}

// =========================================================================================
function ClipRow({ c, active, onOpen, onPrepare }: { c: ClipItem; active: boolean; onOpen: () => void; onPrepare: () => void }) {
  const st = c.status.state;
  return (
    <div className={`cam-item lab-clip${active ? " selected" : ""}`} onClick={onOpen} title={`${c.folder}/${c.name}`}>
      <div className="cam-icon"><FileVideo size={18} strokeWidth={1.8} /></div>
      <div style={{ minWidth: 0 }}>
        <div className="cam-name">{c.name}</div>
        <div className="cam-meta">
          <span className="mono">{c.folder || "."}</span>
          <span>· {c.size_mb} MB</span>
        </div>
        <div className="lab-tags">
          {c.group === "evento" && <span className="chip muted">evento</span>}
          {c.partition && <span className={`chip part-${c.partition}`}>{PARTITION_LABEL[c.partition]}</span>}
          {c.tag && <TagChips tag={c.tag} />}
          {st === "procesando" && <span className="chip muted">preparando {Math.round(c.status.progress * 100)} %</span>}
          {st === "en_cola" && <span className="chip muted">en cola</span>}
          {st === "error" && <span className="chip" style={{ ["--c" as string]: "#e5484d" }} title={c.status.message}>error</span>}
        </div>
      </div>
      <div className="cam-actions">
        {st === "sin_indice" && (
          <button className="btn icon sm" title="Preparar ahora (cuadros y miniaturas)"
            onClick={(e) => { e.stopPropagation(); onPrepare(); }}><Wand2 size={14} /></button>
        )}
      </div>
    </div>
  );
}

function TagChips({ tag }: { tag: string }) {
  if (tag === "normal") return <span className="chip" style={{ ["--c" as string]: CLASS.rebose_normal.color }}>sin eventos</span>;
  if (tag === "sin-etiquetas") return <span className="chip muted">sin etiquetas</span>;
  return <>{tag.split("-").map((part) => {
    const m = /^([a-z]+)(\d+)$/.exec(part);
    const def = CLASSES.find((c) => c.tag === m?.[1]);
    return <span key={part} className="chip" style={{ ["--c" as string]: def?.color ?? "#8b95a7" }}>{def ? def.label : part}{m ? ` ×${m[2]}` : ""}</span>;
  })}</>;
}

function Preparing({ status }: { status: ClipStatus | null }) {
  if (status?.state === "error") {
    return <div className="lab-preparing"><AlertTriangle size={22} color="var(--err)" /><div>No se pudo leer el clip.</div><div className="muted">{status.message}</div></div>;
  }
  const pct = Math.round((status?.progress ?? 0) * 100);
  return (
    <div className="lab-preparing">
      <LoaderCircle className="spin" size={22} />
      <div>{status?.state === "en_cola" ? "En cola para prepararse…" : `Preparando el clip (una sola vez): ${pct} %`}</div>
      <div className="lab-progress"><div style={{ width: `${pct}%` }} /></div>
      <div className="muted" style={{ fontSize: 12 }}>Se leen todos los cuadros con su tiempo real de captura y se generan las miniaturas de la línea de tiempo.</div>
    </div>
  );
}

// -- visor: dibuja el cuadro pedido; si llegan pedidos más rápido que las respuestas, muestra
//    el más reciente (la reproducción no se atrasa, salta cuadros) --------------------------------
function FrameView({ clip, index, cur }: { clip: string; index: ClipIndex; cur: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const cache = useRef(new Map<number, ImageBitmap>());
  const want = useRef(cur), drawn = useRef(-1), inflight = useRef(false), gen = useRef(0);

  useEffect(() => {
    gen.current++;
    cache.current.forEach((b) => b.close());
    cache.current.clear();
    drawn.current = -1;
  }, [clip, index.key]);

  const pump = useCallback(async () => {
    if (inflight.current) return;
    const g = gen.current;
    while (drawn.current !== want.current && g === gen.current) {
      const i = want.current;
      let bmp = cache.current.get(i);
      if (!bmp) {
        inflight.current = true;
        try {
          const r = await fetch(labelingApi.frameUrl(clip, index.key, i));
          if (!r.ok) return;
          bmp = await createImageBitmap(await r.blob());
        } catch {
          return;
        } finally {
          inflight.current = false;
        }
        if (g !== gen.current) { bmp.close(); return; }
        cache.current.set(i, bmp);
        if (cache.current.size > 90) {
          const old = cache.current.keys().next().value as number;
          cache.current.get(old)?.close();
          cache.current.delete(old);
        }
      }
      const c = canvas.current;
      if (c) {
        if (c.width !== bmp.width || c.height !== bmp.height) { c.width = bmp.width; c.height = bmp.height; }
        c.getContext("2d")!.drawImage(bmp, 0, 0);
      }
      drawn.current = i;
    }
  }, [clip, index.key]);

  useEffect(() => { want.current = cur; void pump(); }, [cur, pump]);
  return <canvas ref={canvas} className="lab-canvas" />;
}

// -- panel lateral -------------------------------------------------------------------------
interface SideProps {
  clip: ClipItem | null; clipId: string; index: ClipIndex | null;
  labeler: string; onLabeler: (s: string) => void;
  markIn: number | null; markOut: number | null; onClearMarks: () => void;
  ivs: Iv[]; sel: Iv | null; onSelect: (v: Iv) => void;
  onClass: (c: ClassId) => void; onPatch: (p: Partial<LabelRow>) => void; onDelete: () => void; onReviewed: () => void;
  counts: { c: (typeof CLASSES)[number]; n: number; s: number }[]; cov: number;
  dirty: boolean; saving: boolean; result: SaveResult | null; onSave: () => void; onFill: () => void;
  onUndo: () => void; onRedo: () => void; showKeys: boolean; onKeys: () => void;
}

function SidePanel(p: SideProps) {
  const sortedIvs = [...p.ivs].sort((a, b) => a.inicio - b.inicio);
  const csvName = (p.clip?.name ?? p.clipId.split("/").pop() ?? "").replace(/\.[^.]+$/, "") + ".etiquetas.csv";
  const selRef = useRef<HTMLDivElement>(null);
  useEffect(() => { selRef.current?.scrollIntoView({ block: "nearest" }); }, [p.sel?.id]);
  return (
    <div className="lab-side">
      <div className="card lab-clipinfo">
        <div className="cam-name" title={p.clipId}>{p.clip?.name ?? p.clipId}</div>
        <div className="muted" style={{ fontSize: 12 }}>
          {p.clip?.start ? `Inicio ${p.clip.start.replace("T", " ").replace("+00:00", " UTC")}${p.clip.start.endsWith("+00:00") ? "" : " (del nombre)"}` : "Hora de inicio desconocida"}
          {p.index && ` · ${fmtTime(p.index.duration_s, 0)} · ${p.index.frames} cuadros${p.index.fps_median ? ` · ~${p.index.fps_median} FPS` : ""}`}
        </div>
        <label className="lab-labeler">Etiquetador
          <input className="input mono" maxLength={6} placeholder="Iniciales" value={p.labeler}
            onChange={(e) => p.onLabeler(e.target.value.toUpperCase())} />
        </label>
      </div>

      <div className="card">
        <div className="section-title" style={{ display: "flex", alignItems: "center", marginBottom: 0 }}>
          Clase del tramo <span style={{ flex: 1 }} />
          <button className={`btn icon sm${p.showKeys ? " primary" : ""}`} title="Atajos de teclado" onClick={p.onKeys}>
            <Keyboard size={13} /></button>
        </div>
        {p.showKeys && (
          <div className="lab-keys">
            <span><kbd>Espacio</kbd> reproducir / pausar</span>
            <span><kbd>←</kbd><kbd>→</kbd> cuadro · <kbd>Mayús</kbd> ±5 s · <kbd>RePág</kbd><kbd>AvPág</kbd> ±1 min</span>
            <span><kbd>I</kbd> inicio · <kbd>O</kbd> fin · <kbd>Esc</kbd> quitar marcas</span>
            <span><kbd>Supr</kbd> eliminar · <kbd>Ctrl+Z</kbd>/<kbd>Ctrl+Y</kbd> deshacer/rehacer · <kbd>Ctrl+S</kbd> guardar</span>
            <span>Doble clic en un intervalo: ir a su inicio · arrastre de sus bordes: ajustar</span>
          </div>
        )}
        <div className="lab-classes">
          {CLASSES.map((c) => (
            <button key={c.id} className={`lab-class${p.sel?.clase === c.id ? " on" : ""}`} style={{ ["--c" as string]: c.color }}
              onClick={() => p.onClass(c.id)} title={`${c.family === "calidad" ? "Condición de la imagen" : "Estado de la celda"} (${c.key})`}>
              <i /> {c.label} <kbd>{c.key}</kbd>
            </button>
          ))}
        </div>
        <div className="lab-marks">
          {p.markIn === null && p.markOut === null
            ? <span className="muted">Marque <kbd>I</kbd> inicio y <kbd>O</kbd> fin, y luego la clase. O seleccione un intervalo para cambiarlo.</span>
            : <>
                <span className="mono">I {p.markIn === null ? "—" : fmtTime(p.markIn, 2)}</span>
                <span className="mono">O {p.markOut === null ? "(cuadro actual)" : fmtTime(p.markOut, 2)}</span>
                <button className="btn icon sm" title="Quitar marcas (Esc)" onClick={p.onClearMarks}><Eraser size={13} /></button>
              </>}
        </div>
      </div>

      {p.sel && (
        <div ref={selRef} className="card lab-sel" style={{ ["--c" as string]: CLASS[p.sel.clase].color }}>
          <div className="section-title">Intervalo seleccionado</div>
          <div className="lab-row2">
            <TimeField label="Inicio" value={p.sel.inicio} onChange={(v) => p.onPatch({ inicio: v })} />
            <TimeField label="Fin" value={p.sel.fin} onChange={(v) => p.onPatch({ fin: v })} />
          </div>
          <div className="muted" style={{ fontSize: 12 }}>
            {CLASS[p.sel.clase].label} · {(p.sel.fin - p.sel.inicio).toFixed(2)} s · etiquetó {p.sel.etiquetador || "—"}
            {p.sel.revisor ? ` · revisó ${p.sel.revisor}` : ""}
          </div>
          <input className="input" placeholder="Notas (opcional)" value={p.sel.notas} maxLength={500}
            onChange={(e) => p.onPatch({ notas: e.target.value })} />
          <div style={{ display: "flex", gap: 6 }}>
            <button className="btn sm" disabled={!p.labeler || p.sel.revisor === p.labeler || p.sel.etiquetador === p.labeler}
              title={p.sel.etiquetador === p.labeler ? "La revisión la hace otra persona" : "Marcar como revisado por usted"}
              onClick={p.onReviewed}><CheckCircle2 size={13} /> Revisado</button>
            <div className="spacer" style={{ flex: 1 }} />
            <button className="btn sm danger" onClick={p.onDelete} title="Eliminar (Supr)"><Trash2 size={13} /> Eliminar</button>
          </div>
        </div>
      )}

      <div className="card lab-list">
        <div className="section-title" style={{ display: "flex", alignItems: "center" }}>
          Intervalos ({p.ivs.length}) <span style={{ flex: 1 }} />
          <button className="btn icon sm" title="Deshacer (Ctrl+Z)" onClick={p.onUndo}><Undo2 size={13} /></button>
          <button className="btn icon sm" title="Rehacer (Ctrl+Y)" onClick={p.onRedo}><Redo2 size={13} /></button>
        </div>
        <div className="lab-ivs">
          {sortedIvs.length === 0 && <div className="muted" style={{ fontSize: 12.5 }}>Sin intervalos todavía.</div>}
          {sortedIvs.map((v) => (
            <div key={v.id} className={`lab-iv${p.sel?.id === v.id ? " sel" : ""}`} onClick={() => p.onSelect(v)}
              style={{ ["--c" as string]: CLASS[v.clase].color }}>
              <i /><span>{CLASS[v.clase].label}</span>
              <span className="mono muted">{fmtTime(v.inicio, 1)}–{fmtTime(v.fin, 1)}</span>
              {v.revisor && <CheckCircle2 size={12} color="var(--ok)" />}
            </div>
          ))}
        </div>
        <div className="lab-summary">
          <div className="lab-cov" title="Fracción del clip con estado etiquetado (todo el clip debería quedar cubierto)">
            <div style={{ width: `${Math.min(p.cov, 1) * 100}%` }} />
          </div>
          <span className="muted">{Math.round(p.cov * 100)} % del clip con estado</span>
          <button className="btn sm" disabled={!p.index || p.cov >= 0.999} onClick={p.onFill}
            title="Etiqueta como rebose normal todo lo que aún no tiene estado">
            <Wand2 size={13} /> Completar con rebose normal</button>
        </div>
      </div>

      <div className="card lab-save">
        <div className="lab-save-row">
          <button className="btn primary" disabled={!p.index || p.saving || !p.dirty} onClick={p.onSave}>
            {p.saving ? <LoaderCircle className="spin" size={15} /> : <Save size={15} />}
            {p.dirty ? "Guardar" : "Guardado"}
          </button>
          <span className="muted" title="Las etiquetas se guardan junto al video, con su mismo nombre">
            En <span className="mono">{csvName}</span>
          </span>
        </div>
        {p.result && p.result.issues.length > 0 && (
          <div className="alert warn">
            Guardado en <b>{p.result.csv}</b>, con observaciones:
            {p.result.issues.length > 0 && <ul>{p.result.issues.map((m) => <li key={m}>{m}</li>)}</ul>}
          </div>
        )}
      </div>
    </div>
  );
}

function TimeField({ label, value, onChange }: { label: string; value: number; onChange: (v: number) => void }) {
  const [text, setText] = useState(fmtTime(value, 3));
  useEffect(() => setText(fmtTime(value, 3)), [value]);
  const commitText = () => {
    const v = parseTime(text);
    if (v === null) setText(fmtTime(value, 3)); else if (Math.abs(v - value) > 1e-4) onChange(v);
  };
  return (
    <label>{label}
      <input className="input mono" value={text} onChange={(e) => setText(e.target.value)}
        onBlur={commitText} onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} />
    </label>
  );
}
