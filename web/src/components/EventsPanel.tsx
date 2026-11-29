// Panel lateral de eventos de pulpeo: lista, reproducción y revisión.
// Cada evento es un clip con video, estampas de tiempo y la curva del modelo. Aceptar o
// rechazar escribe sus etiquetas (<clip>.etiquetas.csv), que entran al próximo entrenamiento.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  ArrowLeft, Check, ChevronLeft, ChevronRight, HardDrive, ListFilter, LoaderCircle, Pause, Play,
  Settings2, SquarePen, Trash2, TriangleAlert, Undo2, X,
} from "lucide-react";
import { activeFilters, eventsApi, fmtBytes, fmtLocal, KIND_INFO, NO_FILTERS, STATUS_INFO } from "../events";
import type { EventDetail, EventFilters, EventItem, EventKind, EventStatus, EventsSummary } from "../events";
import { ConfirmDialog } from "./ConfirmDialog";

function pref(key: string, fallback: string): string {
  try { return localStorage.getItem(`pulpeo.${key}`) ?? fallback; } catch { return fallback; }
}
function savePref(key: string, value: string) {
  try { localStorage.setItem(`pulpeo.${key}`, value); } catch { /* sin almacenamiento */ }
}

const FILTERS: { id: EventStatus | "todos"; label: string }[] = [
  { id: "pendiente", label: "Pendientes" },
  { id: "aceptado", label: "Pulpeo" },
  { id: "rechazado", label: "Sin pulpeo" },
  { id: "todos", label: "Todos" },
];
const REJECT_STATES = [
  { id: "rebose_normal", label: "Rebose normal" },
  { id: "celda_hundida", label: "Celda hundida" },
  { id: "celda_vacia", label: "Celda vacía" },
];
const QUALITY = [
  { id: "camara_sucia", label: "Cámara sucia" },
  { id: "costrones", label: "Costrones" },
];
function loadFilters(): EventFilters {
  try {
    const v = JSON.parse(localStorage.getItem("pulpeo.events.filters") ?? "null");
    return v && typeof v === "object" ? { ...NO_FILTERS, ...v } : NO_FILTERS;
  } catch { return NO_FILTERS; }
}
const pct = (v: number | null | undefined) => (v == null ? "—" : `${Math.round(v * 100)} %`);

interface Props {
  summary: EventsSummary | null;
  onChanged: () => void;
  onClose: () => void;
  onConfigure: () => void;
  onToast: (m: string) => void;
  onAdjust: (clip: string) => void;
}

export function EventsPanel({ summary, onChanged, onClose, onConfigure, onToast, onAdjust }: Props) {
  const [filter, setFilter] = useState<EventStatus | "todos">(() => pref("events.filter", "pendiente") as EventStatus);
  const [items, setItems] = useState<EventItem[] | null>(null);
  const [selId, setSelId] = useState<string | null>(null);
  const [reviewer, setReviewer] = useState(() => pref("labeler", ""));
  const [filters, setFilters] = useState<EventFilters>(loadFilters);
  const [showFilters, setShowFilters] = useState(() => activeFilters(loadFilters()) > 0);
  const [counts, setCounts] = useState<(Record<EventStatus, number> & { total: number }) | null>(null);
  const [purge, setPurge] = useState(false);
  useEffect(() => savePref("labeler", reviewer), [reviewer]);
  useEffect(() => savePref("events.filter", filter), [filter]);
  useEffect(() => savePref("events.filters", JSON.stringify(filters)), [filters]);
  const nActive = activeFilters(filters);

  const load = useCallback(() => {
    eventsApi.list(filter === "todos" ? undefined : filter, filters).then(setItems).catch(() => setItems([]));
    eventsApi.counts(filters).then(setCounts).catch(() => setCounts(null));
  }, [filter, filters]);
  useEffect(() => {
    setItems(null);
    load();
    const t = window.setInterval(load, 5000);
    return () => window.clearInterval(t);
  }, [load]);

  const used = summary?.size_bytes ?? 0, max = summary?.max_bytes ?? 1;
  const frac = Math.min(1, used / Math.max(max, 1));

  const afterChange = (id: string) => {
    // pasa al siguiente de la lista (el revisado puede salir del filtro)
    const list = items ?? [];
    const k = list.findIndex((i) => i.id === id);
    const next = list.slice(k + 1).find((i) => i.status === "pendiente")
      ?? list.slice(0, Math.max(k, 0)).reverse().find((i) => i.status === "pendiente");
    load();
    onChanged();
    setSelId(filter === "pendiente" ? next?.id ?? null : id);
  };

  return (
    <aside className="events-panel glass">
      <div className="panel-head ev-head">
        <div className="panel-title">Eventos</div>
        {summary && summary.counts.pendiente > 0 && (
          <span className="count" title="Eventos sin revisar">{summary.counts.pendiente}</span>
        )}
        <div className="spacer" style={{ flex: 1 }} />
        <button className="btn icon sm" onClick={onConfigure} title="Configuración de eventos"><Settings2 size={15} /></button>
        <button className="btn icon sm" onClick={onClose} title="Cerrar el panel"><X size={15} /></button>
      </div>

      <div className="ev-status">
        <div className="ev-usage" title={`Al llegar al máximo: ${summary?.when_full === "detener" ? "se detiene el guardado" : "se borran los más antiguos"}`}>
          <HardDrive size={14} />
          <div className="ev-bar"><div style={{ width: `${frac * 100}%` }} className={frac > 0.9 ? "hot" : ""} /></div>
          <span className="mono">{fmtBytes(used)} / {fmtBytes(max)}</span>
          <button className="btn icon sm" onClick={() => setPurge(true)} disabled={!summary?.total}
            title="Borrar eventos: todos los pendientes (sin etiquetar) o todo"><Trash2 size={14} /></button>
        </div>
        {summary && !summary.enabled && (
          <div className="alert warn">El registro de eventos está desactivado. Actívelo en la configuración (engranaje).</div>
        )}
        {summary?.warning && <div className="alert warn"><TriangleAlert size={13} /> {summary.warning}</div>}
      </div>

      {selId ? (
        <EventReview key={selId} id={selId} reviewer={reviewer} onReviewer={setReviewer}
          onBack={() => setSelId(null)} onToast={onToast} onAdjust={onAdjust}
          onChanged={() => afterChange(selId)}
          onDeleted={() => { afterChange(selId); }}
          onStep={(d) => {
            const list = items ?? [];
            const k = list.findIndex((i) => i.id === selId);
            const n = list[k + d];
            if (n) setSelId(n.id);
          }} />
      ) : (
        <>
          <div className="ev-filters">
            <div className="segmented">
              {FILTERS.map((f) => (
                <button key={f.id} className={filter === f.id ? "active" : ""} onClick={() => setFilter(f.id)}>
                  {f.label}{counts ? <span className="ev-n">{f.id === "todos" ? counts.total : counts[f.id]}</span> : null}
                </button>
              ))}
            </div>
            <div className="ev-filterbar">
              <button className={`btn sm${showFilters ? " primary" : ""}`} onClick={() => setShowFilters(!showFilters)}
                title="Filtrar por cámara, tipo, puntaje y fecha">
                <ListFilter size={14} /> Filtros{nActive > 0 && <span className="ev-badge">{nActive}</span>}
              </button>
              {nActive > 0 && (
                <button className="btn sm" onClick={() => setFilters({ ...NO_FILTERS, sort: filters.sort })}
                  title="Quitar todos los filtros"><X size={13} /> Limpiar</button>
              )}
              <div className="spacer" style={{ flex: 1 }} />
              <select className="input ev-sort" value={filters.sort} title="Orden de la lista"
                onChange={(e) => setFilters({ ...filters, sort: e.target.value as EventFilters["sort"] })}>
                <option value="fecha">Más recientes</option>
                <option value="puntaje">Mayor puntaje</option>
              </select>
            </div>
            {showFilters && <FilterBox f={filters} summary={summary} onChange={setFilters} />}
          </div>
          <div className="ev-list">
            {items === null ? <div className="empty"><LoaderCircle className="spin" size={18} /></div>
              : items.length === 0 ? (
                <div className="empty">
                  {nActive > 0 ? "Ningún evento cumple los filtros."
                    : filter === "pendiente"
                    ? "No hay eventos por revisar. Aparecerán aquí cuando el sistema detecte un pulpeo, o al pulsar «Marcar pulpeo» en una cámara."
                    : "No hay eventos en esta categoría."}
                </div>
              ) : items.map((it) => <EventRow key={it.id} it={it} onOpen={() => setSelId(it.id)} />)}
          </div>
        </>
      )}
      {purge && summary && (
        <PurgeDialog summary={summary} onCancel={() => setPurge(false)} onDone={(m) => {
          setPurge(false);
          setSelId(null);
          onToast(m);
          load();
          onChanged();
        }} />
      )}
    </aside>
  );
}

/** Filtros de la lista: cámara, tipo, puntaje (probabilidad máxima de pulpeo) y fechas. */
function FilterBox({ f, summary, onChange }: {
  f: EventFilters; summary: EventsSummary | null; onChange: (f: EventFilters) => void;
}) {
  const kinds = Object.keys(KIND_INFO) as EventKind[];
  const days = summary?.days ?? [];
  const clamp = (v: number) => Math.max(0, Math.min(100, Math.round(v)));
  return (
    <div className="ev-filterbox card">
      <label><span>Cámara</span>
        <select className="input" value={f.camera} onChange={(e) => onChange({ ...f, camera: e.target.value })}>
          <option value="">Todas</option>
          {(summary?.cameras ?? []).map((c) => <option key={c} value={c}>{c}</option>)}
          {f.camera && !summary?.cameras.includes(f.camera) && <option value={f.camera}>{f.camera}</option>}
        </select>
      </label>
      <div className="ev-fkinds">
        <span>Tipo</span>
        {kinds.map((k) => {
          const on = f.kinds.includes(k);
          return (
            <button key={k} className={`chip ev-kindbtn${on ? " on" : ""}`} style={{ "--c": KIND_INFO[k].color } as React.CSSProperties}
              title={KIND_INFO[k].hint} aria-pressed={on}
              onClick={() => onChange({ ...f, kinds: on ? f.kinds.filter((x) => x !== k) : [...f.kinds, k] })}>
              {KIND_INFO[k].label}
            </button>
          );
        })}
        {f.kinds.length === 0 && <span className="muted">todos</span>}
      </div>
      <div className="ev-frange" title="Puntaje: probabilidad máxima de pulpeo durante el evento">
        <span>Puntaje</span>
        <input className="input mono" type="number" min={0} max={100} step={5} value={f.pMin}
          onChange={(e) => onChange({ ...f, pMin: clamp(Number(e.target.value)) })} aria-label="Puntaje mínimo" />
        <span className="muted">a</span>
        <input className="input mono" type="number" min={0} max={100} step={5} value={f.pMax}
          onChange={(e) => onChange({ ...f, pMax: clamp(Number(e.target.value)) })} aria-label="Puntaje máximo" />
        <span className="muted">%</span>
      </div>
      <div className="ev-frange">
        <span>Fecha</span>
        <input className="input" type="date" value={f.since} min={days[0]} max={days[days.length - 1]}
          onChange={(e) => onChange({ ...f, since: e.target.value })} aria-label="Desde" />
        <span className="muted">a</span>
        <input className="input" type="date" value={f.until} min={days[0]} max={days[days.length - 1]}
          onChange={(e) => onChange({ ...f, until: e.target.value })} aria-label="Hasta" />
      </div>
    </div>
  );
}

/** Borrado masivo: todos los pendientes (sin etiquetar) o todo, con confirmación escrita. */
function PurgeDialog({ summary, onCancel, onDone }: {
  summary: EventsSummary; onCancel: () => void; onDone: (message: string) => void;
}) {
  const [scope, setScope] = useState<"pendientes" | "todos">("pendientes");
  const [typed, setTyped] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const reviewed = summary.counts.aceptado + summary.counts.rechazado;
  const n = scope === "pendientes" ? summary.counts.pendiente : summary.total;
  const ok = n > 0 && (scope === "pendientes" || typed.trim().toUpperCase() === "BORRAR");
  const run = async () => {
    setBusy(true);
    try {
      const r = await eventsApi.purge(scope);
      onDone(`Se borraron ${r.deleted} eventos (${fmtBytes(r.bytes)})`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };
  return createPortal(
    <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && onCancel()}>
      <div className="modal small" role="alertdialog" aria-modal="true">
        <div className="modal-head">
          <TriangleAlert size={20} color="var(--err)" />
          <h3>Borrar eventos</h3>
        </div>
        <div className="modal-body ev-purge">
          <label className={`ev-purge-opt${scope === "pendientes" ? " on" : ""}`}>
            <input type="radio" checked={scope === "pendientes"} onChange={() => setScope("pendientes")} />
            <div>
              <b>Todos los pendientes (sin etiquetar)</b>
              <span>{summary.counts.pendiente} eventos · {fmtBytes(summary.pending_bytes)}. Se conservan los {reviewed} revisados.</span>
            </div>
          </label>
          <label className={`ev-purge-opt${scope === "todos" ? " on" : ""}`}>
            <input type="radio" checked={scope === "todos"} onChange={() => setScope("todos")} />
            <div>
              <b>Todo</b>
              <span>{summary.total} eventos · {fmtBytes(summary.size_bytes)}, incluidos los {reviewed} revisados
                (datos de entrenamiento) y el historial de sus etiquetas.</span>
            </div>
          </label>
          {scope === "todos" && (
            <label className="ev-purge-confirm">
              <span>Escriba <b>BORRAR</b> para confirmar</span>
              <input className="input mono" value={typed} onChange={(e) => setTyped(e.target.value)} autoFocus />
            </label>
          )}
          <span className="hint">No se puede deshacer. Los clips que ya se extrajeron a un conjunto de datos
            (<span className="mono">data/dataset/</span>) no se tocan.</span>
          {error && <div className="alert">{error}</div>}
        </div>
        <div className="modal-foot">
          <div className="spacer" />
          <button className="btn" onClick={onCancel}>Cancelar</button>
          <button className="btn danger" disabled={!ok || busy} onClick={run}>
            <Trash2 size={14} /> Borrar {n} eventos
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}

function EventRow({ it, onOpen }: { it: EventItem; onOpen: () => void }) {
  const { date, time } = fmtLocal(it.start_utc);
  const k = KIND_INFO[it.kind], s = STATUS_INFO[it.status];
  return (
    <button className="ev-row" onClick={onOpen}>
      <img src={eventsApi.thumbUrl(it.id)} alt="" loading="lazy" />
      <div className="ev-row-body">
        <div className="ev-row-top">
          <b>{it.camera_id}</b>
          <span className="mono">{time}</span>
          <span className="muted">{date}</span>
        </div>
        <div className="ev-row-tags">
          <span className="chip" style={{ "--c": k.color } as React.CSSProperties} title={k.hint}>{k.label}</span>
          {it.status !== "pendiente" && <span className="chip" style={{ "--c": s.color } as React.CSSProperties}>{s.label}</span>}
          <span className="muted mono">{it.duration_s.toFixed(0)} s · p máx {pct(it.p_max)}</span>
        </div>
      </div>
    </button>
  );
}

interface ReviewProps {
  id: string;
  reviewer: string;
  onReviewer: (s: string) => void;
  onBack: () => void;
  onToast: (m: string) => void;
  onAdjust: (clip: string) => void;
  onChanged: () => void;
  onDeleted: () => void;
  onStep: (d: number) => void;
}

function EventReview({ id, reviewer, onReviewer, onBack, onToast, onAdjust, onChanged, onDeleted, onStep }: ReviewProps) {
  const [d, setD] = useState<EventDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rejectState, setRejectState] = useState("rebose_normal");
  const [quality, setQuality] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);

  useEffect(() => {
    eventsApi.detail(id).then((x) => {
      setD(x);
      // empieza en el disparo (o en la marca manual)
      const t0 = x.event.marca_manual_s ?? x.event.disparo_s;
      setI(Math.max(0, x.times.findIndex((t) => t >= t0 - 1)));
    }).catch((e) => setError(String(e)));
  }, [id]);

  // reproducción en tiempo real, con las estampas de tiempo del clip
  useEffect(() => {
    if (!playing || !d) return;
    if (i >= d.times.length - 1) { setPlaying(false); return; }
    const dt = Math.max(20, (d.times[i + 1] - d.times[i]) * 1000);
    const t = window.setTimeout(() => setI(i + 1), dt);
    return () => window.clearTimeout(t);
  }, [playing, i, d]);
  // precarga de los cuadros siguientes
  useEffect(() => {
    if (!d) return;
    for (let k = i + 1; k < Math.min(d.times.length, i + 12); k++) new Image().src = eventsApi.frameUrl(id, k);
  }, [i, d, id]);

  const proposed = useMemo(() => d?.proposal.intervalos.filter((s) => s[2] === "pulpeo") ?? [], [d]);

  const review = async (decision: "aceptar" | "rechazar") => {
    if (!d) return;
    if (!reviewer.trim()) { onToast("Escriba sus iniciales (revisor) antes de revisar"); return; }
    setBusy(true);
    try {
      await eventsApi.review(id, decision, reviewer, rejectState, quality);
      onToast(decision === "aceptar" ? "Evento aceptado: pulpeo (etiquetas guardadas)"
        : "Evento rechazado: sin pulpeo (etiquetas guardadas)");
      onChanged();
    } catch (e) {
      onToast(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  const reopen = async () => {
    try { await eventsApi.reopen(id); onToast("El evento volvió a pendiente"); onChanged(); }
    catch (e) { onToast(String(e)); }
  };
  const remove = async () => {
    setConfirmDelete(false);
    try { await eventsApi.remove(id); onToast("Evento eliminado"); onDeleted(); }
    catch (e) { onToast(String(e)); }
  };

  // atajos de teclado (fuera de los campos de texto)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || !d || confirmDelete) return;
      if (e.key === " ") { e.preventDefault(); setPlaying((p) => !p); }
      else if (e.key === "ArrowRight") { setPlaying(false); setI((k) => Math.min(d.times.length - 1, k + 1)); }
      else if (e.key === "ArrowLeft") { setPlaying(false); setI((k) => Math.max(0, k - 1)); }
      else if (e.key === "a" || e.key === "A") { if (d.status === "pendiente" && proposed.length) review("aceptar"); }
      else if (e.key === "r" || e.key === "R") { if (d.status === "pendiente") review("rechazar"); }
      else if (e.key === "Escape") onBack();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  if (error) return <div className="ev-review"><button className="btn sm" onClick={onBack}><ArrowLeft size={14} /> Volver</button><div className="alert">{error}</div></div>;
  if (!d) return <div className="ev-review"><div className="empty"><LoaderCircle className="spin" size={18} /></div></div>;

  const { date, time } = fmtLocal(d.start_utc);
  const k = KIND_INFO[d.kind];
  const t = d.times[i] ?? 0;
  const pending = d.status === "pendiente";

  return (
    <div className="ev-review">
      <div className="ev-review-head">
        <button className="btn sm" onClick={onBack} title="Volver a la lista (Esc)"><ArrowLeft size={14} /></button>
        <button className="btn icon sm" onClick={() => onStep(-1)} title="Evento anterior"><ChevronLeft size={14} /></button>
        <button className="btn icon sm" onClick={() => onStep(1)} title="Evento siguiente"><ChevronRight size={14} /></button>
        <div className="ev-review-title">
          <b>{d.camera_id}</b> <span className="mono">{time}</span> <span className="muted">{date}</span>
        </div>
        <span className="chip" style={{ "--c": k.color } as React.CSSProperties} title={k.hint}>{k.label}</span>
      </div>

      <div className="ev-player" onClick={() => setPlaying(!playing)}>
        <img src={eventsApi.frameUrl(id, i)} alt="Cuadro del evento" />
        <div className="ev-osd mono">{t.toFixed(1)} s / {d.duration_s.toFixed(1)} s</div>
      </div>
      <div className="ev-transport">
        <button className="btn icon sm" onClick={() => { setPlaying(false); setI(Math.max(0, i - 1)); }} title="Cuadro anterior (←)"><ChevronLeft size={14} /></button>
        <button className="btn icon sm" onClick={() => setPlaying(!playing)} title="Reproducir o pausar (espacio)">
          {playing ? <Pause size={14} /> : <Play size={14} />}
        </button>
        <button className="btn icon sm" onClick={() => { setPlaying(false); setI(Math.min(d.times.length - 1, i + 1)); }} title="Cuadro siguiente (→)"><ChevronRight size={14} /></button>
        <span className="muted mono">cuadro {i + 1}/{d.times.length}</span>
      </div>
      <EventCurve d={d} t={t} proposed={proposed} onSeek={(s) => {
        setPlaying(false);
        let best = 0;
        d.times.forEach((x, j) => { if (Math.abs(x - s) < Math.abs(d.times[best] - s)) best = j; });
        setI(best);
      }} />

      <div className="ev-facts">
        <span>p máx <b>{pct(d.p_max)}</b></span>
        <span>{d.event.alarma ? "con alarma" : "sin alarma"}</span>
        {d.event.truncado && <span title="Se alcanzó la duración máxima">cortado</span>}
        {d.model && <span className="mono">modelo {d.model}</span>}
        {d.source_kind === "file" && <span title="Grabado desde una cámara de archivo (demostración)">archivo</span>}
      </div>

      {pending ? (
        <div className="ev-decide card">
          <label className="ev-reviewer">Revisor
            <input className="input mono" maxLength={6} placeholder="Iniciales" value={reviewer}
              onChange={(e) => onReviewer(e.target.value.toUpperCase())} />
          </label>
          <div className="ev-quality">
            {QUALITY.map((q) => (
              <label key={q.id} className="ev-check" title="Se agrega a todo el clip">
                <input type="checkbox" checked={quality.includes(q.id)}
                  onChange={(e) => setQuality(e.target.checked ? [...quality, q.id] : quality.filter((x) => x !== q.id))} />
                {q.label}
              </label>
            ))}
          </div>
          <div className="ev-actions">
            <button className="btn ev-accept" disabled={busy || proposed.length === 0} onClick={() => review("aceptar")}
              title={proposed.length ? "Hubo pulpeo: se guardan los tramos marcados en rojo (A)" : "El modelo no propuso un tramo: use «Ajustar»"}>
              <Check size={15} /> Pulpeo <kbd>A</kbd>
            </button>
            <button className="btn ev-rejectbtn" disabled={busy} onClick={() => review("rechazar")}
              title="No hubo pulpeo: todo el clip queda con la clase elegida abajo (R)">
              <X size={15} /> Sin pulpeo <kbd>R</kbd>
            </button>
          </div>
          <label className="ev-reject">Sin pulpeo, el clip es
            <select className="input" value={rejectState} onChange={(e) => setRejectState(e.target.value)}>
              {REJECT_STATES.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
            </select>
          </label>
          <span className="hint">
            {proposed.length
              ? "«Pulpeo» guarda los tramos rojos tal como los propuso el modelo. Si los bordes no calzan con lo que se ve, use «Ajustar»."
              : "El modelo no propuso un tramo de pulpeo. Si lo hubo, márquelo con «Ajustar»."}
          </span>
        </div>
      ) : (
        <div className="ev-decide card">
          <div>
            <span className="chip" style={{ "--c": STATUS_INFO[d.status].color } as React.CSSProperties}>{STATUS_INFO[d.status].label}</span>
            {d.revision && <span className="muted"> · revisó {d.revision.revisor} · {new Date(d.revision.fecha_utc).toLocaleString("es-CL")}</span>}
            {!d.revision && <span className="muted"> · etiquetado en la vista Etiquetado</span>}
          </div>
          <button className="btn sm" onClick={reopen}><Undo2 size={14} /> Volver a pendiente</button>
        </div>
      )}

      <div className="ev-more">
        {d.labeling_clip && (
          <button className="btn sm" onClick={() => onAdjust(d.labeling_clip!)}
            title="Abrir el evento en la vista Etiquetado para marcar los bordes cuadro a cuadro">
            <SquarePen size={14} /> Ajustar
          </button>
        )}
        <div className="spacer" style={{ flex: 1 }} />
        <button className="btn sm danger" onClick={() => setConfirmDelete(true)}><Trash2 size={14} /> Eliminar</button>
      </div>

      {confirmDelete && (
        <ConfirmDialog title="Eliminar evento"
          message="Se borrarán el video, sus estampas de tiempo y sus etiquetas. No se puede deshacer."
          confirmLabel="Eliminar" onConfirm={remove} onCancel={() => setConfirmDelete(false)} />
      )}
    </div>
  );
}

/** Probabilidad de pulpeo en el tiempo: umbrales, tramos propuestos, etiquetas y posición. */
function EventCurve({ d, t, proposed, onSeek }: {
  d: EventDetail; t: number; proposed: [number, number, string][]; onSeek: (t: number) => void;
}) {
  const ref = useRef<SVGSVGElement>(null);
  const W = 1000, H = 100, dur = Math.max(d.duration_s, 0.1);
  const x = (s: number) => (s / dur) * W;
  const y = (p: number) => H - p * H;
  const pts = d.curve.filter((c) => c[1] != null).map((c) => `${x(c[0]).toFixed(1)},${y(c[1]!).toFixed(1)}`).join(" ");
  const on = d.event.umbrales.activacion, unc = d.event.umbrales.dudoso;
  const pulpLabels = d.labels.filter((s) => s[2] === "pulpeo");
  return (
    <div className="ev-curve">
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none"
        onClick={(e) => {
          const r = ref.current!.getBoundingClientRect();
          onSeek(((e.clientX - r.left) / r.width) * dur);
        }}>
        {proposed.map((s, k) => <rect key={k} x={x(s[0])} y={0} width={Math.max(2, x(s[1]) - x(s[0]))} height={H} className="ev-prop" />)}
        {on != null && <line x1={0} x2={W} y1={y(on)} y2={y(on)} className="ev-thr" />}
        {unc != null && <line x1={0} x2={W} y1={y(unc)} y2={y(unc)} className="ev-thr unc" />}
        <polyline points={pts} className="ev-p" />
        {d.event.marca_manual_s != null && <line x1={x(d.event.marca_manual_s)} x2={x(d.event.marca_manual_s)} y1={0} y2={H} className="ev-mark" />}
        <line x1={x(t)} x2={x(t)} y1={0} y2={H} className="ev-cursor" />
      </svg>
      {pulpLabels.length > 0 && (
        <div className="ev-labels" title="Etiquetas guardadas: pulpeo">
          {pulpLabels.map((s, k) => <span key={k} style={{ left: `${(s[0] / dur) * 100}%`, width: `${((s[1] - s[0]) / dur) * 100}%` }} />)}
        </div>
      )}
      <div className="ev-legend">
        <span><i className="l-p" /> probabilidad de pulpeo</span>
        <span><i className="l-prop" /> tramo propuesto</span>
        {on != null && <span><i className="l-thr" /> umbral de alarma {pct(on)}</span>}
        {d.event.marca_manual_s != null && <span><i className="l-mark" /> marca manual</span>}
      </div>
    </div>
  );
}
