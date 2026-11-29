// Panel principal: barra superior, lista de cámaras, grilla de video y detalles.
import { useCallback, useEffect, useState } from "react";
import { Activity, CircleCheck, Frame, Inbox, LayoutGrid, Minimize2, Monitor, Moon, ScanLine, Sun, Tags, Waves, Wifi, WifiOff, Wind, X } from "lucide-react";
import { api, features } from "./api";
import type { CameraStatus, PanelConfig } from "./api";
import { live } from "./live";
import { Sidebar } from "./components/Sidebar";
import { VideoGrid } from "./components/VideoGrid";
import type { GridMode } from "./components/VideoGrid";
import { CameraDialog } from "./components/CameraDialog";
import type { DialogTab } from "./components/CameraDialog";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { TrendPanel } from "./components/TrendPanel";
import { LabelingView } from "./components/LabelingView";
import { EventsPanel } from "./components/EventsPanel";
import { EventsConfigDialog } from "./components/EventsConfigDialog";
import { AlarmBorderDialog } from "./components/AlarmBorderDialog";
import { eventsApi } from "./events";
import type { EventsSummary } from "./events";

type Theme = "dark" | "light";

// Preferencias por usuario del navegador (no críticas: si falla el almacenamiento, se ignoran).
function pref<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem(`pulpeo.${key}`);
    return v === null ? fallback : (JSON.parse(v) as T);
  } catch {
    return fallback;
  }
}
function savePref(key: string, value: unknown) {
  try { localStorage.setItem(`pulpeo.${key}`, JSON.stringify(value)); } catch { /* sin almacenamiento */ }
}

const GRID_OPTIONS: GridMode[] = ["auto", 1, 2, 3, 4, 5];
// Medición de velocidad: se oculta si está desactivada en config/app.yaml.
// Se lee una vez: main.tsx carga las funcionalidades antes de dibujar.
const MEASUREMENT = features.measurement;
const LABELING = features.labeling;
// Registro de eventos de pulpeo: existe si la detección está activa.
const EVENTS = features.detection;
const DETECTION = features.detection;
type View = "monitoreo" | "etiquetado";

export default function App() {
  const [cameras, setCameras] = useState<CameraStatus[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(() => new URLSearchParams(location.search).get("camera"));
  // El tema inicial ya lo aplicó main.tsx antes del primer dibujo.
  const [theme, setTheme] = useState<Theme>(
    () => (document.documentElement.dataset.theme === "light" ? "light" : "dark"));
  const [gridMode, setGridMode] = useState<GridMode>(() => {
    const q = new URLSearchParams(location.search).get("grid"); // enlace directo (?grid=1)
    if (q === "auto") return "auto";
    if (q && GRID_OPTIONS.includes(Number(q) as GridMode)) return Number(q) as GridMode;
    return pref<GridMode>("grid", "auto");
  });
  const [overlay, setOverlay] = useState<boolean>(() => {
    const q = new URLSearchParams(location.search).get("vectors"); // enlace directo (?vectors=1)
    return q !== null ? q === "1" : pref("vectors", false);
  });
  const [focusId, setFocusId] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const [dialog, setDialog] = useState<{ mode: "create" | "edit"; id?: string; tab: DialogTab } | null>(() => {
    // Enlace directo: ?camera=<id>&open=config|calibration (también ?theme=dark|light).
    const q = new URLSearchParams(location.search), id = q.get("camera"), open = q.get("open");
    const tab = open === "calibration" || open === "analysis" ? open : "source";
    return id && open ? { mode: "edit", id, tab } : null;
  });
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [version, setVersion] = useState("");
  // Vista: monitoreo en vivo o etiquetado de clips grabados (?view=etiquetado).
  const [view, setView] = useState<View>(() =>
    LABELING && new URLSearchParams(location.search).get("view") === "etiquetado" ? "etiquetado" : "monitoreo");
  useEffect(() => {
    const url = new URL(location.href);
    if (view === "etiquetado") url.searchParams.set("view", view); else { url.searchParams.delete("view"); url.searchParams.delete("clip"); }
    history.replaceState(null, "", url);
  }, [view]);

  useEffect(() => { document.documentElement.dataset.theme = theme; savePref("theme", theme); }, [theme]);
  useEffect(() => savePref("grid", gridMode), [gridMode]);
  useEffect(() => { savePref("vectors", overlay); live.setOverlay(MEASUREMENT && overlay); }, [overlay]);
  const [segmentation, setSegmentation] = useState<boolean>(() => {
    const q = new URLSearchParams(location.search).get("segmentation"); // ?segmentation=1
    return q !== null ? q === "1" : pref("segmentation", false);
  });
  useEffect(() => {
    savePref("segmentation", segmentation);
    live.setSegmentation(MEASUREMENT && segmentation);
  }, [segmentation]);
  const [showTrend, setShowTrend] = useState<boolean>(() => {
    const q = new URLSearchParams(location.search).get("trend"); // ?trend=1
    return q !== null ? q === "1" : pref("trend", true);
  });
  useEffect(() => savePref("trend", showTrend), [showTrend]);
  // Borde de alarma de las celdas (config/panel.yaml, común a todas las pantallas).
  // Se relee cada 30 s para tomar los cambios hechos desde otra pantalla.
  const [panelCfg, setPanelCfg] = useState<PanelConfig | null>(null);
  const [borderDialog, setBorderDialog] = useState(false);
  useEffect(() => {
    if (!DETECTION) return;
    const load = () => api.panelConfig().then(setPanelCfg).catch(() => undefined);
    load();
    const t = window.setInterval(load, 30000);
    return () => window.clearInterval(t);
  }, []);

  // Panel lateral de eventos y resumen (pendientes, espacio usado), consultado cada 5 s.
  const [showEvents, setShowEvents] = useState<boolean>(() =>
    EVENTS && (new URLSearchParams(location.search).get("events") === "1" || pref("events", false)));
  useEffect(() => savePref("events", showEvents), [showEvents]);
  const [eventsConfig, setEventsConfig] = useState(false);
  const [summary, setSummary] = useState<EventsSummary | null>(null);
  const loadSummary = useCallback(() => {
    if (EVENTS) eventsApi.summary().then(setSummary).catch(() => undefined);
  }, []);
  useEffect(() => {
    loadSummary();
    const t = window.setInterval(loadSummary, 5000);
    return () => window.clearInterval(t);
  }, [loadSummary]);
  const openInLabeling = (clip: string) => {
    const url = new URL(location.href);
    url.searchParams.set("clip", clip);
    history.replaceState(null, "", url);
    setView("etiquetado");
  };

  const refresh = useCallback(() => api.listCameras().then(setCameras).catch(() => undefined), []);

  useEffect(() => {
    refresh();
    fetch("/api/health").then((r) => r.json()).then((h) => setVersion(h.version)).catch(() => undefined);
    live.start();
    const offStatus = live.onStatus(setCameras);
    const offConn = live.onConnection(setConnected);
    return () => { offStatus(); offConn(); };
  }, [refresh]);

  // Mantiene una selección válida.
  useEffect(() => {
    if (cameras.length && !cameras.some((c) => c.camera_id === selectedId)) setSelectedId(cameras[0].camera_id);
    if (focusId && !cameras.some((c) => c.camera_id === focusId)) setFocusId(null);
  }, [cameras, selectedId, focusId]);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 3500);
    return () => window.clearTimeout(t);
  }, [toast]);

  const doDelete = async (id: string) => {
    setConfirmDelete(null);
    try {
      await api.deleteCamera(id);
      setToast(`Cámara ${id} quitada (su configuración quedó archivada)`);
      refresh();
    } catch (e) {
      setToast(`No se pudo quitar: ${String(e)}`);
    }
  };

  const deleting = cameras.find((c) => c.camera_id === confirmDelete);

  return (
    <div className={`app${EVENTS && showEvents && view === "monitoreo" ? " with-events" : ""}`}>
      <header className="topbar glass">
        <div className="brand">
          <div className="brand-mark"><Waves size={19} strokeWidth={2.2} /></div>
          <div>
            <div className="brand-title">PULPEO</div>
            <div className="brand-sub">Monitoreo visual de flotación</div>
          </div>
        </div>

        {LABELING && (
          <div className="segmented" title="Vista">
            <button className={view === "monitoreo" ? "active" : ""} onClick={() => setView("monitoreo")}>
              <Monitor size={14} /> Monitoreo
            </button>
            <button className={view === "etiquetado" ? "active" : ""} onClick={() => setView("etiquetado")}>
              <Tags size={14} /> Etiquetado
            </button>
          </div>
        )}

        {view === "monitoreo" && <div className="segmented" title="Columnas de la grilla">
          {GRID_OPTIONS.map((m) => (
            <button key={m} className={gridMode === m && !focusId ? "active" : ""}
              onClick={() => { setGridMode(m); setFocusId(null); }}>
              {m === "auto" ? <><LayoutGrid size={14} /> Auto</> : `${m}`}
            </button>
          ))}
        </div>}
        {view === "monitoreo" && focusId && (
          <button className="btn sm" onClick={() => setFocusId(null)}>
            <Minimize2 size={14} /> Volver a la grilla
          </button>
        )}

        {MEASUREMENT && view === "monitoreo" && (<>
          <button className={`btn sm${segmentation ? " primary" : ""}`} onClick={() => setSegmentation(!segmentation)}
            title="Mostrar sobre el video los contornos de las burbujas segmentadas en la ROI base">
            <ScanLine size={14} /> Segmentación
          </button>
          <button className={`btn sm${overlay ? " primary" : ""}`} onClick={() => setOverlay(!overlay)}
            title="Mostrar sobre el video las flechas del campo de velocidad y la zona de medición">
            <Wind size={14} /> Vectores
          </button>
          <button className={`btn sm${showTrend ? " primary" : ""}`} onClick={() => setShowTrend(!showTrend)}
            title="Tendencia de la velocidad de todas las cámaras y alarmas del labio (últimos 3 min)">
            <Activity size={14} /> Tendencia
          </button>
        </>)}

        {DETECTION && view === "monitoreo" && (<>
          <button className={`btn sm${panelCfg?.alarm_border.enabled ? " primary" : ""}`} onClick={() => setBorderDialog(true)}
            disabled={!panelCfg}
            title={panelCfg ? `Borde rojo de la celda con pulpeo: ${panelCfg.alarm_border.enabled
              ? `desde ${panelCfg.alarm_border.threshold_pct} %, permanece ${panelCfg.alarm_border.hold_s} s` : "desactivado"}. Clic para configurarlo`
              : "Borde de alarma"}>
            <Frame size={14} /> Borde de alarma
          </button>
        </>)}

        <div className="spacer" />

        {EVENTS && view === "monitoreo" && (
          <button className={`btn sm${showEvents ? " primary" : ""}`} onClick={() => setShowEvents(!showEvents)}
            title="Eventos de pulpeo guardados, para revisarlos y reentrenar el modelo">
            <Inbox size={14} /> Eventos
            {summary && summary.counts.pendiente > 0 && <span className="ev-badge">{summary.counts.pendiente}</span>}
            {summary?.warning && <span className="ev-badge warn" title={summary.warning}>!</span>}
          </button>
        )}

        <span className="conn" title="Canal en vivo con el servidor">
          {connected ? <Wifi size={14} color="var(--ok)" /> : <WifiOff size={14} color="var(--err)" />}
          {connected ? "En línea" : "Sin conexión con el servidor"}
        </span>
        <button className="btn icon" title={theme === "dark" ? "Tema claro" : "Tema oscuro"}
          onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
          {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
        </button>
      </header>

      {view === "etiquetado" ? <LabelingView onToast={setToast} /> : <>
      <Sidebar
        cameras={cameras}
        selectedId={selectedId}
        onSelect={setSelectedId}
        onAdd={() => setDialog({ mode: "create", tab: "source" })}
        onConfigure={(id) => setDialog({ mode: "edit", id, tab: "source" })}
        onDelete={setConfirmDelete}
        version={version}
      />

      <main className="main glass">
        {cameras.length === 0 ? (
          <div className="empty" style={{ margin: "auto", maxWidth: 420 }}>
            Agregue una cámara desde el panel lateral para comenzar.
          </div>
        ) : (
          <VideoGrid
            cameras={cameras}
            mode={gridMode}
            overlay={MEASUREMENT && overlay}
            segmentation={MEASUREMENT && segmentation}
            alarmBorder={DETECTION ? panelCfg?.alarm_border ?? null : null}
            focusId={focusId}
            selectedId={selectedId}
            onSelect={setSelectedId}
            onToggleFocus={(id) => setFocusId(focusId === id ? null : id)}
          />
        )}
        {MEASUREMENT && showTrend && cameras.length > 0 && (
          <TrendPanel cameraIds={cameras.map((c) => c.camera_id)} selectedId={selectedId}
            onSelect={setSelectedId} />
        )}
      </main>
      {EVENTS && showEvents && (
        <EventsPanel summary={summary} onChanged={loadSummary} onClose={() => setShowEvents(false)}
          onConfigure={() => setEventsConfig(true)} onToast={setToast} onAdjust={openInLabeling} />
      )}
      </>}

      {borderDialog && panelCfg && (
        <AlarmBorderDialog config={panelCfg} onClose={() => setBorderDialog(false)}
          onSaved={(cfg, m) => { setPanelCfg(cfg); setToast(m); }} />
      )}

      {eventsConfig && (
        <EventsConfigDialog summary={summary} onClose={() => setEventsConfig(false)}
          onSaved={(m) => { setToast(m); loadSummary(); }} />
      )}

      {dialog && (
        <CameraDialog
          mode={dialog.mode}
          cameraId={dialog.id}
          initialTab={dialog.tab}
          onClose={() => setDialog(null)}
          onSaved={(id, message) => { setToast(message); setSelectedId(id); refresh(); }}
        />
      )}

      {deleting && (
        <ConfirmDialog
          title="Quitar cámara"
          message={`Se detendrá la cámara "${deleting.name}" y su configuración se moverá a config/cameras/_eliminadas/, desde donde puede recuperarse.`}
          confirmLabel="Quitar"
          onConfirm={() => doDelete(deleting.camera_id)}
          onCancel={() => setConfirmDelete(null)}
        />
      )}

      {toast && (
        <div className="toast">
          <CircleCheck size={18} color="var(--ok)" />
          <span style={{ flex: 1 }}>{toast}</span>
          <button className="btn icon sm" onClick={() => setToast(null)}><X size={14} /></button>
        </div>
      )}
    </div>
  );
}
