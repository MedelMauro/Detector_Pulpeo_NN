// Popup de configuración de una cámara: pestaña "Fuente" (formulario y prueba de conexión)
// y pestaña "Calibración" (ROI, dirección del flujo y escala).
import { useEffect, useState } from "react";
import { Cctv, LoaderCircle, PlugZap, Ruler, Save, ScanLine, X } from "lucide-react";
import { api, ApiError, defaultSource, features } from "../api";
import type { CameraConfig, ProbeResult, SourceKind } from "../api";
import { AnalysisEditor } from "./AnalysisEditor";
import { CalibrationEditor } from "./CalibrationEditor";

export type DialogTab = "source" | "calibration" | "analysis";

interface Props {
  mode: "create" | "edit";
  cameraId?: string;
  initialTab: DialogTab;
  onClose: () => void;
  onSaved: (id: string, message: string) => void;
}

const URI_HINT: Record<SourceKind, string> = {
  rtsp: "rtsp://${CAM_USER}:${CAM_PASS}@10.0.0.21:554/stream1",
  mjpeg: "http://10.0.0.22/video.mjpg",
  file: "data/L9_C1.mp4",
};

const emptyCamera = (): CameraConfig => ({
  camera_id: "", name: "", enabled: true, source: defaultSource("rtsp"),
});

export function CameraDialog({ mode, cameraId, initialTab, onClose, onSaved }: Props) {
  const [tab, setTab] = useState<DialogTab>(mode === "create" ? "source" : initialTab);
  const [cfg, setCfg] = useState<CameraConfig>(emptyCamera);
  const [currentId, setCurrentId] = useState<string | undefined>(cameraId);
  const [loading, setLoading] = useState(mode === "edit");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [probe, setProbe] = useState<ProbeResult | null>(null);

  useEffect(() => {
    if (mode !== "edit" || !cameraId) return;
    api.getCamera(cameraId)
      .then((r) => setCfg(r.config))
      .catch((e) => setError(String(e.message ?? e)))
      .finally(() => setLoading(false));
  }, [mode, cameraId]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const src = cfg.source;
  const setSrc = (patch: Partial<typeof src>) => setCfg({ ...cfg, source: { ...src, ...patch } });
  const setFps = (patch: Partial<typeof src.fps>) => setSrc({ fps: { ...src.fps, ...patch } });
  const setTs = (patch: Partial<typeof src.timestamps>) =>
    setSrc({ timestamps: { ...src.timestamps, ...patch } });
  const isNew = !currentId;
  const idValid = /^[A-Za-z0-9_-]{1,64}$/.test(cfg.camera_id);

  const payload = (): CameraConfig => {
    // La calibración y el análisis se guardan en sus propias pestañas: no se envían aquí.
    const { calibration: _c, analysis: _a, ...rest } = cfg;
    void _c; void _a;
    return { ...rest, name: cfg.name?.trim() || null };
  };

  const save = async () => {
    setBusy(true); setError(null);
    try {
      if (isNew) {
        await api.createCamera(payload());
        setCurrentId(cfg.camera_id);
        onSaved(cfg.camera_id, `Cámara ${cfg.camera_id} creada`);
        setTab("calibration");
      } else {
        await api.updateCamera(currentId!, payload());
        onSaved(currentId!, "Configuración guardada");
      }
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const test = async () => {
    setBusy(true); setProbe(null);
    try {
      setProbe(await api.testCamera({ ...payload(), camera_id: cfg.camera_id || "prueba" }));
    } catch (e) {
      setProbe({ ok: false, error: e instanceof ApiError ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true">
        <div className="modal-head">
          <div className="brand-mark" style={{ width: 36, height: 36 }}><Cctv size={19} /></div>
          <div>
            <h3>{isNew ? "Nueva cámara" : `Cámara ${cfg.name || currentId}`}</h3>
            <div className="sub">{isNew ? "Defina la fuente de video" : `ID ${currentId}`}</div>
          </div>
          <div className="tabs segmented">
            <button className={tab === "source" ? "active" : ""} onClick={() => setTab("source")}>
              <PlugZap size={14} /> Fuente
            </button>
            <button className={tab === "calibration" ? "active" : ""} disabled={isNew}
              title={isNew ? "Guarde la cámara para calibrarla" : undefined}
              onClick={() => setTab("calibration")}>
              <Ruler size={14} /> Calibración
            </button>
            {features.measurement && (
              <button className={tab === "analysis" ? "active" : ""} disabled={isNew}
                title={isNew ? "Guarde la cámara para ajustar el análisis" : undefined}
                onClick={() => setTab("analysis")}>
                <ScanLine size={14} /> Análisis
              </button>
            )}
          </div>
          <button className="btn icon" onClick={onClose} title="Cerrar (Esc)"><X size={17} /></button>
        </div>

        {tab === "calibration" && currentId ? (
          <CalibrationEditor cameraId={currentId} onSaved={(v) => onSaved(currentId, `Calibración guardada (versión ${v})`)} />
        ) : tab === "analysis" && currentId && features.measurement ? (
          <AnalysisEditor cameraId={currentId} onSaved={(m) => onSaved(currentId, m)} />
        ) : (
          <>
            <div className="modal-body">
              {loading ? <LoaderCircle className="spin" /> : (
                <div className="form">
                  <div className="field span-4">
                    <label>Identificador</label>
                    <input className="input mono" value={cfg.camera_id} disabled={!isNew}
                      placeholder="rougher_01" onChange={(e) => setCfg({ ...cfg, camera_id: e.target.value })} />
                    <span className="hint">{isNew && cfg.camera_id && !idValid
                      ? "Solo letras, números, _ y -" : "Único; nombra el archivo YAML"}</span>
                  </div>
                  <div className="field span-5">
                    <label>Nombre visible</label>
                    <input className="input" value={cfg.name ?? ""} placeholder="Celda Rougher 1"
                      onChange={(e) => setCfg({ ...cfg, name: e.target.value })} />
                  </div>
                  <div className="field span-3">
                    <label>Estado</label>
                    <label className="switch" style={{ height: 36 }}>
                      <input type="checkbox" checked={cfg.enabled}
                        onChange={(e) => setCfg({ ...cfg, enabled: e.target.checked })} />
                      <span className="track" /> {cfg.enabled ? "Habilitada" : "Deshabilitada"}
                    </label>
                  </div>

                  <div className="field span-12">
                    <label>Tipo de fuente</label>
                    <div className="segmented" style={{ alignSelf: "flex-start" }}>
                      {(["rtsp", "mjpeg", "file"] as SourceKind[]).map((k) => (
                        <button key={k} className={src.type === k ? "active" : ""}
                          onClick={() => setSrc({ type: k })}>
                          {k === "rtsp" ? "Stream RTSP" : k === "mjpeg" ? "Stream MJPEG (HTTP)" : "Archivo de video"}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="field span-12">
                    <label>{src.type === "file" ? "Ruta del archivo" : "Dirección del stream"}</label>
                    <input className="input mono" value={src.uri} placeholder={URI_HINT[src.type]}
                      onChange={(e) => setSrc({ uri: e.target.value })} />
                    <span className="hint">
                      {src.type === "file"
                        ? "Ruta absoluta o relativa a la carpeta del proyecto. El archivo se reproduce en bucle, como una cámara."
                        : "Escriba las credenciales como ${VARIABLE} de entorno: nunca se guardan en el archivo de configuración."}
                    </span>
                  </div>

                  <div className="section-title fieldset-title">Frecuencia de cuadros (variable, 2 a 30 FPS)</div>
                  <div className="field span-4">
                    <label>FPS esperado</label>
                    <input className="input" type="number" min={1} value={src.fps.expected ?? ""}
                      onChange={(e) => setFps({ expected: e.target.value ? Number(e.target.value) : null })} />
                    <span className="hint">Solo de referencia</span>
                  </div>
                  <div className="field span-4">
                    <label>FPS mínimo válido</label>
                    <input className="input" type="number" min={0.1} step={0.5} value={src.fps.min_valid}
                      onChange={(e) => setFps({ min_valid: Number(e.target.value) })} />
                    <span className="hint">Por debajo, la cámara se marca degradada</span>
                  </div>
                  <div className="field span-4">
                    <label>Tope de análisis (FPS)</label>
                    <input className="input" type="number" min={1} value={src.fps.max_process ?? ""}
                      onChange={(e) => setFps({ max_process: e.target.value ? Number(e.target.value) : null })} />
                    <span className="hint">Vacío = todos (recomendado: con FPS bajo la velocidad se subestima)</span>
                  </div>

                  {src.type === "file" && (<>
                    <div className="section-title fieldset-title">Marcas de tiempo del archivo</div>
                    <div className="field span-8">
                      <label>Línea de tiempo</label>
                      <select className="input" value={src.timestamps.mode}
                        onChange={(e) => setTs({ mode: e.target.value as typeof src.timestamps.mode })}>
                        <option value="sanitized">Del archivo, saneadas (recomendado)</option>
                        <option value="raw">Del archivo, sin corregir</option>
                        <option value="nominal">FPS fijo (ignora las marcas del archivo)</option>
                      </select>
                      <span className="hint">
                        {src.timestamps.mode === "nominal"
                          ? "Solo si las marcas del archivo están dañadas y se conoce el FPS real de la grabación."
                          : "El ritmo de reproducción y la velocidad usan las marcas de tiempo del propio video."}
                      </span>
                    </div>
                    {src.timestamps.mode === "nominal" && (
                      <div className="field span-4">
                        <label>FPS fijo</label>
                        <input className="input" type="number" min={0.1} step={0.01}
                          value={src.timestamps.nominal_fps ?? ""} placeholder="del archivo"
                          onChange={(e) => setTs({ nominal_fps: e.target.value ? Number(e.target.value) : null })} />
                        <span className="hint">Vacío = el FPS declarado por el archivo</span>
                      </div>
                    )}
                  </>)}

                  {src.type !== "file" && (<>
                    <div className="section-title fieldset-title">Conexión</div>
                    <div className="field span-4">
                      <label>Tiempo sin cuadros (s)</label>
                      <input className="input" type="number" min={0.5} step={0.5} value={src.stale_timeout_s}
                        onChange={(e) => setSrc({ stale_timeout_s: Number(e.target.value) })} />
                      <span className="hint">Luego se reconecta. ≥ 3 / FPS mínimo</span>
                    </div>
                    <div className="field span-4">
                      <label>Tiempo de conexión (s)</label>
                      <input className="input" type="number" min={1} value={src.open_timeout_s}
                        onChange={(e) => setSrc({ open_timeout_s: Number(e.target.value) })} />
                    </div>
                    {src.type === "mjpeg" && (
                      <div className="field span-4">
                        <label>Lector MJPEG</label>
                        <select className="input" value={src.mjpeg_backend}
                          onChange={(e) => setSrc({ mjpeg_backend: e.target.value as "http" | "opencv" })}>
                          <option value="http">Propio (recomendado)</option>
                          <option value="opencv">OpenCV / FFmpeg</option>
                        </select>
                      </div>
                    )}
                  </>)}

                  {probe && (
                    <div className={`span-12 alert ${probe.ok ? "ok" : ""}`}>
                      {probe.ok
                        ? `Conexión correcta: ${probe.width} × ${probe.height}${probe.codec ? `, ${probe.codec}` : ""}${probe.nominal_fps ? `, ${probe.nominal_fps.toFixed(2)} FPS declarados` : ""}, primer cuadro en ${probe.seconds?.toFixed(1)} s.${
                          src.type === "file" && src.timestamps.mode === "nominal" && src.timestamps.nominal_fps && probe.nominal_fps
                            && Math.abs(src.timestamps.nominal_fps - probe.nominal_fps) > 0.5
                            ? ` Atención: la línea de tiempo está fijada en ${src.timestamps.nominal_fps} FPS, distinto del archivo.` : ""}`
                        : `No se pudo conectar: ${probe.error}`}
                    </div>
                  )}
                  {error && <div className="span-12 alert">{error}</div>}
                </div>
              )}
            </div>
            <div className="modal-foot">
              <button className="btn" onClick={test} disabled={busy || !src.uri}>
                {busy ? <LoaderCircle size={15} className="spin" /> : <PlugZap size={15} />} Probar conexión
              </button>
              <div className="spacer" />
              <button className="btn" onClick={onClose}>Cancelar</button>
              <button className="btn primary" onClick={save} disabled={busy || !src.uri || (isNew && !idValid)}>
                <Save size={15} /> {isNew ? "Guardar y calibrar" : "Guardar"}
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
