// Configuración del registro de eventos (config/eventos.yaml). Se aplica en caliente.
import { useEffect, useState } from "react";
import { HardDrive, LoaderCircle, Save, Settings2, X } from "lucide-react";
import { eventsApi, fmtBytes } from "../events";
import type { EventsConfig, EventsSummary } from "../events";

interface Props {
  summary: EventsSummary | null;
  onClose: () => void;
  onSaved: (message: string) => void;
}

function Num({ label, hint, value, onChange, min, max, step = 1, unit, span = 4 }: {
  label: string; hint?: string; value: number; onChange: (v: number) => void;
  min: number; max: number; step?: number; unit?: string; span?: number;
}) {
  return (
    <div className={`field span-${span}`}>
      <label>{label}{unit ? ` [${unit}]` : ""}</label>
      <input className="input" type="number" value={value} min={min} max={max} step={step}
        onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))} />
      {hint && <span className="hint">{hint}</span>}
    </div>
  );
}

function Switch({ checked, onChange, children }: { checked: boolean; onChange: (v: boolean) => void; children: React.ReactNode }) {
  return (
    <label className="switch">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="track" /> {children}
    </label>
  );
}

export function EventsConfigDialog({ summary, onClose, onSaved }: Props) {
  const [cfg, setCfg] = useState<EventsConfig | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    eventsApi.config().then(setCfg).catch((e) => setError(String(e)));
  }, []);
  useEffect(() => {
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [onClose]);

  const set = <K extends keyof EventsConfig>(k: K, v: EventsConfig[K]) => cfg && setCfg({ ...cfg, [k]: v });

  const save = async () => {
    if (!cfg) return;
    setSaving(true); setError(null);
    try {
      await eventsApi.saveConfig(cfg);
      onSaved("Configuración de eventos guardada (aplicada sin reiniciar)");
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  const used = summary?.size_bytes ?? 0;
  const maxBytes = cfg ? cfg.max_size_gb * 1024 ** 3 : summary?.max_bytes ?? 1;
  const frac = Math.min(1, used / Math.max(maxBytes, 1));

  return (
    <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal ev-config" role="dialog" aria-modal="true">
        <div className="modal-head">
          <Settings2 size={20} color="var(--accent)" />
          <div>
            <h3>Configuración de eventos</h3>
            <div className="sub">Qué se guarda al detectar un pulpeo, y cuánto espacio puede ocupar</div>
          </div>
          <div className="spacer" style={{ flex: 1 }} />
          <button className="btn icon sm" onClick={onClose} title="Cerrar"><X size={16} /></button>
        </div>
        <div className="modal-body">
          {!cfg ? (
            error ? <div className="alert">{error}</div> : <LoaderCircle className="spin" size={20} />
          ) : (
            <div className="form">
              <div className="field span-12">
                <Switch checked={cfg.enabled} onChange={(v) => set("enabled", v)}>
                  <b>Guardar eventos</b>
                  <span className="muted">— video, estampas de tiempo y etiquetas propuestas, en <span className="mono">{cfg.dir}</span></span>
                </Switch>
              </div>

              <div className="section-title fieldset-title">Qué se guarda</div>
              <Num label="Antes del pulpeo" unit="s" value={cfg.pre_s} min={0} max={30} step={0.5}
                onChange={(v) => set("pre_s", v)} hint="Desde el búfer en memoria" />
              <Num label="Después del pulpeo" unit="s" value={cfg.post_s} min={0} max={30} step={0.5}
                onChange={(v) => set("post_s", v)} hint="Tras la última muestra sobre el umbral" />
              <Num label="Duración máxima" unit="s" value={cfg.max_event_s} min={10} max={300} step={5}
                onChange={(v) => set("max_event_s", v)} hint="Un pulpeo más largo se divide" />
              <Num label="Cuadros por segundo" unit="FPS" value={cfg.fps_max} min={0} max={60}
                onChange={(v) => set("fps_max", v)} hint="Tope; 0 = todos. El modelo usa 5 FPS" />
              <Num label="Calidad JPEG" value={cfg.jpeg_quality} min={50} max={100}
                onChange={(v) => set("jpeg_quality", v)} hint="Solo si la cámara no entrega JPEG (RTSP)" />
              <Num label="«Marcar pulpeo» guarda" unit="s previos" value={cfg.manual_s} min={1} max={30}
                onChange={(v) => set("manual_s", v)} hint="Botón de cada cámara, para los pulpeos no detectados" />
              <div className="field span-8">
                <Switch checked={cfg.save_uncertain} onChange={(v) => set("save_uncertain", v)}>
                  Guardar también los casos dudosos (probabilidad alta sin alarma)
                </Switch>
                <span className="hint">Son los más útiles para mejorar el modelo: ayudan a separar pulpeo de lo que se le parece.</span>
              </div>
              <Num label="Umbral de caso dudoso" value={cfg.uncertain_threshold} min={0.05} max={0.95} step={0.05}
                onChange={(v) => set("uncertain_threshold", v)} />
              <div className="field span-12">
                <Switch checked={cfg.include_file_sources} onChange={(v) => set("include_file_sources", v)}>
                  Guardar eventos también de cámaras de archivo (videos grabados)
                </Switch>
                <span className="hint">Solo en la primera pasada de cada video: cuando se repite no se duplican. Si el video ya está etiquetado en el conjunto de datos, sus eventos lo repetirían.</span>
              </div>

              <div className="section-title fieldset-title">Espacio en disco</div>
              <div className="field span-12">
                <div className="ev-usage">
                  <HardDrive size={15} />
                  <div className="ev-bar"><div style={{ width: `${frac * 100}%` }} className={frac > 0.9 ? "hot" : ""} /></div>
                  <span className="mono">{fmtBytes(used)} de {cfg.max_size_gb} GB</span>
                </div>
              </div>
              <Num label="Tamaño máximo de la carpeta" unit="GB" value={cfg.max_size_gb} min={0.1} max={10000} step={0.5}
                onChange={(v) => set("max_size_gb", v)} hint="A 640×480 y 5 FPS, un evento de ~10 s pesa ~4 MB (0,4 MB/s)" />
              <div className="field span-8">
                <label>Al llegar al máximo</label>
                <div className="segmented" style={{ alignSelf: "flex-start" }}>
                  <button className={cfg.when_full === "sobrescribir" ? "active" : ""} onClick={() => set("when_full", "sobrescribir")}>
                    Sobrescribir los más antiguos
                  </button>
                  <button className={cfg.when_full === "detener" ? "active" : ""} onClick={() => set("when_full", "detener")}>
                    Detener el guardado
                  </button>
                </div>
                <span className="hint">
                  {cfg.when_full === "sobrescribir"
                    ? "Se borran los eventos más antiguos para dejar espacio al nuevo."
                    : "Los eventos nuevos se descartan hasta que se libere espacio; el panel avisa."}
                </span>
              </div>
              <div className="field span-12">
                <Switch checked={cfg.protect_validated} onChange={(v) => set("protect_validated", v)}>
                  No borrar los eventos ya revisados
                </Switch>
                <span className="hint">Los revisados son datos de entrenamiento. Si solo quedan revisados y la carpeta está llena, se deja de guardar.</span>
              </div>
            </div>
          )}
          {cfg && error && <div className="alert" style={{ marginTop: 14 }}>{error}</div>}
        </div>
        <div className="modal-foot">
          <div className="spacer" />
          <button className="btn" onClick={onClose}>Cancelar</button>
          <button className="btn primary" onClick={save} disabled={!cfg || saving}>
            {saving ? <LoaderCircle className="spin" size={15} /> : <Save size={15} />} Guardar
          </button>
        </div>
      </div>
    </div>
  );
}
