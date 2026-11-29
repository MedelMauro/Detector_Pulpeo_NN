// Configuración del borde rojo de alarma de las celdas de video (config/panel.yaml).
// Es común a todas las pantallas: se guarda en el servidor y se aplica sin reiniciar.
import { useState } from "react";
import { Frame, X } from "lucide-react";
import { api } from "../api";
import type { PanelConfig } from "../api";

interface Props {
  config: PanelConfig;
  onClose: () => void;
  onSaved: (cfg: PanelConfig, message: string) => void;
}

export function AlarmBorderDialog({ config, onClose, onSaved }: Props) {
  const [b, setB] = useState(config.alarm_border);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const valid = b.threshold_pct >= 1 && b.threshold_pct <= 100 && b.hold_s >= 0 && b.hold_s <= 600;

  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      const cfg = await api.savePanelConfig({ ...config, alarm_border: b });
      onSaved(cfg, "Borde de alarma guardado (todas las pantallas)");
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };

  return (
    <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal small" role="dialog" aria-modal="true">
        <div className="modal-head">
          <Frame size={20} color="#ef4444" />
          <h3 style={{ flex: 1 }}>Borde de alarma</h3>
          <button className="btn icon sm" onClick={onClose} title="Cerrar"><X size={15} /></button>
        </div>
        <div className="modal-body ab-form">
          <label className="ab-switch">
            <input type="checkbox" checked={b.enabled} onChange={(e) => setB({ ...b, enabled: e.target.checked })} />
            Marcar en rojo la celda del video cuando hay pulpeo
          </label>
          <label className="ab-field">
            <span>Aparece desde una probabilidad de pulpeo de</span>
            <span className="ab-input">
              <input className="input mono" type="number" min={1} max={100} step={1} value={b.threshold_pct}
                disabled={!b.enabled} onChange={(e) => setB({ ...b, threshold_pct: Math.round(Number(e.target.value)) })} />
              <span>%</span>
            </span>
          </label>
          <span className="hint">Se compara con el porcentaje que muestra el panel junto al nombre de la cámara: con 100 %, solo los casos en que el modelo está prácticamente seguro (probabilidad ≥ 99,5 %).</span>
          <label className="ab-field">
            <span>Permanece después de la última vez que lo alcanzó</span>
            <span className="ab-input">
              <input className="input mono" type="number" min={0} max={600} step={1} value={b.hold_s}
                disabled={!b.enabled} onChange={(e) => setB({ ...b, hold_s: Number(e.target.value) })} />
              <span>s</span>
            </span>
          </label>
          <span className="hint">Con 0 s, el borde dura solo mientras la probabilidad está sobre el umbral. El estado de las cámaras llega cada 1 s, así que el borde puede durar hasta 1 s más. Es independiente de la alarma de la detección y de su retardo de apagado.</span>
          {error && <div className="alert">{error}</div>}
        </div>
        <div className="modal-foot">
          <span className="muted" style={{ fontSize: 12 }}>config/panel.yaml · se aplica sin reiniciar</span>
          <div className="spacer" />
          <button className="btn" onClick={onClose}>Cancelar</button>
          <button className="btn primary" disabled={!valid || busy} onClick={save}>Guardar</button>
        </div>
      </div>
    </div>
  );
}
