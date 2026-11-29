// Panel lateral: lista de cámaras con estado (LED), tipo de fuente, dirección y FPS.
import { Plus, Settings2, Trash2 } from "lucide-react";
import type { CameraStatus } from "../api";
import { fmt, KindIcon, KIND_LABEL, ledOf, shortSource, velocityLabel } from "../ui";

interface Props {
  cameras: CameraStatus[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onAdd: () => void;
  onConfigure: (id: string) => void;
  onDelete: (id: string) => void;
  version: string;
}

export function Sidebar({ cameras, selectedId, onSelect, onAdd, onConfigure, onDelete, version }: Props) {
  const online = cameras.filter((c) => ledOf(c) === "ok").length;
  return (
    <aside className="sidebar glass">
      <div className="panel-head">
        <div className="panel-title">
          Cámaras<span className="count">{cameras.length}</span>
        </div>
        <button className="btn primary sm" onClick={onAdd} title="Agregar cámara">
          <Plus size={15} /> Agregar
        </button>
      </div>

      <div className="cam-list">
        {cameras.length === 0 && (
          <div className="empty">
            No hay cámaras configuradas.<br />Use <b>Agregar</b> para conectar un stream RTSP o
            MJPEG, o un archivo de video.
          </div>
        )}
        {cameras.map((c) => (
          <div
            key={c.camera_id}
            className={`cam-item${c.camera_id === selectedId ? " selected" : ""}`}
            onClick={() => onSelect(c.camera_id)}
            onDoubleClick={() => onConfigure(c.camera_id)}
          >
            <div className="cam-icon" title={KIND_LABEL[c.kind]}>
              <KindIcon kind={c.kind} />
              <span className={`led ${ledOf(c)}`} />
            </div>
            <div style={{ minWidth: 0 }}>
              <div className="cam-name">{c.name}</div>
              <div className="cam-meta">
                <span className="mono" title={c.uri}>{shortSource(c)}</span>
                {c.enabled && <span>· {fmt.fps(c.fps)} FPS</span>}
                {velocityLabel(c) && <span className="cam-vel">· {velocityLabel(c)}</span>}
                {c.detection?.alarm && <span className="cam-pulp">· PULPEO</span>}
              </div>
            </div>
            <div className="cam-actions">
              <button className="btn icon sm" title="Configurar y calibrar"
                onClick={(e) => { e.stopPropagation(); onConfigure(c.camera_id); }}>
                <Settings2 size={15} />
              </button>
              <button className="btn icon sm danger" title="Quitar cámara"
                onClick={(e) => { e.stopPropagation(); onDelete(c.camera_id); }}>
                <Trash2 size={15} />
              </button>
            </div>
          </div>
        ))}
      </div>

      <div className="sidebar-foot">
        <span>{online} de {cameras.length} en línea</span>
        <span>v{version}</span>
      </div>
    </aside>
  );
}
