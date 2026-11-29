// Confirmación para acciones destructivas (p. ej. quitar una cámara).
// Se dibuja en <body> (portal): dentro de un panel con backdrop-filter, un elemento fijo queda
// recortado por el panel.
import { createPortal } from "react-dom";
import { TriangleAlert } from "lucide-react";

interface Props {
  title: string;
  message: string;
  confirmLabel: string;
  onConfirm: () => void;
  onCancel: () => void;
}

export function ConfirmDialog({ title, message, confirmLabel, onConfirm, onCancel }: Props) {
  return createPortal(
    <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && onCancel()}>
      <div className="modal small" role="alertdialog" aria-modal="true">
        <div className="modal-head">
          <TriangleAlert size={20} color="var(--err)" />
          <h3>{title}</h3>
        </div>
        <div className="modal-body" style={{ lineHeight: 1.55, color: "var(--text-2)" }}>{message}</div>
        <div className="modal-foot">
          <div className="spacer" />
          <button className="btn" onClick={onCancel} autoFocus>Cancelar</button>
          <button className="btn danger" onClick={onConfirm}>{confirmLabel}</button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
