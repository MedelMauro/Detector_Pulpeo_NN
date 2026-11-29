import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { loadFeatures } from "./api";
import "./styles.css";

// El tema se aplica antes del primer dibujo, para evitar un destello del tema por defecto.
// Prioridad: ?theme= en la URL, la preferencia guardada y, por último, la del sistema.
function initialTheme(): "dark" | "light" {
  const q = new URLSearchParams(location.search).get("theme");
  if (q === "dark" || q === "light") return q;
  try {
    const saved = JSON.parse(localStorage.getItem("pulpeo.theme") ?? "null");
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    /* sin almacenamiento disponible */
  }
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}
document.documentElement.dataset.theme = initialTheme();

// Las funcionalidades activas se conocen antes de cargar la aplicación: varios
// módulos las leen al importarse, así que App se importa recién después (import dinámico).
loadFeatures().finally(async () => {
  const { default: App } = await import("./App");
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
});
