"""Configuración por cámara en YAML, validada con Pydantic.

Las referencias ``${VARIABLE}`` se reemplazan por variables de entorno, para no guardar
credenciales en el repositorio.
"""

from __future__ import annotations

import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env(text: str) -> str:
    """Reemplaza ``${VAR}`` por el valor de la variable de entorno (error si no existe)."""

    def repl(m: re.Match[str]) -> str:
        name = m.group(1)
        if name not in os.environ:
            raise KeyError(f"Variable de entorno no definida: {name}")
        return os.environ[name]

    return _ENV_REF.sub(repl, text)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FpsConfig(_Model):
    """Frecuencia de cuadros. El FPS real de las cámaras es variable (2 a 30 FPS)."""

    expected: float | None = Field(
        default=None, gt=0, description="FPS habitual de la cámara; solo de referencia"
    )
    min_valid: float = Field(
        default=2.0, gt=0,
        description="Bajo este FPS medido la fuente se marca como degradada (baja confianza)",
    )
    max_process: float | None = Field(
        default=None, gt=0,
        description="Tope de cuadros analizados por segundo; se decima por tiempo. None = todos "
                    "(recomendado: en espuma real la velocidad se subestima con FPS bajo)",
    )


class TimestampConfig(_Model):
    """Saneamiento de marcas de tiempo; solo aplica a archivos (ver TimestampSanitizer)."""

    mode: Literal["sanitized", "raw", "nominal"] = "sanitized"
    max_gap_ms: float | None = Field(
        default=1000.0, gt=0, description="Salto máximo físicamente aceptable entre cuadros"
    )
    max_gap_factor: float | None = Field(
        default=None, gt=1,
        description="Salto máximo relativo al Δt típico; solo para archivos con PTS defectuosos",
    )
    nominal_fps: float | None = Field(
        default=None, gt=0,
        description="Modo nominal: FPS de la línea de tiempo uniforme (por defecto, el del "
                    "contenedor). Útil cuando los PTS son defectuosos y se conoce el FPS real",
    )


class SourceConfig(_Model):
    type: Literal["file", "rtsp", "mjpeg"]
    uri: str
    fps: FpsConfig = FpsConfig()
    stale_timeout_s: float = Field(
        default=5.0, gt=0,
        description="Sin cuadros durante este tiempo → fuente degradada y reconexión "
                    "(también es el timeout de lectura de las fuentes en vivo)",
    )
    open_timeout_s: float = Field(default=10.0, gt=0, description="Timeout de conexión")
    mjpeg_backend: Literal["http", "opencv"] = Field(
        default="http", description="Solo MJPEG: lector HTTP propio u OpenCV/FFmpeg"
    )
    pacing: Literal["asfast", "realtime"] = Field(
        default="realtime", description="Solo archivos: ritmo de entrega"
    )
    loop: bool = Field(default=False, description="Solo archivos: repetir al terminar")
    timestamps: TimestampConfig = TimestampConfig()

    @model_validator(mode="after")
    def _check_stale(self) -> SourceConfig:
        # Con el FPS mínimo aceptado, el intervalo normal entre cuadros es 1 / min_valid;
        # el watchdog debe esperar bastante más que eso para no reconectar sin motivo.
        min_period = 1.0 / self.fps.min_valid
        if self.stale_timeout_s < 3 * min_period:
            raise ValueError(
                f"stale_timeout_s ({self.stale_timeout_s}) debe ser al menos 3 veces el "
                f"intervalo al FPS mínimo ({min_period:.2f} s)"
            )
        return self


Point = tuple[float, float]


class ScaleReference(_Model):
    """Una medición de escala: línea trazada sobre una medida conocida de un objeto de
    referencia colocado sobre la espuma (p. ej. el largo o el ancho de una placa)."""

    p1: Point
    p2: Point
    length_mm: float = Field(gt=0)
    description: str | None = None

    @property
    def length_px(self) -> float:
        return math.dist(self.p1, self.p2)

    @property
    def mm_per_px(self) -> float:
        return self.length_mm / self.length_px


class OverflowZone(_Model):
    """Zona de rebose adicional de una cámara: una celda cuadrada puede rebosar por
    dos lados a la vez. Cada zona tiene su área de espuma, su labio y su sentido del flujo; la
    escala y los parámetros del análisis son los de la cámara."""

    name: str = Field(default="Zona 2", min_length=1, max_length=40)
    roi_polygon: list[Point] = Field(default_factory=list)
    lip_polyline: list[Point] = Field(default_factory=list)
    lip_reference: bool = False
    flow_angle_deg: float | None = None

    @model_validator(mode="after")
    def _check(self) -> OverflowZone:
        if self.roi_polygon and len(self.roi_polygon) < 3:
            raise ValueError(f"{self.name}: la zona debe tener al menos 3 vértices")
        if self.lip_polyline and len(self.lip_polyline) < 2:
            raise ValueError(f"{self.name}: el labio debe tener al menos 2 vértices")
        if self.flow_angle_deg is not None:
            object.__setattr__(self, "flow_angle_deg", self.flow_angle_deg % 360.0)
        return self


class CalibrationConfig(_Model):
    """Calibración geométrica de una cámara.

    Coordenadas en píxeles de la imagen original (``image_size``). El ángulo del flujo se
    mide en grados desde el eje +x de la imagen, en sentido horario (el eje y crece hacia
    abajo): 0° = hacia la derecha, 90° = hacia abajo.

    La escala se obtiene de dos formas (``scale_method``):
      - ``"reference"``: una o más mediciones (``scale_refs``) sobre un objeto de medidas
        conocidas colocado sobre la espuma; ``mm_per_px`` es su promedio y ``mm_per_px_cv``
        su coeficiente de variación (dispersión entre mediciones).
      - ``"manual"``: ``mm_per_px`` ingresado directamente, cuando la relación ya se conoce.

    ``velocity_polygon`` (opcional) es la zona donde se mide la velocidad de rebose, por
    ejemplo una franja junto al labio. Si está vacía, se usa la ROI.

    ``lip_polyline`` (opcional) es el labio de rebose: una polilínea (celdas circulares,
    cuadradas o irregulares, o un rebose por una esquina). Con ella, la velocidad cuenta solo
    lo que cruza el labio en la dirección del flujo, y se detecta si el labio queda a la vista
    (sin rebose). ``lip_reference`` indica que en la imagen de esta versión de la
    calibración el labio está a la vista, para usarla como referencia de su apariencia.
    """

    version: int = Field(default=0, ge=0)
    updated_at: datetime | None = None
    image_size: tuple[int, int] | None = None
    roi_polygon: list[Point] = Field(default_factory=list)
    velocity_polygon: list[Point] = Field(default_factory=list)  # zona de velocidad (p. ej. labio)
    lip_polyline: list[Point] = Field(default_factory=list)  # labio de rebose
    lip_reference: bool = False  # el labio está a la vista en la imagen de calibración
    zone_name: str = "Zona 1"  # nombre de la zona principal (campos de arriba)
    extra_zones: list[OverflowZone] = Field(default_factory=list)  # zonas 2, 3…
    flow_angle_deg: float | None = None
    scale_method: Literal["reference", "manual"] | None = None
    scale_refs: list[ScaleReference] = Field(default_factory=list)
    mm_per_px: float | None = Field(default=None, gt=0)
    mm_per_px_cv: float | None = None
    scale_note: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _legacy_scale(cls, data):
        # Formato anterior (v0.1): un único campo ``scale`` con una línea de referencia.
        if isinstance(data, dict) and "scale" in data:
            data = dict(data)
            legacy = data.pop("scale")
            if legacy is not None and not data.get("scale_refs"):
                data["scale_refs"] = [legacy]
        return data

    @model_validator(mode="after")
    def _check(self) -> CalibrationConfig:
        if self.roi_polygon and len(self.roi_polygon) < 3:
            raise ValueError("La ROI debe tener al menos 3 vértices")
        if self.velocity_polygon and len(self.velocity_polygon) < 3:
            raise ValueError("La zona de velocidad debe tener al menos 3 vértices")
        if self.lip_polyline and len(self.lip_polyline) < 2:
            raise ValueError("El labio debe tener al menos 2 vértices")
        method = self.scale_method or (
            "reference" if self.scale_refs else "manual" if self.mm_per_px else None
        )
        if method == "reference":
            if not self.scale_refs:
                raise ValueError("El método 'reference' requiere al menos una medición")
            if any(r.length_px < 2 for r in self.scale_refs):
                raise ValueError("Una línea de escala es demasiado corta (< 2 px)")
            ratios = [r.mm_per_px for r in self.scale_refs]
            mean = sum(ratios) / len(ratios)
            if self.mm_per_px is not None and not math.isclose(self.mm_per_px, mean, rel_tol=1e-6):
                raise ValueError(
                    f"mm_per_px ({self.mm_per_px}) no coincide con el promedio de las "
                    f"mediciones ({mean:.6f})"
                )
            cv = None
            if len(ratios) > 1:
                sd = math.sqrt(sum((r - mean) ** 2 for r in ratios) / (len(ratios) - 1))
                cv = sd / mean
            object.__setattr__(self, "mm_per_px", mean)
            object.__setattr__(self, "mm_per_px_cv", cv)
        elif method == "manual":
            if self.mm_per_px is None:
                raise ValueError("El método 'manual' requiere ingresar mm_per_px")
            object.__setattr__(self, "scale_refs", [])
            object.__setattr__(self, "mm_per_px_cv", None)
        object.__setattr__(self, "scale_method", method)
        if self.flow_angle_deg is not None:
            object.__setattr__(self, "flow_angle_deg", self.flow_angle_deg % 360.0)
        return self

    @property
    def velocity_zone(self) -> list[Point]:
        """Polígono donde se mide la velocidad: la zona de velocidad o, si no hay, la ROI."""
        return self.velocity_polygon or self.roi_polygon

    def zone_calibrations(self) -> list[tuple[str, CalibrationConfig]]:
        """Una calibración por zona de rebose: la principal y las adicionales.

        Cada zona adicional hereda la escala y la imagen; su área, labio y flujo son propios.
        Una zona sin dirección del flujo no se puede analizar y se omite."""
        out = [(self.zone_name, self.model_copy(update={"extra_zones": []}))]
        for z in self.extra_zones:
            if z.flow_angle_deg is None:
                continue
            out.append((z.name, self.model_copy(update={
                "roi_polygon": z.roi_polygon, "lip_polyline": z.lip_polyline,
                "lip_reference": z.lip_reference, "flow_angle_deg": z.flow_angle_deg,
                "velocity_polygon": [], "zone_name": z.name, "extra_zones": []})))
        return out

    @property
    def is_complete(self) -> bool:
        return bool(self.roi_polygon) and self.flow_angle_deg is not None and \
            self.mm_per_px is not None


class SegmentationConfig(_Model):
    """Segmentación de burbujas y seguimiento, ajustable por cámara.

    Las cámaras difieren en iluminación, resolución y calidad, y la espuma en su apariencia;
    por eso todos los parámetros se ajustan por cámara, con vista previa en el panel.
    """

    border_polarity: Literal["brillante", "oscuro"] = Field(
        default="brillante",
        description="Apariencia de los bordes entre burbujas: películas brillantes (celdas "
                    "oscuras) o valles oscuros (domos brillantes)",
    )
    proc_width: int = Field(default=640, ge=160, le=1920,
                            description="Ancho de proceso de la zona [px]")
    clahe_clip: float = Field(default=2.0, ge=0, le=10,
                              description="Contraste local (CLAHE); 0 = desactivado")
    blur_sigma: float = Field(default=1.5, ge=0, le=10, description="Suavizado gaussiano [px]")
    border_kernel: int = Field(default=7, ge=3, le=51,
                               description="Tamaño del elemento para detectar bordes [px]")
    border_percentile: float = Field(default=80, ge=50, le=99,
                                     description="Umbral de bordes: percentil del mapa de bordes")
    seed_min_distance: float = Field(default=3.0, ge=0.5, le=50,
                                     description="Distancia mínima de una semilla al borde [px]; "
                                                 "mayor = menos división de burbujas")
    min_diameter_px: float = Field(default=4, ge=0, description="Diámetro mínimo [px originales]")
    max_diameter_px: float = Field(default=400, gt=0, description="Diámetro máximo [px originales]")
    track_mode: Literal["plantilla", "centroide"] = Field(
        default="plantilla",
        description="Seguimiento: 'plantilla' busca la apariencia de cada burbuja en el cuadro "
                    "siguiente (correlación); 'centroide' asocia centroides segmentados")
    track_min_corr: float = Field(default=0.6, ge=0, le=1,
                                  description="Seguimiento por plantilla: correlación mínima")
    track_gate: float = Field(default=0.6, ge=0.1, le=3,
                              description="Seguimiento: distancia máxima a la posición predicha, "
                                          "en diámetros de la burbuja")
    track_max_area_ratio: float = Field(default=2.5, ge=1.1, le=10,
                                        description="Seguimiento: cambio de área máximo")

    @model_validator(mode="after")
    def _check(self) -> SegmentationConfig:
        if self.min_diameter_px >= self.max_diameter_px:
            raise ValueError("El diámetro mínimo debe ser menor que el máximo")
        return self


class LipConfig(_Model):
    """Detección del labio de rebose a la vista."""

    # Tolerancias y largos en px de la imagen original; contraste en niveles de gris.
    band_px: float = Field(default=12, ge=2, le=100,
                           description="Tolerancia a cada lado de la línea dibujada [px]")
    approach_px: float = Field(default=40, ge=0, le=400,
                               description="Un vector cuenta si, prolongado hasta este largo, "
                                           "cruza el labio [px]")
    min_crossing_fraction: float = Field(
        default=0.1, ge=0, le=1,
        description="Fracción mínima de los vectores cercanos al labio que deben cruzarlo; "
                    "si no, el par cuenta como 0 (descarta el ruido de un movimiento lateral)")
    segment_px: float = Field(default=40, ge=8, le=400,
                              description="Largo de cada tramo evaluado [px]")
    min_contrast: float = Field(default=12, ge=0, le=255,
                                description="Contraste mínimo del borde del labio")
    min_alignment: float = Field(default=0.55, ge=0, le=1,
                                 description="Alineación mínima del borde con la línea (0 a 1)")
    position_tol_px: float = Field(default=4, ge=0.5, le=50,
                                   description="Distancia máxima del borde a la línea [px]")
    ref_min_corr: float = Field(default=0.8, ge=0, le=1,
                                description="Parecido mínimo con la referencia (si hay)")
    visible_threshold: float = Field(default=0.8, gt=0, le=1,
                                     description="Fracción a la vista para declararlo visible")
    release_threshold: float = Field(default=0.6, ge=0, lt=1,
                                     description="Fracción bajo la cual deja de estar a la vista "
                                                 "(histéresis)")
    on_delay_s: float = Field(default=2, ge=0, le=60,
                              description="Segundos sobre el umbral antes de declarar el labio "
                                          "a la vista (evita alarmas intermitentes)")
    off_delay_s: float = Field(default=2, ge=0, le=60,
                               description="Segundos bajo el umbral de salida antes de volver "
                                           "a declarar rebose")
    sunk_after_s: float = Field(default=10, gt=0,
                                description="Segundos a la vista para declarar la celda hundida")

    @model_validator(mode="after")
    def _check(self) -> LipConfig:
        if self.release_threshold >= self.visible_threshold:
            raise ValueError("El umbral de salida debe ser menor que el de entrada")
        return self


class AnalysisConfig(_Model):
    """Parámetros del análisis de la cámara."""

    velocity_method: Literal["burbujas", "fase+farneback", "farneback"] = Field(
        default="fase+farneback",
        description="Seguimiento de burbujas segmentadas, o flujo óptico (correlación de fase + "
                    "Farnebäck, o solo Farnebäck)",
    )
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    velocity_window_s: float = Field(
        default=2.0, gt=0, description="Ventana de tiempo de la velocidad"
    )
    velocity_proc_width: int = Field(
        default=480, ge=64, le=1920, description="Ancho de proceso de la ROI para el flujo óptico"
    )
    velocity_reference: Literal["labio", "zona"] = Field(
        default="labio",
        description="'labio': solo cuentan los vectores que cruzan el labio en la dirección del "
                    "flujo (si la cámara tiene labio); 'zona': todos los de la zona de velocidad",
    )
    lip: LipConfig = Field(default_factory=LipConfig)
    min_velocity_fps: float = Field(
        default=25.0, gt=0,
        description="Bajo este FPS de análisis se advierte que la velocidad puede estar "
                    "subestimada",
    )
    velocity_positive_only: bool = Field(
        default=False,
        description="Publicar solo velocidades ≥ 0 en la dirección del flujo: un valor neto "
                    "hacia atrás en la ventana se informa como 0",
    )


class CameraConfig(_Model):
    camera_id: str = Field(pattern=r"^[A-Za-z0-9_\-]+$", max_length=64)
    name: str | None = None
    enabled: bool = True
    source: SourceConfig
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)


def load_camera_config(path: str | Path, *, expand: bool = True) -> CameraConfig:
    """Lee y valida el YAML de una cámara.

    Con ``expand=True`` reemplaza las variables de entorno ``${VAR}`` (para abrir la
    fuente). La API usa ``expand=False``, para editar y guardar el YAML sin escribir nunca
    las credenciales en disco.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if expand:
        # Se expanden los valores ya interpretados (no el texto): así los comentarios del
        # archivo, que pueden mencionar ${VARIABLE}, no se tratan como variables.
        data = _expand_values(data)
    return CameraConfig.model_validate(data)


def _expand_values(obj):
    if isinstance(obj, str):
        return expand_env(obj)
    if isinstance(obj, dict):
        return {k: _expand_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_values(v) for v in obj]
    return obj


class _ConfigDumper(yaml.SafeDumper):
    """Escribe los puntos ``[x, y]`` en una sola línea, para que el YAML sea legible."""


def _represent_list(dumper: yaml.SafeDumper, data: list):
    is_point = len(data) == 2 and all(isinstance(v, int | float) for v in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=is_point)


_ConfigDumper.add_representer(list, _represent_list)


def save_camera_config(cfg: CameraConfig, path: str | Path) -> None:
    """Escribe el YAML de una cámara (sin expandir variables de entorno)."""
    data = cfg.model_dump(mode="json")
    text = yaml.dump(data, Dumper=_ConfigDumper, sort_keys=False, allow_unicode=True)
    header = (
        "# Configuración de cámara (esquema: src/pulpeo/core/config.py).\n"
        "# Las credenciales van como ${VARIABLE} de entorno, nunca escritas aquí.\n"
    )
    Path(path).write_text(header + text, encoding="utf-8")
