"""Clases del conjunto de datos y de los modelos.

Hay dos familias de etiquetas, que se anotan por separado porque pueden coexistir:

- Estado de la celda (mutuamente excluyentes; modelo de pulpeo, OE3): en cada instante
  la celda está en exactamente uno de estos estados.
- Condición de la imagen (pueden superponerse entre sí y con el estado; OE4): cámara
  sucia y costrones en el labio.

``incierto`` marca tramos que el etiquetador no pudo decidir (transiciones, imagen dudosa):
se excluyen del entrenamiento y de la evaluación, pero se cuentan para informarlos.
"""

from __future__ import annotations

STATE_CLASSES: tuple[str, ...] = ("rebose_normal", "pulpeo", "celda_hundida", "celda_vacia")
QUALITY_CLASSES: tuple[str, ...] = ("camara_sucia", "costrones")
UNCERTAIN = "incierto"
ALL_CLASSES: tuple[str, ...] = (*STATE_CLASSES, *QUALITY_CLASSES, UNCERTAIN)

DESCRIPTIONS: dict[str, str] = {
    "rebose_normal": "Espuma estable que rebosa por el labio de forma continua.",
    "pulpeo": "Pulpa (líquida, sin estructura de burbujas) rebosa por el labio.",
    "celda_hundida": "La espuma no alcanza el labio: no hay rebose.",
    "celda_vacia": "No hay espuma visible en la celda.",
    "camara_sucia": "Lente o visor con suciedad que impide ver la espuma con claridad.",
    "costrones": "Material endurecido adherido al labio.",
    "incierto": "Tramo dudoso; se excluye del entrenamiento y de la evaluación.",
}


def family(label: str) -> str:
    """``estado``, ``calidad`` o ``incierto``; ``ValueError`` si la clase no existe."""
    if label in STATE_CLASSES:
        return "estado"
    if label in QUALITY_CLASSES:
        return "calidad"
    if label == UNCERTAIN:
        return "incierto"
    raise ValueError(f"Clase desconocida: {label!r} (válidas: {', '.join(ALL_CLASSES)})")
