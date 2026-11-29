# Detección de pulpeo en celdas de flotación

Proyecto de título de Ingeniería Civil Informática, Universidad Andrés Bello.

- **Autor:** Mauricio Andrés Medel Moya
- **Profesor guía:** Gustavo Jorge Ulloa Poblete

La aplicación lee el video de las cámaras de las celdas de flotación y detecta el pulpeo, es decir, la descarga de pulpa por el labio de rebose en vez de espuma. Avisa al operador con una alarma en un panel web. La detección combina dos etapas:

1. una red convolucional preentrenada (YOLO11 nano de clasificación), ajustada con imágenes de la planta;
2. un modelo temporal que analiza los últimos 4 segundos.

El entrenamiento se hace con PyTorch en un equipo con GPU. En operación, el modelo corre con OpenVINO en la CPU.

## Contenido

| Carpeta | Contenido |
|---------|-----------|
| `src/pulpeo/ingestion` | Lectura de cámaras RTSP y MJPEG y de archivos de video, con un hilo por cámara, reconexión y corrección de marcas de tiempo (las cámaras entregan entre 2 y 30 FPS) |
| `src/pulpeo/pipeline` | Gestor de cámaras: une la lectura, el análisis y la detección de cada cámara |
| `src/pulpeo/detection` | Inferencia: recorte de la ROI, red por cuadro, modelo temporal, calibración y alarma con histéresis |
| `src/pulpeo/dataset` | Etiquetas por intervalos, herramienta de etiquetado, reparto de los videos y extracción de recortes |
| `src/pulpeo/training` | Entrenamiento, evaluación, comparación de modelos, pruebas estadísticas y exportación a OpenVINO |
| `src/pulpeo/events` | Registro de los eventos detectados, para revisarlos y reentrenar |
| `src/pulpeo/api` | Servidor web (FastAPI): configuración por REST y video por un único WebSocket |
| `src/pulpeo/analysis`, `calibration` | Medición de la velocidad de rebose. Objetivo opcional, desactivado en esta etapa |
| `web/` | Panel web (React y TypeScript): monitoreo, eventos, etiquetado y configuración de cámaras |
| `config/` | Configuración del servidor, de los eventos y de cada cámara (YAML) |
| `scripts/` | Protocolo de entrenamiento y evaluación (`exp_e6_*.py`) y simulador de cámaras |
| `tests/` | Pruebas de las partes críticas: marcas de tiempo, etiquetas, reparto, detección y métricas |
| `docs/entrenamiento.md` | Procedimiento de entrenamiento, ajuste de parámetros y selección del modelo, con sus resultados |

Los videos (`data/`) y los modelos entrenados (`models/`) no se versionan, porque son datos de la planta.

## Instalación (Windows 11, Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,infer]"          # aplicación y pruebas
cd web; npm ci; npm run build; cd ..    # panel web
```

Para entrenar, primero se instala PyTorch con CUDA y luego el grupo `train`:

```powershell
pip install "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[train]"
```

## Uso

```powershell
pulpeo serve                 # panel en http://127.0.0.1:8000
```

En el panel se agregan las cámaras (RTSP, MJPEG o archivo de video) y se dibuja la ROI de cada celda. El modelo que se usa se indica en `config/app.yaml` (`detection.model_dir`). La guía completa de uso está en [COMO_EJECUTAR.md](COMO_EJECUTAR.md).

## Entrenamiento

El procedimiento completo, con las decisiones y los resultados, está en [docs/entrenamiento.md](docs/entrenamiento.md). En resumen:

```powershell
pulpeo dataset validate                                   # revisa las etiquetas
pulpeo dataset distribute --aplicar                       # reparte los videos 60/20/20
pulpeo dataset extract --out data/dataset/v3 --fps 5 --guard 0
pulpeo dataset split data/dataset/v3 --block carpeta --margin 60
python scripts/exp_e6_protocolo.py --data data/dataset/v3 --model models/pulpeo_v3 --arch conv1d
python scripts/exp_e6_protocolo.py --data data/dataset/v3 --model models/pulpeo_v3 --arch conv1d --desde comparacion --final
```

## Pruebas

```powershell
pytest
```
