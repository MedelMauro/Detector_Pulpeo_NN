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

Los videos de la planta (`data/`) no se versionan. Se incluyen solo un video de prueba (`muestras/`) y el modelo final exportado (`models/pulpeo_v3/`).

## Cómo ver el resultado (Windows 11, Python 3.11)

El repositorio incluye todo lo necesario para ver la detección funcionando:

- un video de prueba de 7 minutos (`muestras/`): los primeros 7 minutos de un video de la partición de validación, cortados sin recomprimir;
- el modelo final ya exportado (`models/pulpeo_v3/`);
- el panel web ya compilado (`web/dist/`).

```powershell
git clone -b Entregable https://github.com/MedelMauro/Detector_Pulpeo_NN.git
cd Detector_Pulpeo_NN
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,infer]"
pulpeo serve
```

Luego se abre http://127.0.0.1:8000 en el navegador. La cámara de ejemplo (`config/cameras/C1.yaml`) reproduce el video de prueba, y bajo la imagen se ve la clase detectada con su probabilidad. Durante un pulpeo aparece la alarma «PULPEO» y el evento queda registrado en el panel de eventos de la derecha. Los primeros 2 min 33 s tienen 14 pulpeos y el resto es rebose normal. Las etiquetas, para comparar, están en `muestras/cam4_20261125_211716_clip003_muestra.etiquetas.csv`. Es un video de la partición de validación: el modelo no lo usó para entrenar.

Los resúmenes de la evaluación del modelo están en `models/pulpeo_v3/resultados/`. La guía completa del panel (agregar cámaras, dibujar la ROI, revisar eventos, etiquetar) está en [COMO_EJECUTAR.md](COMO_EJECUTAR.md). Para modificar el panel web se necesita Node.js: `cd web; npm ci; npm run build`.

## Entrenamiento

El procedimiento completo, con las decisiones y los resultados, está en [docs/entrenamiento.md](docs/entrenamiento.md).

Las dependencias de entrenamiento se instalan aparte, primero PyTorch con CUDA y luego el grupo `train`:

```powershell
pip install "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[train]"
```

Pasos, con los videos etiquetados en `data/`:

```powershell
pulpeo dataset validate                                   # revisa las etiquetas
pulpeo dataset distribute --aplicar                       # reparte los videos 60/20/20
pulpeo dataset extract --out data/dataset/v3 --fps 5 --guard 0 --roi-camara cam1=C1 --roi-camara cam4=C1
pulpeo dataset split data/dataset/v3 --block carpeta --margin 60
python scripts/exp_e6_protocolo.py --data data/dataset/v3 --model models/pulpeo_v3 --arch conv1d
python scripts/exp_e6_protocolo.py --data data/dataset/v3 --model models/pulpeo_v3 --arch conv1d --desde comparacion --final
```

## Pruebas

```powershell
pytest
```
