# Detección de pulpeo en celdas de flotación

Proyecto de título de Ingeniería Civil Informática, Universidad Andrés Bello.

- **Autor:** Mauricio Andrés Medel Moya
- **Profesor guía:** Gustavo Jorge Ulloa Poblete

Aplicación web que lee el video de las cámaras de las celdas de flotación y detecta el pulpeo, es decir, la descarga de pulpa por el labio de rebose en vez de espuma. Avisa al operador con una alarma. La detección combina dos etapas:

1. una red convolucional (YOLO11 nano), ajustada con imágenes de la planta;
2. un modelo temporal que analiza los últimos 4 segundos.

## Cómo ejecutarla (Windows, Python 3.11)

El repositorio incluye el modelo entrenado (`models/pulpeo_v3/`), el panel web ya compilado y un video de prueba de 7 minutos (`muestras/`).

```powershell
git clone https://github.com/MedelMauro/Detector_Pulpeo_NN.git
cd Detector_Pulpeo_NN
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,infer]"
pulpeo serve
```

Luego se abre http://127.0.0.1:8000. La cámara de ejemplo reproduce el video de prueba y, bajo la imagen, muestra la clase detectada con su probabilidad. Durante un pulpeo aparece la alarma «PULPEO», y el evento queda en el panel de eventos de la derecha.

El video tiene 14 pulpeos en sus primeros 2 min 33 s, y el resto es rebose normal. Sus etiquetas están en `muestras/*.etiquetas.csv`.

## Uso del panel

- **Monitoreo:** muestra todas las cámaras con su clase, su probabilidad y la alarma.
- **Agregar una cámara:** botón «Agregar». Puede ser un stream RTSP o MJPEG, o un archivo de video.
- **Calibración:** en «Configurar y calibrar», pestaña «Calibración», se dibuja la ROI de cada cámara, que es la zona de espuma y labio que analiza el modelo.
- **Eventos:** cada detección queda guardada con 5 s antes y después, para revisarla y marcarla como «Pulpeo» o «Sin pulpeo».
- **Etiquetado:** herramienta de apoyo para marcar el inicio y el fin de cada pulpeo en videos grabados.

## Contenido

| Carpeta | Contenido |
|---------|-----------|
| `src/pulpeo/` | Aplicación: lectura de video, detección, alarma, eventos, etiquetado, entrenamiento y servidor web |
| `web/` | Panel web (React y TypeScript) |
| `config/` | Configuración del servidor y de las cámaras |
| `models/pulpeo_v3/` | Modelo final exportado a OpenVINO |
| `scripts/` | Protocolo de entrenamiento y evaluación |
| `tests/` | Pruebas de las partes principales |
| `docs/entrenamiento.md` | Resumen del entrenamiento, la evaluación y los resultados |

La medición de la velocidad de rebose (`src/pulpeo/analysis/`) es un objetivo opcional y está desactivada en esta etapa.

## Entrenamiento

El resumen del procedimiento y de los resultados está en [docs/entrenamiento.md](docs/entrenamiento.md). Para entrenar se necesita una GPU y las dependencias del grupo `train`:

```powershell
pip install "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[train]"
```
