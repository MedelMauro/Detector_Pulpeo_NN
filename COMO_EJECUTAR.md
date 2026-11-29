# Cómo ejecutar el proyecto

Guía práctica para poner en marcha la aplicación en Windows. Todos los comandos se escriben en **PowerShell**, desde la carpeta raíz del proyecto (`Detector de pulpeo con deep learning`). En VS Code: *Terminal → Nueva terminal*.

> El procedimiento de entrenamiento y la selección del modelo están en [docs/entrenamiento.md](docs/entrenamiento.md).

---

## 1. Preparación (solo la primera vez)

Requisitos: Python 3.11.6, Node.js 24 y git.

```powershell
# 1. Entorno de Python (ya está creado en .venv; solo si hubiera que recrearlo)
& "C:\Program Files\Python311\python.exe" -m venv .venv

# 2. Activar el entorno
.\.venv\Scripts\Activate.ps1

# 3. Instalar la aplicación y sus herramientas de desarrollo
pip install -e ".[dev]"

# 4. Compilar el panel web
cd web
npm install
npm run build
cd ..

# 5. (Opcional) Herramientas para simular cámaras en vivo: FFmpeg + MediaMTX
powershell -ExecutionPolicy Bypass -File scripts\setup_tools.ps1
```

Si PowerShell no permite activar el entorno (error de "ejecución de scripts deshabilitada"):

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

---

## 2. Uso diario: abrir el panel

```powershell
.\.venv\Scripts\Activate.ps1      # en cada terminal nueva
pulpeo serve
```

Luego abrir en el navegador: **http://127.0.0.1:8000**

- Se detiene con `Ctrl+C` en la terminal.
- Para abrirlo desde otro computador de la red: `pulpeo serve --host 0.0.0.0` y entrar con `http://<IP-de-este-equipo>:8000`. Puede ser necesario permitir el puerto 8000 en el *firewall* de Windows.
- Para usar otro puerto: `pulpeo serve --port 8080`.
- Las cámaras se leen de `config/cameras/*.yaml`. Al inicio está solo `L9_C1`, el clip de muestra `data/L9_C1.mp4`.
- **Funcionalidades activas:** `config/app.yaml`. La **medición de velocidad** (velocidad, labio, zonas, segmentación, vectores y tendencia) está **desactivada** por ahora (`measurement: false`), para priorizar la detección de pulpeo. Para volver a verla, cambie a `measurement: true` y reinicie `pulpeo serve`. No se borra nada: la configuración de cada cámara se conserva. Al iniciar, la terminal indica qué está activo.

### En el panel

| Acción | Cómo |
|--------|------|
| Agregar una cámara | Botón **Agregar** del panel lateral → completar la fuente → **Probar conexión** → **Guardar y calibrar** |
| Configurar o calibrar | Ícono de engranaje sobre la cámara en el panel lateral (o doble clic en ella) |
| Quitar una cámara | Ícono de papelera. La configuración no se borra: queda en `config/cameras/_eliminadas/` |
| Ver la velocidad de rebose (solo con `measurement: true`) | Aparece en color, bajo el video y en la lista lateral, cuando la cámara tiene **dirección del flujo** calibrada: en mm/s si además tiene escala; si no, en px/s |
| Ver la segmentación de las burbujas | Botón **Segmentación** de la barra superior: dibuja los bordes de las burbujas (amarillo) dentro de la ROI base (cian). Se oculta con el mismo botón |
| Ver el labio de rebose | Siempre visible si la cámara lo tiene: rojo donde está a la vista (sin espuma), blanco donde la espuma lo tapa. **LABIO A LA VISTA** = velocidad 0; **CELDA HUNDIDA** = a la vista más de N segundos |
| Ver la tendencia y las alarmas | Botón **Tendencia**: bajo la grilla, la velocidad de los últimos 3 minutos de **todas las cámaras** en un gráfico, una por color. Clic en la leyenda oculta o muestra una cámara. En el encabezado: **Cruda / Filtrada / Ambas** y el largo de la **media móvil** en segundos. Las bandas rojas son el labio a la vista de la cámara seleccionada (clic en su video). A la derecha, las alarmas de todas |
| Ajustar el ancho de las bandas del labio | Pestaña **Análisis** → **Bandas del labio**: **banda de detección** (roja, ± px alrededor de la línea, donde se busca el borde) y **franja de medición** (verde, antes de la línea, de donde salen los vectores que cuentan). Ambas se ven en la vista previa |
| Marca **FPS bajo** (ámbar) bajo un video | El análisis corre a menos de 25 FPS: en espuma real la velocidad se subestima. Deje vacío el **Tope de análisis** de la cámara (pestaña Fuente) o use una cámara de más FPS |
| Ver los vectores de velocidad | Botón **Vectores**: dibuja la zona de velocidad (verde) y flechas con la dirección y la magnitud del movimiento |
| Ver los datos de una cámara | Bajo cada video: IP o archivo, FPS, resolución y latencia. Al pasar el mouse por esa línea se ven las reconexiones, los descartes, el último error y la calibración |
| Ampliar una cámara | Doble clic en su video; **Volver a la grilla** para salir |
| Cambiar la grilla | Selector **Auto · 1 · 2 · 3 · 4 · 5** de la barra superior |
| Tema claro / oscuro | Botón sol/luna, arriba a la derecha |

### Etiquetar videos grabados (vista Etiquetado)

1. Deje los videos en `data/` (por ejemplo, los que graba `pulpeo record` en `data/raw/clips/`).
2. En el panel, arriba, elija **Etiquetado**. A la izquierda aparecen los clips **Pendientes** (los videos de la raíz de `data/`). El selector sobre la lista cambia a **Etiquetados**, **Eventos del panel** o **Todos**.
3. Abra un clip. La primera vez se **prepara**, una sola vez: se leen sus cuadros con el tiempo real y se generan las miniaturas. Con el botón de la varita se pueden dejar varios clips preparándose de antemano.
4. Escriba sus **iniciales** (no hace falta elegir cámara).
5. Use la **tira de miniaturas** para ir al evento: al pasar el puntero se ve una vista previa, y un clic o un arrastre lleva ahí. Ctrl + rueda acerca la escala.
6. Marque el tramo con **I** (inicio) y **O** (fin), y pulse la clase: **P** pulpeo, **N** normal, **H** hundida, **V** vacía, **U** incierto, **S** cámara sucia, **C** costrones. Un tramo nuevo recorta lo que pisa.
7. Cuando termine, use **Completar con rebose normal** para que todo el clip quede etiquetado, y luego **Guardar** (Ctrl+S).
8. Las etiquetas quedan en un archivo con el nombre del video, junto a él: `clip001.avi` → `clip001.etiquetas.csv`. El video no se mueve. En la lista, cada clip muestra un resumen de lo que contiene (por ejemplo, «Pulpeo ×2»).
9. **Revisión:** otra persona abre el clip (filtro **Etiquetados**), revisa cada intervalo y pulsa **Revisado**.

La caché de los clips (`data/.cache/etiquetado/`) se puede borrar cuando no se necesite: se regenera al abrir el clip.

### Revisar los eventos de pulpeo (panel lateral «Eventos»)

Cuando el modelo detecta un pulpeo en una cámara en vivo, el panel guarda el video de 5 s antes y 5 s después, con sus estampas de tiempo y las etiquetas que propone, en `data/eventos/`.

1. En **Monitoreo**, pulse **Eventos** (arriba a la derecha). El número rojo indica los pendientes.
2. Abra un evento, revíselo y pulse **Pulpeo** (`A`) o **Sin pulpeo** (`R`). Use **Ajustar** para corregir los bordes en la vista Etiquetado.
3. Si ve un pulpeo que el sistema no detectó, pase el puntero sobre la cámara y pulse **Marcar pulpeo**.
4. **Filtros** busca por cámara, tipo, puntaje y fecha; la papelera borra de una vez los pendientes (sin etiquetar) o todo.
5. El engranaje del panel configura qué se guarda, el tamaño máximo de la carpeta y qué hacer cuando se llena (sobrescribir los más antiguos o detener el guardado). Se guarda en `config/eventos.yaml` y se aplica sin reiniciar.

Los eventos revisados entran solos al siguiente `pulpeo dataset extract`. Funciona con cámaras en vivo y con cámaras de archivo (videos). En estas últimas, los eventos automáticos se guardan solo en la primera pasada del video, para no duplicarlos cuando se repite.

### Entrenar el modelo y verlo en el panel

El procedimiento completo, con sus decisiones, está en [docs/entrenamiento.md](docs/entrenamiento.md). En resumen:

```powershell
pulpeo dataset validate
pulpeo dataset distribute                    # simula el reparto; luego, con --aplicar, mueve los videos
pulpeo dataset distribute --aplicar
pulpeo dataset extract --out data/dataset/v3 --fps 5 --guard 0 --roi-camara cam1=C1 --roi-camara cam4=C1
pulpeo dataset split data/dataset/v3 --block carpeta --margin 60
python scripts/exp_e6_protocolo.py --data data/dataset/v3 --model models/pulpeo_v3 --arch conv1d
# después de decidir en validación, una sola vez:
python scripts/exp_e6_protocolo.py --data data/dataset/v3 --model models/pulpeo_v3 --arch conv1d --desde comparacion --final
```

El protocolo entrena la red por cuadro y el modelo temporal, compara arquitecturas y funciones de pérdida, ajusta el retardo de la alarma, compara con modelos clásicos y calcula las pruebas de hipótesis. Con `--final` evalúa además la partición de prueba, exporta el modelo a OpenVINO y lo evalúa con ese motor.

Para usar el modelo en el panel, escriba `model_dir: models/pulpeo_v3` en la sección `detection` de `config/app.yaml` y reinicie `pulpeo serve`.

### Calibrar una cámara (pestaña Calibración)

1. **ROI base:** clic en cada vértice alrededor de la espuma; clic en el **primer** vértice para cerrar. Los vértices se pueden arrastrar. En esta zona se segmentan las burbujas.
2. **Zona de velocidad**, solo para cámaras **sin** labio: la franja donde se mide la velocidad. Si dibuja el labio (paso 3), no hace falta: la velocidad se mide en el cruce de esa misma línea y la herramienta se oculta.
- **Celdas que rebosan por más de un lado** (p. ej. cuadradas): en la barra **Zonas de rebose**, **+ Zona** agrega otra zona con su propia ROI, su labio y su dirección del flujo (pasos 1, 3 y 4 para cada zona). La escala es común. Las zonas son una extensión de la principal: la celda tiene **una sola velocidad** (la mediana de los vectores que cruzan cualquiera de los labios) y el labio a la vista se evalúa sobre el largo total de los labios.
3. **Labio de rebose** (recomendado): herramienta roja; clic vértice a vértice justo sobre el borde por donde cae la espuma y **Terminar labio**. Si en esa imagen el labio se ve descubierto (sin espuma encima), active **El labio está a la vista en esta imagen**: mejora mucho la detección. Con labio, la velocidad cuenta solo lo que lo cruza, y es 0 mientras el labio está a la vista.
4. **Dirección del flujo:** arrastrar una flecha en el sentido en que rebosa la espuma.
5. **Escala**, de una de dos formas:
   - **Objeto de referencia** (en terreno): colocar sobre la espuma un objeto de medidas conocidas → **Ver en vivo** → **Pausar** cuando se vea nítido → trazar una línea por cada medida conocida (p. ej. largo y ancho) y escribir sus mm. Se muestran el promedio y la dispersión (CV); conviene que la dispersión quede bajo 2 % (verde).
   - **Valor conocido:** escribir directamente los mm/px y, en la nota, su origen.
6. **Guardar calibración.** Cada guardado crea una versión nueva junto con la imagen usada; las anteriores quedan en `config/cameras/_historial/`.

### Ajustar la segmentación (pestaña Análisis)

Cada cámara tiene distinta iluminación y resolución, así que la segmentación se ajusta por cámara:

1. Elegir el **método de velocidad**: *Burbujas* (segmentación y seguimiento) o *Fase + Farnebäck* (flujo óptico). Con **Solo velocidades positivas**, cuando la espuma retrocede se informa 0 en vez de un valor negativo.
2. Elegir la **polaridad del borde**: *brillante* si entre las burbujas se ven líneas claras; *oscuro* si se ven sombras.
3. Mover los controles mirando la **vista previa**, hasta que cada burbuja quede encerrada por un solo contorno:
   - muchas burbujas partidas en pedazos → subir **Separación de semillas**;
   - burbujas vecinas fusionadas → bajar ese valor o bajar el **Umbral de bordes**;
   - contornos cortados por ruido → subir el **Suavizado**.
4. Revisar el diámetro D50 en mm (debe ser razonable para la espuma) y el tiempo de cómputo.
5. **Guardar**. Con el botón **Vectores** del panel se verifica que las flechas sigan a la espuma.

### Cómo escribir la dirección de una cámara

| Tipo | Ejemplo |
|------|---------|
| RTSP | `rtsp://${CAM_USER}:${CAM_PASS}@10.0.0.21:554/stream1` |
| MJPEG | `http://10.0.0.22/video.mjpg` |
| Archivo | `data/L9_C1.mp4` (relativo a la carpeta del proyecto) o una ruta completa |

Las contraseñas se escriben como `${VARIABLE}` y se definen antes de levantar el servidor; así **no quedan guardadas en ningún archivo**:

```powershell
$env:CAM_USER = "admin"
$env:CAM_PASS = "la-clave"
pulpeo serve
```

---

## 3. Probar con cámaras en vivo simuladas (sin cámaras reales)

Requiere el paso 5 de la preparación. Se usan **dos terminales**, ambas con el entorno activado.

**Terminal 1**: simulador (se deja abierto):

```powershell
python scripts\sim_streams.py data\L9_C1.mp4 --rtsp --mjpeg --fps 10
```

**Terminal 2**: el panel:

```powershell
pulpeo serve
```

En el panel, **Agregar** dos cámaras:

| Tipo | Dirección |
|------|-----------|
| Stream RTSP | `rtsp://127.0.0.1:8554/L9_C1` |
| Stream MJPEG (HTTP) | `http://127.0.0.1:8080/L9_C1.mjpg` |

Opciones del simulador:

| Opción | Efecto |
|--------|--------|
| `--fps 2` | Simula una cámara lenta (el FPS real de las cámaras varía entre 2 y 30) |
| `--cut-every 20 --cut-duration 3` | Corta la señal 3 s cada 20 s, para ver la reconexión automática |
| `--width 960` | Reduce la resolución del stream |
| Solo `--rtsp` o solo `--mjpeg` | Levanta un solo tipo de stream |

> El servidor MJPEG del simulador atiende **un cliente a la vez**. Si el panel ya lo está mostrando, otra herramienta (por ejemplo, `pulpeo view`) no podrá conectarse al mismo tiempo. Con las cámaras reales esto no ocurre.

---

## 4. Herramientas de línea de comandos

Con el entorno activado:

| Comando | Para qué |
|---------|----------|
| `pulpeo serve` | Panel web (sección 2) |
| `pulpeo view config\cameras\L9_C1.yaml` | Ventana simple con una cámara (`q` salir, espacio pausa) |
| `pulpeo multiview config\cameras\L9_C1.yaml --copies 7` | Ventana con varias cámaras en grilla |
| `pulpeo probe <archivo, rtsp://… o http://…>` | Diagnóstico de una fuente: resolución, FPS, marcas de tiempo |
| `pulpeo record <fuente> --minutes 10` | Graba un clip para el conjunto de datos en `data/raw/clips/` |
| `pulpeo dataset validate` | Revisa todos los `*.etiquetas.csv` de `data/`: superposiciones, tiempos, clases; resume eventos y horas por clase |
| `pulpeo dataset extract --out data/dataset/v1 --camera C1` | Recortes de 224×224 de los cuadros etiquetados, a 2 FPS por tiempo; `--camera` da la ROI de los clips sin `.meta.json` |
| `pulpeo dataset template` | Crea un CSV común de ejemplo, para etiquetar a mano sin el panel |
| `pulpeo dataset split data/dataset/v1 --test-camera <id>` | Partición por cámara y día (70/15/15) y carpetas para Ultralytics |
| `pulpeo dataset organize [--aplicar]` | Lleva a `data/etiquetados/` los videos etiquetados que quedaron en la raíz de `data/` (simula sin `--aplicar`) |
| `pulpeo dataset distribute [--hueco --tramo 3] [--aplicar]` | Reparte los videos etiquetados en `data/particiones/` (60/20/20, estratificado por pulpeos; simula sin `--aplicar`); luego `dataset split … --block carpeta` |
| `pulpeo --help` y `pulpeo <comando> --help` | Ayuda con todas las opciones |

---

## 5. Pruebas automáticas

```powershell
pytest                         # todas (unos 70 s)
pytest -m "not integration"    # solo las rápidas (unos 17 s)
pytest -m integration          # solo las de streams en vivo (requiere el paso 5)
ruff check src tests scripts   # estilo del código
cd web; npm run build; cd ..   # comprueba los tipos del panel y lo recompila
```

---

## 6. Desarrollo del panel (con recarga en caliente)

Para modificar el panel y ver los cambios al instante, se usan **dos terminales**:

```powershell
# Terminal 1 (entorno activado)
pulpeo serve

# Terminal 2
cd web
npm run dev
```

Abrir **http://127.0.0.1:5173**. Vite redirige la API y el canal en vivo al servidor del puerto 8000. Al terminar, recompilar con `npm run build` para que `pulpeo serve` sirva la versión nueva.

---

## 7. Problemas frecuentes

| Síntoma | Causa probable y solución |
|---------|---------------------------|
| `pulpeo` no se reconoce como comando | El entorno no está activado: `.\.venv\Scripts\Activate.ps1` |
| En `http://127.0.0.1:8000` aparece `{"detail":"Not Found"}` | El panel no está compilado: `cd web; npm run build; cd ..` y reiniciar `pulpeo serve` |
| Arriba dice **Sin conexión con el servidor** | El servidor se detuvo o se reinició; el panel se reconecta solo cuando vuelve |
| Una cámara queda en ámbar, "Reconectando" | No se alcanza la dirección: revisar la IP, el puerto, la red o las credenciales (`${VARIABLE}` definidas). El error exacto aparece al pasar el mouse por el pie del video |
| Una cámara RTSP tarda varios segundos en aparecer | Es normal con FPS bajo: la conexión espera un cuadro clave (unos 8 s a 2 FPS) |
| `Error: address already in use` / puerto ocupado | Ya hay un servidor abierto en ese puerto: cerrarlo o usar `--port 8001` |
| `Falta ...ffmpeg.exe` al simular | Ejecutar `scripts\setup_tools.ps1` (sección 1, paso 5) |
| Un archivo de video se reproduce más rápido o más lento que su FPS real | En la pestaña **Fuente**, *Marcas de tiempo del archivo* está en **FPS fijo** con un valor distinto al del video. Usar **Del archivo, saneadas**; el FPS fijo es solo para archivos con marcas dañadas. **Probar conexión** muestra los FPS declarados por el archivo |
| Los cambios en `web/src` no se ven en el puerto 8000 | Recompilar con `npm run build` (o usar el modo de desarrollo, sección 6) |
