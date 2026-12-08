# Clasificador de termografías de mama (CNN con atención) en la web

Página estática que ejecuta en el navegador la CNN con atención entrenada en MATLAB
(`modelo_attention_cnn_termografia_2.mat`, exportada con `exportONNXNetwork` a `model/modelo.onnx`).
Los archivos `.txt` del usuario **nunca salen de su equipo**: el modelo corre con
[onnxruntime-web](https://onnxruntime.ai/) (WebAssembly).

## Uso
1. Abre la página y elige (o arrastra) una o varias carpetas de pacientes con sus matrices de temperatura `.txt`.
2. Cada imagen se clasifica como `Healthy` / `Sick`; el paciente se decide por votación mayoritaria
   (como `patientLevelVoting.m`; en empate gana `Healthy`, igual que `mode` de MATLAB).

## Preprocesamiento (idéntico a MATLAB)
`js/preprocess.js` replica `readTemperatureTxt.m` + `loadTxtTensor.m`:
lectura de la matriz (espacios, `;` o `,`), eliminación de filas/columnas vacías, relleno de NaN con la media,
`imresize(A,[640 480],'bilinear')` (con antialiasing y bordes simétricos, como MATLAB) y normalización min-max por imagen.
`tools/preprocess.py` es la misma lógica en Python/NumPy para pruebas con `onnxruntime`.

## Ejecutar localmente
```bash
python3 -m http.server 8000   # luego abre http://localhost:8000
```

## Publicar en GitHub Pages
Settings → Pages → Deploy from a branch → `main` / root. No requiere servidor ni build.

## Insertar en otra página (modo "plugin")
```html
<iframe src="https://<usuario>.github.io/cnntermografia/" style="width:100%;height:900px;border:0"></iframe>
```
Parámetros de URL opcionales: `?lang=es|en`, `?theme=dark|light`, `?controls=0` (oculta los botones flotantes
si la página contenedora ya tiene los suyos).

La página contenedora puede sincronizar idioma y tema en vivo:
```js
iframe.contentWindow.postMessage({ type: 'cnntermografia:settings', lang: 'en', theme: 'light' }, '*');
```
Al terminar un análisis, la página envía `{ type: 'cnntermografia:result', summary }` a la página contenedora.

## Estructura
- `index.html`, `css/`, `js/` – la aplicación web
- `model/modelo.onnx` – modelo exportado (opset 20, solo operadores estándar)
- `vendor/ort/` – onnxruntime-web 1.31.1 (licencia MIT) servido localmente
- `matlab/` – código original de entrenamiento y `verificar_web.m` para comparar resultados

> Herramienta de investigación académica. No es un diagnóstico médico.
