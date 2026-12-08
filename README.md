# Clasificador de comentarios en producción

Evaluación Sumativa 4, Machine Learning (TIEL26). Servicio que clasifica comentarios
de una tienda online como **bueno**, **malo** o **neutro** con el modelo LSTM de la
Evaluación 3, convertido a ONNX y cuantificado a int8. No necesita TensorFlow.

## Ejecutar el servicio

Requiere Python 3.12. En Windows (PowerShell), desde la raíz del proyecto:

```powershell
python -m venv .venv-servicio
.\.venv-servicio\Scripts\python -m pip install -r servicio\requirements.txt
.\.venv-servicio\Scripts\python -m uvicorn app:app --app-dir servicio
```

Abrir http://127.0.0.1:8000/docs para probarlo. Se detiene con Ctrl+C.

| Endpoint | Entrada | Respuesta |
|---|---|---|
| `GET /salud` | ninguna | estado y versión del modelo |
| `POST /clasificar` | `{"texto": "Llegó rápido y funciona excelente"}` | clase y probabilidades |

Un texto vacío, sin palabras o de más de 1000 caracteres se rechaza con error 422.

Con el servicio en marcha, en otra terminal:

```powershell
.\.venv-servicio\Scripts\python servicio\probar_servicio.py
```

## Repetir la optimización y las mediciones

```powershell
python -m venv .venv-opt
.\.venv-opt\Scripts\python -m pip install -r optimizacion\requirements.txt
.\.venv-opt\Scripts\python optimizacion\fase1_linea_base.py
.\.venv-opt\Scripts\python optimizacion\fase2_optimizar.py
.\.venv-opt\Scripts\python optimizacion\fase3_elegir.py
.\.venv-opt\Scripts\python optimizacion\fase4_verificar_vectorizado.py
```

## Carpetas

- `datos/`: splits y comentarios propios de la Evaluación 3
- `modelos/`: modelo original y variantes optimizadas
- `optimizacion/`: scripts de optimización y medición
- `servicio/`: API, vectorizador, vocabulario y modelo en producción
- `evidencias/`: resultados de las mediciones
