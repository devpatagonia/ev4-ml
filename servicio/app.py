"""Servicio que clasifica comentarios en bueno, malo o neutro.

Ejecutar desde la carpeta servicio:  python -m uvicorn app:app
"""
import logging
import time
from pathlib import Path

import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from vectorizador import DESCONOCIDA, Vectorizador

CARPETA = Path(__file__).resolve().parent
VERSION_MODELO = "1.0.0-int8"
CLASES = ["bueno", "malo", "neutro"]  # mismo orden que en el entrenamiento

vectorizar = Vectorizador(CARPETA / "vocabulario.json")
opciones = ort.SessionOptions()
opciones.intra_op_num_threads = 1  # el servidor tiene 1 vCPU
opciones.inter_op_num_threads = 1
sesion = ort.InferenceSession(str(CARPETA / "modelo.onnx"), opciones,
                              providers=["CPUExecutionProvider"])
registro = logging.getLogger("uvicorn.error")
app = FastAPI(title="Clasificador de comentarios", version=VERSION_MODELO)


class Comentario(BaseModel):
    texto: str = Field(max_length=1000, examples=["Llegó rápido y funciona excelente"])


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo": VERSION_MODELO}


@app.post("/clasificar")
def clasificar(comentario: Comentario):
    inicio = time.perf_counter()
    entrada = vectorizar(comentario.texto)
    palabras = int((entrada != 0).sum())
    if palabras == 0:
        raise HTTPException(422, "El comentario está vacío o no contiene palabras.")
    probs = sesion.run(None, {"entrada": entrada})[0][0]
    clase = CLASES[int(probs.argmax())]
    # Datos para monitorear el modelo. No se registra el texto del cliente.
    registro.info("clase=%s confianza=%.2f desconocidas=%d/%d ms=%.2f", clase, probs.max(),
                  int((entrada == DESCONOCIDA).sum()), palabras,
                  (time.perf_counter() - inicio) * 1000)
    return {"clase": clase,
            "probabilidades": {c: round(float(p), 4) for c, p in zip(CLASES, probs)}}
