"""Pregunta 7c: cuanto cae el modelo elegido si el servicio vectoriza distinto
que el entrenamiento. Usa la limpieza estandar y el largo 20 de la pauta."""
import csv
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "servicio"))
from vectorizador import LARGO, Vectorizador  # noqa: E402

correcto = Vectorizador(RAIZ / "servicio" / "vocabulario.json")
PUNTUACION = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")


def ids_incorrectos(texto, largo):
    palabras = PUNTUACION.sub("", texto.lower()).split()[:largo]
    ids = [correcto.indice.get(p, 1) for p in palabras]
    return np.array([ids + [0] * (LARGO - len(ids))], dtype=np.int32)


sesion = ort.InferenceSession(str(RAIZ / "servicio" / "modelo.onnx"),
                              providers=["CPUExecutionProvider"])
with open(RAIZ / "datos" / "split_test.csv", encoding="utf-8-sig", newline="") as f:
    casos = [(fila["comentario"], int(fila["y"])) for fila in csv.DictReader(f)]

for nombre, funcion in [
    ("Vectorizado correcto", correcto),
    ("Limpieza estandar, largo 40", lambda t: ids_incorrectos(t, 40)),
    ("Limpieza estandar, largo 20", lambda t: ids_incorrectos(t, 20)),
]:
    aciertos = sum(sesion.run(None, {"entrada": funcion(t)})[0][0].argmax() == y for t, y in casos)
    print(f"{nombre:<29}{aciertos / len(casos):.2%} ({aciertos} de {len(casos)})")
