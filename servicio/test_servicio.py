"""Pruebas que protegen la calidad del servicio. Se ejecutan en cada push.

Uso local, desde la raiz:  python -m pytest servicio -v
"""
import csv
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import CARPETA, CLASES, app, vectorizar

# Umbrales: son los criterios de aceptacion de la evaluacion.
ACC_MIN = 0.6544       # modelo base (67,44 %) menos 2 puntos porcentuales
LAT_P95_MAX_MS = 20.0  # por comentario, medido a traves de la API
TAM_MAX_KB = 73.8      # 50 % del TFLite float32 (147,6 KB)

cliente = TestClient(app)


def pedir(texto):
    respuesta = cliente.post("/clasificar", json={"texto": texto})
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()


@pytest.fixture(scope="module")
def casos():
    """X_test completo (301 comentarios): es fijo y permite usar el criterio de
    aceptacion directamente, sin el ruido de una muestra mas chica."""
    ruta = Path(CARPETA).parent / "datos" / "split_test.csv"
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        return [(fila["comentario"], fila["etiqueta"]) for fila in csv.DictReader(f)]


def test_salud():
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json()["estado"] == "ok"


def test_formato_respuesta():
    r = pedir("Excelente producto")
    assert set(r) == {"clase", "probabilidades"}
    assert set(r["probabilidades"]) == set(CLASES)
    assert r["clase"] == max(r["probabilidades"], key=r["probabilidades"].get)
    assert sum(r["probabilidades"].values()) == pytest.approx(1, abs=0.001)


@pytest.mark.parametrize("cuerpo", [{"texto": ""}, {"texto": "   "}, {"texto": "!!! ..."},
                                    {}, {"texto": "a" * 1001}])
def test_rechaza_entradas_invalidas(cuerpo):
    assert cliente.post("/clasificar", json=cuerpo).status_code == 422


def test_vectorizado():
    # Ids obtenidos con el TextVectorization original
    esperado = [296, 193, 8, 40, 4, 232, 357]
    obtenido = vectorizar.ids("¡PÉSIMO diseño! No llegó, qué vergüenza \U0001F621")
    assert obtenido == esperado


def test_accuracy(casos):
    assert len(casos) == 301
    accuracy = np.mean([pedir(texto)["clase"] == etiqueta for texto, etiqueta in casos])
    print(f"accuracy = {accuracy:.4f} (minimo {ACC_MIN})")
    assert accuracy >= ACC_MIN


def test_latencia_p95(casos):
    for texto, _ in casos[:20]:  # calentamiento
        pedir(texto)
    tiempos = []
    for texto, _ in casos[:200]:
        inicio = time.perf_counter()
        pedir(texto)
        tiempos.append((time.perf_counter() - inicio) * 1000)
    p95 = np.percentile(tiempos, 95)
    print(f"p95 = {p95:.2f} ms (maximo {LAT_P95_MAX_MS})")
    assert p95 <= LAT_P95_MAX_MS


def test_tamano_modelo():
    tamano = (CARPETA / "modelo.onnx").stat().st_size / 1024
    print(f"tamano = {tamano:.1f} KB (maximo {TAM_MAX_KB})")
    assert tamano <= TAM_MAX_KB
