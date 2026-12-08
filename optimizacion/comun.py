"""Funciones compartidas por los scripts de optimizacion y medicion."""
import gzip
import json
import locale
import os
import tempfile
import time
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf

import texto  # noqa: F401  (registra estandarizar_texto para poder cargar el .keras)

# 1 hilo de CPU, como pide la pauta. Debe fijarse antes de usar TensorFlow.
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos"
MODELOS = RAIZ / "modelos"
EVIDENCIAS = RAIZ / "evidencias"
MODELO_BASE = MODELOS / "modelo_resenas_unidad3.keras"
CLASES = ["bueno", "malo", "neutro"]
LARGO = 40


def abrir_keras(ruta):
    """Keras guarda el vocabulario con la codificacion del sistema (cp1252 en
    Windows), y el archivo no abre en Linux por la letra enie. Se carga una copia
    temporal recodificada; el archivo original no se modifica."""
    codificacion = locale.getpreferredencoding(False)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as carpeta:
        copia = Path(carpeta) / "modelo.keras"
        with zipfile.ZipFile(ruta) as origen, zipfile.ZipFile(copia, "w") as destino:
            for nombre in origen.namelist():
                datos = origen.read(nombre)
                if nombre.endswith("vocabulary.txt"):
                    datos = datos.decode("cp1252").encode(codificacion)
                destino.writestr(nombre, datos)
        return tf.keras.models.load_model(copia)


def cargar_modelo():
    """Separa el .keras de la Ev. 3 en vectorizador (texto -> ids) y red LSTM."""
    completo = abrir_keras(MODELO_BASE)
    vectorizador = next(c for c in completo.layers
                        if isinstance(c, tf.keras.layers.TextVectorization))
    red = next(c for c in completo.layers if isinstance(c, tf.keras.Sequential))
    return completo, vectorizador, red


def cargar_split(nombre, vectorizador):
    """nombre: train, validacion o test. Devuelve textos, X (ids) e y."""
    df = pd.read_csv(DATOS / f"split_{nombre}.csv")
    textos = df["comentario"].tolist()
    X = vectorizador(tf.constant(textos)).numpy().astype(np.int32)
    return textos, X, df["y"].to_numpy()


def accuracy(probs, y):
    return float((probs.argmax(axis=1) == y).mean())


def medir_latencia(fn, X, n=1000, calentamiento=50):
    """Latencia en ms, un comentario por invocacion. Recorre comentarios
    distintos de X para incluir textos cortos y largos."""
    for i in range(calentamiento):
        fn(X[i % len(X)][None, :])
    tiempos = []
    for i in range(n):
        x = X[i % len(X)][None, :]
        t0 = time.perf_counter()
        fn(x)
        tiempos.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(tiempos)), float(np.percentile(tiempos, 95))


def kb(ruta):
    return Path(ruta).stat().st_size / 1024


def kb_gzip(ruta):
    return len(gzip.compress(Path(ruta).read_bytes())) / 1024


def convertir_tflite(red, ruta, optimizaciones=None, tipos=None):
    """Convierte a TFLite con lote fijo = 1 (con lote dinamico la LSTM falla)."""
    fija = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(LARGO,), batch_size=1, dtype="int32"),
        *[type(c).from_config(c.get_config()) for c in red.layers],
    ])
    fija.set_weights(red.get_weights())
    conversor = tf.lite.TFLiteConverter.from_keras_model(fija)
    if optimizaciones:
        conversor.optimizations = optimizaciones
    if tipos:
        conversor.target_spec.supported_types = tipos
    Path(ruta).write_bytes(conversor.convert())


def cargar_tflite(ruta):
    """Devuelve una funcion que recibe ids (1, LARGO) y entrega probabilidades."""
    interprete = tf.lite.Interpreter(model_content=Path(ruta).read_bytes(), num_threads=1)
    interprete.allocate_tensors()
    entrada = interprete.get_input_details()[0]["index"]
    salida = interprete.get_output_details()[0]["index"]

    def predecir(x):
        interprete.set_tensor(entrada, x)
        interprete.invoke()
        return interprete.get_tensor(salida)

    return predecir


def predecir_todo(fn, X):
    return np.concatenate([fn(x[None, :]) for x in X])


def guardar_json(datos, ruta):
    Path(ruta).write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
