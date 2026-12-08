"""Fase 2: cuantificacion, poda y ONNX, medidas igual que la linea base.

Genera los modelos en modelos/, y la tabla en evidencias/fase2_comparacion.csv
y evidencias/fase2_poda.csv.
"""
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import tf2onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

from comun import (EVIDENCIAS, LARGO, MODELO_BASE, MODELOS, accuracy, cargar_modelo,
                   cargar_split, cargar_tflite, convertir_tflite, kb, kb_gzip,
                   medir_latencia, predecir_todo, tf)

SEMILLA = 42
EPOCAS_AJUSTE = 3


# ---------------------------------------------------------------- poda
class MantenerPoda(tf.keras.callbacks.Callback):
    """Vuelve a poner en cero los pesos podados despues de cada lote."""

    def __init__(self, mascaras):
        super().__init__()
        self.mascaras = mascaras

    def on_train_batch_end(self, batch, logs=None):
        for variable, mascara in zip(self.model.weights, self.mascaras):
            variable.assign(variable * mascara)


def podar(red, sparsity, X_train, y_train, X_test, y_test):
    tf.keras.utils.set_random_seed(SEMILLA)
    podada = tf.keras.models.clone_model(red)
    podada.set_weights(red.get_weights())
    podada.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    mascaras = []
    for w in podada.get_weights():
        if w.ndim >= 2 and sparsity > 0:  # solo matrices, no sesgos
            mascaras.append((np.abs(w) > np.quantile(np.abs(w), sparsity)).astype("float32"))
        else:
            mascaras.append(np.ones_like(w))
    podada.set_weights([w * m for w, m in zip(podada.get_weights(), mascaras)])
    sin_ajuste = accuracy(podada.predict(X_test, verbose=0), y_test)
    podada.fit(X_train, y_train, epochs=EPOCAS_AJUSTE, batch_size=32, verbose=0,
               callbacks=[MantenerPoda(mascaras)])
    con_ajuste = accuracy(podada.predict(X_test, verbose=0), y_test)
    pesos = podada.get_weights()
    matrices = [w for w in pesos if w.ndim >= 2]
    return podada, {
        "sparsity_pedida": sparsity,
        "sparsity_matrices": sum((w == 0).sum() for w in matrices) / sum(w.size for w in matrices),
        "sparsity_total": sum((w == 0).sum() for w in pesos) / sum(w.size for w in pesos),
        "acc_sin_ajuste": sin_ajuste, "acc_con_ajuste": con_ajuste}


# ---------------------------------------------------------------- ONNX
def exportar_tf2onnx(red, ruta):
    """Conversion automatica, como en la pauta."""
    firma = [tf.TensorSpec((None, LARGO), tf.int32, name="entrada")]
    funcion = tf.function(lambda entrada: red(entrada, training=False), input_signature=firma)
    tf2onnx.convert.from_function(funcion, input_signature=firma, opset=17, output_path=str(ruta))


def exportar_onnx_directo(red, ruta):
    """Arma el grafo con el operador LSTM nativo de ONNX y los mismos pesos.
    Basado en el converter.py visto en clases, adaptado a 3 clases y largo 40."""
    E, kernel, recurrente, sesgo, W1, b1, W2, b2 = red.get_weights()
    H = recurrente.shape[0]

    def reordenar(m, eje):  # compuertas: Keras usa i,f,c,o y ONNX usa i,o,f,c
        i, f, c, o = np.split(m, 4, axis=eje)
        return np.concatenate([i, o, f, c], axis=eje)

    pesos = {
        "E": E, "W": reordenar(kernel, 1).T[None], "R": reordenar(recurrente, 1).T[None],
        "B": np.concatenate([reordenar(sesgo, 0), np.zeros(4 * H, np.float32)])[None],
        "W1": W1, "b1": b1, "W2": W2, "b2": b2,
        "cero": np.array(0, np.int32), "eje0": np.array([0], np.int64),
        "eje1": np.array([1], np.int64),
    }
    nodo = helper.make_node
    nodos = [
        # mask_zero=True: se cuentan los tokens reales para ignorar el relleno
        nodo("Equal", ["entrada", "cero"], ["es_relleno"]),
        nodo("Not", ["es_relleno"], ["es_token"]),
        nodo("Cast", ["es_token"], ["es_token_int"], to=TensorProto.INT32),
        nodo("ReduceSum", ["es_token_int", "eje1"], ["largos"], keepdims=0),
        nodo("Gather", ["E", "entrada"], ["emb"], axis=0),
        nodo("Transpose", ["emb"], ["emb_t"], perm=[1, 0, 2]),
        nodo("LSTM", ["emb_t", "W", "R", "B", "largos"], ["", "h"], hidden_size=H),
        nodo("Squeeze", ["h", "eje0"], ["h2"]),
        nodo("MatMul", ["h2", "W1"], ["m1"]), nodo("Add", ["m1", "b1"], ["z1"]),
        nodo("Relu", ["z1"], ["a1"]),
        nodo("MatMul", ["a1", "W2"], ["m2"]), nodo("Add", ["m2", "b2"], ["z2"]),
        nodo("Softmax", ["z2"], ["probabilidades"], axis=1),
    ]
    grafo = helper.make_graph(
        nodos, "clasificador_comentarios",
        [helper.make_tensor_value_info("entrada", TensorProto.INT32, ["lote", LARGO])],
        [helper.make_tensor_value_info("probabilidades", TensorProto.FLOAT, ["lote", 3])],
        [numpy_helper.from_array(np.ascontiguousarray(v), k) for k, v in pesos.items()])
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 17)])
    modelo.ir_version = 9
    onnx.checker.check_model(modelo)
    onnx.save(modelo, str(ruta))


def cargar_onnx(ruta):
    opciones = ort.SessionOptions()
    opciones.intra_op_num_threads = 1
    opciones.inter_op_num_threads = 1
    sesion = ort.InferenceSession(str(ruta), opciones, providers=["CPUExecutionProvider"])
    entrada = sesion.get_inputs()[0].name
    return lambda x: sesion.run(None, {entrada: x})[0]


# ---------------------------------------------------------------- principal
def main():
    _, vectorizador, red = cargar_modelo()
    _, X_train, y_train = cargar_split("train", vectorizador)
    _, X_test, y_test = cargar_split("test", vectorizador)
    probs_base = red.predict(X_test, verbose=0)
    acc_base = accuracy(probs_base, y_test)
    red_compilada = tf.function(lambda x: red(x, training=False))

    variantes = [("Base (.keras)", MODELO_BASE, lambda x: red_compilada(tf.constant(x)).numpy())]

    def agregar(nombre, archivo, cargador):
        variantes.append((nombre, MODELOS / archivo, cargador(MODELOS / archivo)))

    print("Cuantificando...")
    defecto = [tf.lite.Optimize.DEFAULT]
    convertir_tflite(red, MODELOS / "modelo_f32.tflite")
    convertir_tflite(red, MODELOS / "modelo_dr.tflite", defecto)
    convertir_tflite(red, MODELOS / "modelo_f16.tflite", defecto, [tf.float16])
    agregar("TFLite float32", "modelo_f32.tflite", cargar_tflite)
    agregar("TFLite dynamic range", "modelo_dr.tflite", cargar_tflite)
    agregar("TFLite float16", "modelo_f16.tflite", cargar_tflite)

    # Control: las mismas epocas extra sin podar, para separar el efecto de la poda
    # del efecto de seguir entrenando. No es candidata a produccion.
    print("Control sin poda...")
    poda = [podar(red, 0.0, X_train, y_train, X_test, y_test)[1]]
    for sparsity in (0.50, 0.80, 0.95):
        print(f"Podando al {sparsity:.0%}...")
        podada, datos = podar(red, sparsity, X_train, y_train, X_test, y_test)
        archivo = f"podado_{sparsity * 100:.0f}.tflite"
        convertir_tflite(podada, MODELOS / archivo)
        datos.update(kb=kb(MODELOS / archivo), kb_gzip=kb_gzip(MODELOS / archivo))
        poda.append(datos)
        agregar(f"Podado {sparsity:.0%} + ajuste", archivo, cargar_tflite)
        if sparsity == 0.95:  # se usa en la fase 6 para provocar el fallo del pipeline
            exportar_onnx_directo(podada, MODELOS / "podado_95.onnx")

    print("Exportando a ONNX...")
    exportar_tf2onnx(red, MODELOS / "modelo_tf2onnx.onnx")
    exportar_onnx_directo(red, MODELOS / "modelo.onnx")
    # Sin instrucciones VNNI, la CPU puede saturar los calculos int8 y cambiar el
    # resultado. reduce_range usa 7 bits en los pesos para evitarlo.
    for archivo, reducido in (("modelo_int8.onnx", False), ("modelo_int8_rr.onnx", True)):
        quantize_dynamic(str(MODELOS / "modelo.onnx"), str(MODELOS / archivo),
                         weight_type=QuantType.QInt8, reduce_range=reducido)
    agregar("ONNX (tf2onnx)", "modelo_tf2onnx.onnx", cargar_onnx)
    agregar("ONNX (LSTM nativa)", "modelo.onnx", cargar_onnx)
    agregar("ONNX int8", "modelo_int8.onnx", cargar_onnx)
    agregar("ONNX int8 rango red.", "modelo_int8_rr.onnx", cargar_onnx)

    print("Midiendo...\n")
    limite_kb = kb(MODELOS / "modelo_f32.tflite") / 2
    filas = []
    for nombre, ruta, fn in variantes:
        probs = predecir_todo(fn, X_test)
        media, p95 = medir_latencia(fn, X_test)
        acc = accuracy(probs, y_test)
        calidad, velocidad = acc >= acc_base - 0.02, p95 <= 20
        tamano = kb(ruta) <= limite_kb
        filas.append({
            "variante": nombre, "accuracy": round(acc * 100, 2),
            "delta_pp": round((acc - acc_base) * 100, 2),
            "misma_clase": int((probs.argmax(1) == probs_base.argmax(1)).sum()),
            "kb": round(kb(ruta), 1), "kb_gzip": round(kb_gzip(ruta), 1),
            "media_ms": round(media, 3), "p95_ms": round(p95, 3),
            "calidad": "si" if calidad else "NO", "velocidad": "si" if velocidad else "NO",
            "tamano": "si" if tamano else "NO",
            "cumple_3": "SI" if calidad and velocidad and tamano else "no"})

    tabla, tabla_poda = pd.DataFrame(filas), pd.DataFrame(poda).round(4)
    tabla.to_csv(EVIDENCIAS / "fase2_comparacion.csv", index=False)
    tabla_poda.to_csv(EVIDENCIAS / "fase2_poda.csv", index=False)
    print("=== RESULTADOS ===")
    print(f"Limites: accuracy >= {(acc_base - 0.02) * 100:.2f} | p95 <= 20 ms | KB <= {limite_kb:.1f}\n")
    print(tabla.iloc[:, :8].to_string(index=False))
    print()
    print(tabla[["variante", "calidad", "velocidad", "tamano", "cumple_3"]].to_string(index=False))
    print("\nDetalle de la poda (tamano en TFLite float32; 0.0 es el control):")
    print(tabla_poda.to_string(index=False))


if __name__ == "__main__":
    main()
