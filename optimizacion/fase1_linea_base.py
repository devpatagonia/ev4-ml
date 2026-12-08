"""Fase 1: linea base del modelo de la Ev. 3 y referencia TFLite float32."""
from comun import (EVIDENCIAS, MODELO_BASE, MODELOS, RAIZ, accuracy, cargar_modelo,
                   cargar_split, cargar_tflite, convertir_tflite, guardar_json, kb,
                   kb_gzip, medir_latencia, predecir_todo, tf)

ACCURACY_EV3 = 0.6744  # valor informado en la Evaluacion 3

completo, vectorizador, red = cargar_modelo()
textos, X_test, y_test = cargar_split("test", vectorizador)

# 1. El modelo debe reproducir el accuracy de la Ev. 3 antes de continuar
probs_completo = completo.predict(tf.constant([[t] for t in textos]), verbose=0)
probs_base = red.predict(X_test, verbose=0)
acc_base = accuracy(probs_base, y_test)
assert (probs_completo.argmax(1) == probs_base.argmax(1)).all(), "La red separada no coincide"
assert abs(acc_base - ACCURACY_EV3) < 0.0005, f"No reproduce la Ev. 3: {acc_base:.4f}"

# 2. Vocabulario para el servicio (la posicion en la lista es el id)
vocabulario = [str(p) for p in vectorizador.get_vocabulary()]
guardar_json(vocabulario, RAIZ / "servicio" / "vocabulario.json")

# 3. Referencia de tamano: TFLite float32 sin optimizar
ruta_f32 = MODELOS / "modelo_f32.tflite"
convertir_tflite(red, ruta_f32)
tflite_f32 = cargar_tflite(ruta_f32)
probs_f32 = predecir_todo(tflite_f32, X_test)

# 4. Mediciones. Keras se mide compilado con tf.function: llamarlo sin compilar es
#    mucho mas lento y exageraria la mejora de las otras variantes.
red_compilada = tf.function(lambda x: red(x, training=False))
filas = []
for nombre, ruta, probs, fn in [
    ("Base (.keras)", MODELO_BASE, probs_base, lambda x: red_compilada(tf.constant(x)).numpy()),
    ("TFLite float32", ruta_f32, probs_f32, tflite_f32),
]:
    media, p95 = medir_latencia(fn, X_test)
    filas.append({"variante": nombre, "accuracy": accuracy(probs, y_test), "kb": kb(ruta),
                  "kb_gzip": kb_gzip(ruta), "media_ms": media, "p95_ms": p95})

iguales = int((probs_f32.argmax(1) == probs_base.argmax(1)).sum())
guardar_json({"parametros": red.count_params(), "vocabulario": len(vocabulario),
              "n_test": len(y_test), "tflite_misma_clase": iguales,
              "mediciones": filas}, EVIDENCIAS / "fase1_linea_base.json")

print(f"\nReproduce la Ev. 3: {acc_base:.2%} ({round(acc_base * len(y_test))} de {len(y_test)})")
print(f"Parametros: {red.count_params():,} | Vocabulario: {len(vocabulario)}")
print(f"TFLite float32 predice la misma clase que Keras: {iguales} de {len(y_test)}\n")
print(f"{'Variante':<16}{'Accuracy':>9}{'KB':>9}{'gzip KB':>9}{'Media ms':>10}{'p95 ms':>9}")
for f in filas:
    print(f"{f['variante']:<16}{f['accuracy']:>9.2%}{f['kb']:>9.1f}{f['kb_gzip']:>9.1f}"
          f"{f['media_ms']:>10.3f}{f['p95_ms']:>9.3f}")
print(f"\nAccuracy minimo aceptable: {acc_base - 0.02:.2%}")
print(f"Tamano maximo aceptable: {kb(ruta_f32) / 2:.1f} KB")
