"""Fase 4: comprueba que el vectorizador del servicio (sin TensorFlow) entrega
los mismos ids que el TextVectorization original."""
import sys

import numpy as np

from comun import EVIDENCIAS, RAIZ, cargar_modelo, cargar_split, guardar_json, tf

sys.path.insert(0, str(RAIZ / "servicio"))
from vectorizador import Vectorizador  # noqa: E402

CASOS = [
    "¡Excelente! ¿Quién diría que llegaría tan rápido?",
    "PÉSIMO servicio, LLEGÓ ROTO...",
    "pesimo servicio, llego roto",
    "El diseño es muy bonito; el año pasado compré otro.",
    "Pingüino, vergüenza, averigüé",
    "bueno,bonito,barato",
    "calidad/precio: 10-10 (100% recomendado) $5.000",
    "«Cumple» lo básico — nada especial…",
    "me encanta \U0001F60D\U0001F60D llegó perfecto \U00002764\U0000FE0F",
    "malísimo \U0001F621\U0001F44E nunca más",
    "cohete \U0001F680 sin palabra asociada",
    "  espacios\t\ty\nsaltos   de línea  ",
    "palabra " * 60,
    "xyzabc qwerty",
    "!!! ... ???",
    "",
]

sys.stdout.reconfigure(errors="replace")
_, original, _ = cargar_modelo()
servicio = Vectorizador(RAIZ / "servicio" / "vocabulario.json")
resumen = {}
for nombre in ("test", "train", "validacion"):
    textos, X, _ = cargar_split(nombre, original)
    iguales = sum(np.array_equal(servicio(t)[0], x) for t, x in zip(textos, X))
    resumen[nombre] = f"{iguales} de {len(textos)}"
    print(f"{nombre:<11} ids identicos: {resumen[nombre]}")

print("\nCasos con tildes, signos y emojis:")
X = original(tf.constant(CASOS)).numpy()
fallas = 0
for texto, x in zip(CASOS, X):
    igual = np.array_equal(servicio(texto)[0], x)
    fallas += not igual
    print(f"  {'OK   ' if igual else 'FALLA'} {texto[:60]!r}")
resumen["casos_especiales"] = f"{len(CASOS) - fallas} de {len(CASOS)}"
guardar_json(resumen, EVIDENCIAS / "fase4_vectorizado.json")
print(f"\nCasos especiales identicos: {resumen['casos_especiales']}")
