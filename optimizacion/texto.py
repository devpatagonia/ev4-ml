"""Normalización de texto compartida por entrenamiento e inferencia.

La función `estandarizar_texto` se registra como objeto serializable de Keras
para que la capa TextVectorization pueda guardarse dentro del archivo .keras
y reconstruirse al cargar el modelo (basta con importar este módulo antes de
llamar a `keras.models.load_model`).

Pasos:
1. Minúsculas.
2. Emojis frecuentes -> palabra equivalente ("😍" -> "emojiencanta"); el resto
   de símbolos gráficos se elimina. Así se conserva la carga emocional del
   emoji y el vocabulario queda dentro de la codificación de Windows (cp1252),
   requisito para guardar el modelo en cualquier equipo.
3. Eliminación de tildes y diéresis (los usuarios escriben "pesimo" o
   "pésimo" indistintamente; así ambas formas comparten el mismo token).
   La "ñ" se conserva porque cambia el significado (ano / año).
4. Eliminación de signos de puntuación, incluidos los de apertura del
   español (¡ ¿), que la estandarización por defecto de Keras no quita.
5. Colapso de espacios.
"""
import re
import unicodedata

import keras
import tensorflow as tf

_REEMPLAZOS_TILDES = [
    ("[áàäâ]", "a"),
    ("[éèëê]", "e"),
    ("[íìïî]", "i"),
    ("[óòöô]", "o"),
    ("[úùüû]", "u"),
]

EMOJIS = {
    "\U0001F60D": "emojiencanta",      # 😍
    "\U0001F970": "emojiencanta",      # 🥰
    "❤": "emojicorazon",          # ❤
    "\U0001F44C": "emojiok",           # 👌
    "\U0001F44D": "emojipulgararriba", # 👍
    "\U0001F44E": "emojipulgarabajo",  # 👎
    "\U0001F621": "emojienojo",        # 😡
    "\U0001F620": "emojienojo",        # 😠
    "\U0001F92C": "emojienojo",        # 🤬
    "\U0001F937": "emojiduda",         # 🤷
    "\U0001F610": "emojiindiferente",  # 😐
    "\U0001F60A": "emojifeliz",        # 😊
    "\U0001F600": "emojifeliz",        # 😀
    "\U0001F602": "emojirisa",         # 😂
    "\U0001F644": "emojifastidio",     # 🙄
    "\U0001F622": "emojitriste",       # 😢
    "\U0001F62D": "emojitriste",       # 😭
    "⭐": "emojiestrella",         # ⭐
    "\U0001F525": "emojifuego",        # 🔥
    "\U0001F4A9": "emojibasura",       # 💩
}
_SELECTOR_VARIACION = "️"
_UNION_ANCHO_CERO = "‍"
_TILDE_COMBINANTE = "̃"  # forma parte de la "ñ" en NFD


@keras.saving.register_keras_serializable(package="resenas")
def estandarizar_texto(texto):
    """Estandarización en TensorFlow (se ejecuta dentro del modelo)."""
    t = tf.strings.lower(texto, encoding="utf-8")
    for emoji, palabra in EMOJIS.items():
        t = tf.strings.regex_replace(t, emoji, f" {palabra} ")
    t = tf.strings.regex_replace(t, r"[\p{So}\x{FE0F}\x{200D}]", " ")
    for patron, reemplazo in _REEMPLAZOS_TILDES:
        t = tf.strings.regex_replace(t, patron, reemplazo)
    t = tf.strings.regex_replace(t, r"\p{P}", " ")
    t = tf.strings.regex_replace(t, r"\s+", " ")
    return tf.strings.strip(t)


def normalizar_python(texto: str) -> str:
    """Equivalente en Python puro, usado para detectar duplicados y medir
    solapamiento sin depender de TensorFlow."""
    t = texto.lower()
    for emoji, palabra in EMOJIS.items():
        t = t.replace(emoji, f" {palabra} ")
    t = "".join(" " if unicodedata.category(c) == "So"
                or c in (_SELECTOR_VARIACION, _UNION_ANCHO_CERO) else c for c in t)
    t = "".join(c for c in unicodedata.normalize("NFD", t)
                if unicodedata.category(c) != "Mn" or c == _TILDE_COMBINANTE)
    t = unicodedata.normalize("NFC", t)
    t = "".join(" " if unicodedata.category(c).startswith("P") else c for c in t)
    return re.sub(r"\s+", " ", t).strip()


def tokens(texto: str) -> list[str]:
    return normalizar_python(texto).split()
