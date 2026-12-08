"""Convierte texto en ids igual que el TextVectorization del entrenamiento,
sin depender de TensorFlow. Replica estandarizar_texto() de la Ev. 3."""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

LARGO = 40
RELLENO, DESCONOCIDA = 0, 1

# Cada simbolo se escribe con su codigo Unicode
EMOJIS = {
    "\U0001F60D": "emojiencanta", "\U0001F970": "emojiencanta",
    "\U00002764": "emojicorazon", "\U0001F44C": "emojiok",
    "\U0001F44D": "emojipulgararriba", "\U0001F44E": "emojipulgarabajo",
    "\U0001F621": "emojienojo", "\U0001F620": "emojienojo", "\U0001F92C": "emojienojo",
    "\U0001F937": "emojiduda", "\U0001F610": "emojiindiferente",
    "\U0001F60A": "emojifeliz", "\U0001F600": "emojifeliz",
    "\U0001F602": "emojirisa", "\U0001F644": "emojifastidio",
    "\U0001F622": "emojitriste", "\U0001F62D": "emojitriste",
    "\U00002B50": "emojiestrella", "\U0001F525": "emojifuego", "\U0001F4A9": "emojibasura",
}
# Quita tildes y dieresis de las vocales; la enie se conserva
TILDES = str.maketrans("áàäâéèëêíìïîóòöôúùüû", "aaaaeeeeiiiioooouuuu")
ESPACIOS = re.compile(r"[ \t\n\r\f\v]+")  # solo espacios ASCII, como TensorFlow


def _es_simbolo(c):
    return (c in "\U0000FE0F\U0000200D" or unicodedata.category(c) == "So"
            or unicodedata.category(c).startswith("P"))


def separar_palabras(texto):
    t = texto.lower()
    for emoji, palabra in EMOJIS.items():
        t = t.replace(emoji, f" {palabra} ")
    t = t.translate(TILDES)
    t = "".join(" " if _es_simbolo(c) else c for c in t)
    return [p for p in ESPACIOS.split(t) if p]


class Vectorizador:
    def __init__(self, ruta):
        vocabulario = json.loads(Path(ruta).read_text(encoding="utf-8"))
        self.indice = {palabra: i for i, palabra in enumerate(vocabulario)}

    def ids(self, texto):
        """Lista de ids sin relleno; las palabras fuera del vocabulario valen 1."""
        return [self.indice.get(p, DESCONOCIDA) for p in separar_palabras(texto)][:LARGO]

    def __call__(self, texto):
        ids = self.ids(texto)
        return np.array([ids + [RELLENO] * (LARGO - len(ids))], dtype=np.int32)
