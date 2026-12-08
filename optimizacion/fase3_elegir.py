"""Fase 3: copia la variante elegida a la carpeta del servicio."""
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ELEGIDA = "modelo_int8_rr.onnx"  # ONNX int8 con rango reducido

destino = RAIZ / "servicio" / "modelo.onnx"
shutil.copyfile(RAIZ / "modelos" / ELEGIDA, destino)
print(f"{ELEGIDA} -> servicio/modelo.onnx ({destino.stat().st_size / 1024:.1f} KB)")
