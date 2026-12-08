"""Prueba el servicio en ejecucion con los 33 comentarios propios del examen de
la Ev. 3 y compara cada respuesta con la que dio entonces el modelo original."""
import csv
import json
import sys
from pathlib import Path

import httpx

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
RAIZ = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(errors="replace")

with open(RAIZ / "datos" / "examen_propio_predicciones.csv", encoding="utf-8-sig", newline="") as f:
    comentarios = list(csv.DictReader(f))

resultados = []
with httpx.Client(base_url=URL, timeout=10) as cliente:
    print("GET /salud ->", cliente.get("/salud").json(), "\n")
    for c in comentarios:
        r = cliente.post("/clasificar", json={"texto": c["comentario"]}).raise_for_status().json()
        resultados.append({"comentario": c["comentario"], "esperada": c["categoria_esperada"],
                           "ev3": c["categoria_predicha"], **r})
        print(c["comentario"])
        print(f"   esperada={c['categoria_esperada']} | Ev. 3={c['categoria_predicha']} | "
              f"servicio={r['clase']} {r['probabilidades']}")

    print("\nEntradas invalidas:")
    for nombre, cuerpo in [("vacio", {"texto": ""}), ("solo espacios", {"texto": "   "}),
                           ("solo signos", {"texto": "!!! ..."}), ("sin campo texto", {}),
                           ("mas de 1000 caracteres", {"texto": "a" * 1001})]:
        r = cliente.post("/clasificar", json=cuerpo)
        detalle = r.json()["detail"]
        print(f"   {nombre:<23} -> {r.status_code} "
              f"{detalle if isinstance(detalle, str) else detalle[0]['msg']}")

aciertos = sum(r["clase"] == r["esperada"] for r in resultados)
iguales = sum(r["clase"] == r["ev3"] for r in resultados)
print(f"\nAciertos: {aciertos} de {len(resultados)} | Misma clase que en la Ev. 3: "
      f"{iguales} de {len(resultados)}")
(RAIZ / "evidencias" / "fase4_servicio.json").write_text(
    json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
