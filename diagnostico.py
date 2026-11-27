"""Comprueba la configuración del .env sin mostrar la clave.

Uso:  python diagnostico.py
"""
import os

import httpx
from dotenv import load_dotenv

load_dotenv(override=True)
clave = os.getenv("LLM_API_KEY") or ""
url = os.getenv("LLM_API_URL") or ""
modelo = os.getenv("LLM_MODELO") or ""

# repr() muestra espacios o comillas ocultos; de la clave solo el inicio y la longitud
print("URL:    ", repr(url))
print("Modelo: ", repr(modelo))
print("Clave:  ", repr(clave[:4] + "..."), "longitud", len(clave),
      "| tiene espacios:", " " in clave, "| tiene comillas:", '"' in clave or "'" in clave)

cabeceras = {"Authorization": f"Bearer {clave}"}

print("\n--- Modelos disponibles para tu clave ---")
r = httpx.get(url.replace("/chat/completions", "/models"), headers=cabeceras, timeout=30)
print("Código:", r.status_code)
if r.status_code == 200:
    ids = sorted(m["id"] for m in r.json().get("data", []))
    print("\n".join(ids))
    print("¿Tu modelo está en la lista?", modelo in ids)
else:
    print(r.text[:500])

print("\n--- Petición de prueba (sin streaming) ---")
r = httpx.post(url, headers=cabeceras, timeout=30, json={
    "model": modelo, "max_tokens": 20,
    "messages": [{"role": "user", "content": "Di hola"}],
})
print("Código:", r.status_code)
print(r.text[:500])
