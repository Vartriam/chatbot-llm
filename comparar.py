"""Ejercicio 4: hace las mismas 10 preguntas a ModeloLLM y a ModeloReglas,
guarda las respuestas en listas y genera comparacion.csv.

Uso:  python comparar.py
"""
import csv
import time

from dominio.modelos import ModeloLLM, ModeloReglas

PREGUNTAS = [
    "Hola, ¿quién eres?",
    "¿Qué es un token?",
    "Explica BPE en una frase.",
    "¿Qué hace la función softmax?",
    "¿Qué efecto tiene la temperatura al generar texto?",
    "¿Qué es el muestreo top-k?",
    "¿En qué se diferencia top-p de top-k?",
    "¿Cuál es la capital de Francia?",
    "¿Para qué sirve Python?",
    "Resume en una frase qué es un modelo de lenguaje.",
]


def ejecutar(modelo, nombre):
    respuestas, tiempos = [], []
    for p in PREGUNTAS:
        print(f"\n[{nombre}] {p}")
        t0 = time.perf_counter()
        r = modelo.preguntar([{"role": "user", "content": p}], max_tokens=600, temperature=0.3)
        tiempos.append(time.perf_counter() - t0)
        if nombre == "reglas":
            print(r)
        respuestas.append(r)
    return respuestas, tiempos


def main():
    llm = ModeloLLM()
    resp_llm, t_llm = ejecutar(llm, "llm")
    llm.cerrar()
    resp_reglas, t_reglas = ejecutar(ModeloReglas, "reglas")

    with open("comparacion.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pregunta", "respuesta_llm", "t_llm_s", "respuesta_reglas", "t_reglas_s"])
        for fila in zip(PREGUNTAS, resp_llm, t_llm, resp_reglas, t_reglas):
            w.writerow([fila[0], fila[1], f"{fila[2]:.3f}", fila[3], f"{fila[4]:.6f}"])

    sin_regla = sum(r == ModeloReglas.RESPUESTA_DEFECTO for r in resp_reglas)
    print("\n=== Resumen ===")
    print(f"Tiempo medio LLM:    {sum(t_llm) / len(t_llm):.2f} s")
    print(f"Tiempo medio reglas: {sum(t_reglas) / len(t_reglas) * 1000:.3f} ms")
    print(f"Preguntas sin regla: {sin_regla}/{len(PREGUNTAS)}")
    print("Detalle en comparacion.csv; tokens y coste del LLM en uso.csv")


if __name__ == "__main__":
    main()
