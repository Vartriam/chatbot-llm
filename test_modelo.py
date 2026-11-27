"""Tests sin red: la API se simula con httpx.MockTransport.

Ejecutar:  python -m unittest test_modelo.py -v
"""
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from dominio.modelos import ModeloLLM, ModeloReglas, PeticionInvalida, calcular_coste

PREGUNTA = [{"role": "user", "content": "¿Qué es un token?"}]


def cuerpo_sse(trozos, usage=None):
    lineas = []
    for t in trozos:
        lineas.append("data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": t}}]}))
        lineas.append("")
    if usage:
        lineas.append("data: " + json.dumps({"choices": [], "usage": usage}))
        lineas.append("")
    lineas += ["data: [DONE]", ""]
    return "\n".join(lineas)


def crear_modelo(handler, ruta_csv):
    return ModeloLLM(
        "modelo-test", api_key="clave-falsa", api_url="https://api.test/v1/chat/completions",
        precio_entrada_1k=0.002, precio_salida_1k=0.008, ruta_csv=ruta_csv,
        espera_min=0, espera_max=0,  # sin esperas reales en los tests
        cliente=httpx.Client(transport=httpx.MockTransport(handler)),
        salida=io.StringIO(),
    )


class TestModeloLLM(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.csv = Path(self.tmp.name) / "uso.csv"

    def tearDown(self):
        self.tmp.cleanup()

    # (a) validación: no se llega a enviar nada
    def test_mensaje_vacio_lanza_excepcion(self):
        llamadas = []
        m = crear_modelo(lambda req: llamadas.append(req) or httpx.Response(200), self.csv)
        casos = [
            ([], 150, 0.7),
            ([{"role": "user", "content": "   "}], 150, 0.7),
            ([{"role": "assistant", "content": "hola"}], 150, 0.7),
            ([{"role": "robot", "content": "hola"}], 150, 0.7),
            (PREGUNTA, 0, 0.7),
            (PREGUNTA, 150, 2.5),
        ]
        for mensajes, mt, temp in casos:
            with self.subTest(mensajes=mensajes, max_tokens=mt, temperature=temp):
                with self.assertRaises(PeticionInvalida):
                    m.preguntar(mensajes, max_tokens=mt, temperature=temp)
        self.assertEqual(llamadas, [])

    def test_system_inicial_es_valido(self):
        m = crear_modelo(lambda req: httpx.Response(200, text=cuerpo_sse(["ok"])), self.csv)
        r = m.preguntar([{"role": "system", "content": "Sé breve"}] + PREGUNTA)
        self.assertEqual(r, "ok")

    # streaming + (b) registro en CSV con tokens y coste
    def test_streaming_y_registro_csv(self):
        usage = {"prompt_tokens": 12, "completion_tokens": 250, "total_tokens": 262}

        def handler(req):
            payload = json.loads(req.content)
            self.assertTrue(payload["stream"])
            self.assertEqual(req.headers["Authorization"], "Bearer clave-falsa")
            return httpx.Response(200, text=cuerpo_sse(["Un ", "token ", "es..."], usage))

        m = crear_modelo(handler, self.csv)
        respuesta = m.preguntar(PREGUNTA)
        self.assertEqual(respuesta, "Un token es...")
        self.assertIn("Un token es...", m.salida.getvalue())

        m.preguntar(PREGUNTA)  # segunda llamada: no debe repetir la cabecera
        with self.csv.open(encoding="utf-8") as f:
            filas = list(csv.DictReader(f))
        self.assertEqual(len(filas), 2)
        fila = filas[0]
        self.assertEqual(fila["pregunta"], "¿Qué es un token?")
        self.assertEqual(int(fila["input_tokens"]), 12)
        self.assertEqual(int(fila["output_tokens"]), 250)
        esperado = 12 * 0.002 / 1000 + 250 * 0.008 / 1000
        self.assertAlmostEqual(float(fila["coste_eur"]), esperado, places=6)
        self.assertEqual(fila["tokens_estimados"], "False")

    def test_preguntar_stream_para_interfaz_web(self):
        usage = {"prompt_tokens": 5, "completion_tokens": 3}
        m = crear_modelo(lambda req: httpx.Response(200, text=cuerpo_sse(["Ho", "la"], usage)), self.csv)
        trozos = list(m.preguntar_stream(PREGUNTA))
        self.assertEqual(trozos, ["Ho", "la"])
        self.assertEqual(m.ultimo_uso["output_tokens"], 3)   # registrado al terminar
        self.assertTrue(self.csv.exists())

    def test_preguntar_stream_valida_antes_de_devolver(self):
        m = crear_modelo(lambda req: httpx.Response(200), self.csv)
        with self.assertRaises(PeticionInvalida):
            m.preguntar_stream([])   # falla ya, sin iterar

    def test_sin_usage_estima_y_lo_marca(self):
        m = crear_modelo(lambda req: httpx.Response(200, text=cuerpo_sse(["abcdefgh"])), self.csv)
        m.preguntar(PREGUNTA)
        self.assertTrue(m.ultimo_uso["tokens_estimados"])
        self.assertEqual(m.ultimo_uso["output_tokens"], 2)

    # (c) reintentos
    def test_429_se_reintenta_hasta_exito(self):
        intentos = []

        def handler(req):
            intentos.append(1)
            if len(intentos) < 3:
                return httpx.Response(429, json={"error": "rate limit"})
            return httpx.Response(200, text=cuerpo_sse(["ok"]))

        r = crear_modelo(handler, self.csv).preguntar(PREGUNTA)
        self.assertEqual(r, "ok")
        self.assertEqual(len(intentos), 3)

    def test_429_persistente_agota_5_intentos(self):
        intentos = []
        m = crear_modelo(lambda req: intentos.append(1) or httpx.Response(429), self.csv)
        with self.assertRaises(httpx.HTTPStatusError) as ctx:
            m.preguntar(PREGUNTA)
        self.assertEqual(ctx.exception.response.status_code, 429)
        self.assertEqual(len(intentos), 5)
        self.assertFalse(self.csv.exists())  # nada que registrar

    def test_400_no_se_reintenta(self):
        intentos = []
        m = crear_modelo(lambda req: intentos.append(1) or httpx.Response(400), self.csv)
        with self.assertRaises(httpx.HTTPStatusError):
            m.preguntar(PREGUNTA)
        self.assertEqual(len(intentos), 1)

    def test_sin_clave_falla_claro(self):
        import os
        guardada = os.environ.pop("LLM_API_KEY", None)
        try:
            with self.assertRaises(RuntimeError):
                ModeloLLM()
        finally:
            if guardada is not None:
                os.environ["LLM_API_KEY"] = guardada

    def test_formula_coste(self):
        self.assertAlmostEqual(calcular_coste(0, 1000, 0, 0.008), 0.008)


class TestModeloReglas(unittest.TestCase):
    def test_respuesta_predefinida(self):
        r = ModeloReglas.preguntar([{"role": "user", "content": "¿Qué es softmax?"}])
        self.assertIn("exp", r)

    def test_respuesta_por_defecto(self):
        r = ModeloReglas.preguntar([{"role": "user", "content": "¿Quién ganó el mundial de 1930?"}])
        self.assertEqual(r, ModeloReglas.RESPUESTA_DEFECTO)

    def test_valida_igual_que_llm(self):
        with self.assertRaises(PeticionInvalida):
            ModeloReglas.preguntar([])


if __name__ == "__main__":
    unittest.main()
