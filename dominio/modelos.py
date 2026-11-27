"""dominio/modelos.py

Modelos de conversación con una interfaz común: ``preguntar(mensajes, ...) -> str``.

* ``ModeloLLM``: cliente HTTP de una API de chat compatible con OpenAI, con
  validación previa, reintentos con espera exponencial (429 / 5xx / red),
  streaming por consola y registro de tokens y coste en ``uso.csv``.
* ``ModeloReglas``: modelo "estático" de respuestas predefinidas, que sirve
  de línea base para comparar.

Configuración (archivo ``.env``, que NUNCA se sube al repositorio):

    LLM_API_KEY=sk-...
    LLM_API_URL=https://api.openai.com/v1/chat/completions   # opcional
    LLM_MODELO=gpt-4o-mini                                    # opcional
    LLM_PRECIO_ENTRADA_1K=0.0      # € por 1000 tokens de entrada (opcional)
    LLM_PRECIO_SALIDA_1K=0.008     # € por 1000 tokens de salida  (opcional)
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, TextIO

import httpx
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

try:  # python-dotenv: carga .env si existe (no sobrescribe variables ya definidas)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


# --------------------------------------------------------------------------- #
# Validación
# --------------------------------------------------------------------------- #
ROLES_VALIDOS = {"system", "user", "assistant"}


class PeticionInvalida(ValueError):
    """La petición no se envía porque fallaría (400) o no tiene sentido."""


def validar_peticion(mensajes: list[dict], max_tokens: int, temperature: float) -> None:
    """Comprueba la petición ANTES de gastar una llamada a la API."""
    if not isinstance(mensajes, list) or not mensajes:
        raise PeticionInvalida("La lista de mensajes está vacía")

    for i, m in enumerate(mensajes):
        if not isinstance(m, dict) or "role" not in m or "content" not in m:
            raise PeticionInvalida(f"Mensaje {i}: debe ser un dict con 'role' y 'content'")
        if m["role"] not in ROLES_VALIDOS:
            raise PeticionInvalida(f"Mensaje {i}: rol '{m['role']}' no válido {sorted(ROLES_VALIDOS)}")
        if not isinstance(m["content"], str) or not m["content"].strip():
            raise PeticionInvalida(f"Mensaje {i}: 'content' debe ser texto no vacío")
        if m["role"] == "system" and i != 0:
            raise PeticionInvalida("El mensaje 'system' solo puede ir en primera posición")

    # Tras un 'system' opcional, la conversación empieza por 'user' y termina en 'user'
    conversacion = mensajes[1:] if mensajes[0]["role"] == "system" else mensajes
    if not conversacion or conversacion[0]["role"] != "user":
        raise PeticionInvalida("El primer mensaje (tras 'system') debe ser de rol 'user'")
    if mensajes[-1]["role"] != "user":
        raise PeticionInvalida("El último mensaje debe ser de rol 'user'")

    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise PeticionInvalida("max_tokens debe ser un entero > 0")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise PeticionInvalida("temperature fuera de rango [0, 2]")


# --------------------------------------------------------------------------- #
# Reintentos
# --------------------------------------------------------------------------- #
def es_reintentable(exc: BaseException) -> bool:
    """Solo se reintenta lo transitorio: 429, 5xx y fallos de red/timeouts.

    Un 400/401/404 no mejora reintentando: se propaga al primer intento.
    """
    if isinstance(exc, httpx.HTTPStatusError):
        codigo = exc.response.status_code
        return codigo == 429 or 500 <= codigo < 600
    return isinstance(exc, httpx.TransportError)


# --------------------------------------------------------------------------- #
# Registro de uso
# --------------------------------------------------------------------------- #
CABECERA_CSV = [
    "timestamp", "modelo", "pregunta", "input_tokens", "output_tokens",
    "coste_eur", "latencia_s", "tokens_estimados",
]


def calcular_coste(input_tokens: int, output_tokens: int,
                   precio_entrada_1k: float, precio_salida_1k: float) -> float:
    """coste = tokens_entrada·p_in/1000 + tokens_salida·p_out/1000"""
    return input_tokens * precio_entrada_1k / 1000 + output_tokens * precio_salida_1k / 1000


def estimar_tokens(texto: str) -> int:
    """Aproximación (~4 caracteres por token) cuando la API no devuelve 'usage'."""
    return max(1, round(len(texto) / 4)) if texto else 0


# --------------------------------------------------------------------------- #
# Modelo LLM
# --------------------------------------------------------------------------- #
class ModeloLLM:
    """Cliente de chat con validación, reintentos, streaming y registro de uso."""

    def __init__(
        self,
        modelo: str | None = None,
        *,
        api_key: str | None = None,
        api_url: str | None = None,
        precio_entrada_1k: float | None = None,
        precio_salida_1k: float | None = None,
        ruta_csv: str | Path = "uso.csv",
        max_intentos: int = 5,
        espera_min: float = 1,
        espera_max: float = 10,
        timeout: float = 30,
        cliente: httpx.Client | None = None,
        salida: TextIO | None = None,
    ):
        self.modelo = modelo or os.getenv("LLM_MODELO", "gpt-4o-mini")
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        if not self.api_key:
            raise RuntimeError("Falta LLM_API_KEY: créala en .env (y comprueba que .env está en .gitignore)")
        self.api_url = api_url or os.getenv("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
        self.precio_entrada_1k = (precio_entrada_1k if precio_entrada_1k is not None
                                  else float(os.getenv("LLM_PRECIO_ENTRADA_1K", "0")))
        self.precio_salida_1k = (precio_salida_1k if precio_salida_1k is not None
                                 else float(os.getenv("LLM_PRECIO_SALIDA_1K", "0.008")))
        # Modelos que "razonan" gastan max_tokens pensando antes de responder:
        # LLM_REASONING_EFFORT=low reduce ese gasto. Vacío = no se envía.
        self.reasoning_effort = os.getenv("LLM_REASONING_EFFORT") or None
        self.ruta_csv = Path(ruta_csv)
        self.salida = salida or sys.stdout
        self._cliente = cliente or httpx.Client(timeout=timeout)
        self._reintentos = Retrying(
            retry=retry_if_exception(es_reintentable),
            wait=wait_exponential(multiplier=1, min=espera_min, max=espera_max),
            stop=stop_after_attempt(max_intentos),
            reraise=True,  # al agotar intentos se ve el error HTTP real, no RetryError
        )
        self.ultimo_uso: dict | None = None

    # -- API pública --------------------------------------------------------
    def preguntar(self, mensajes: list[dict], max_tokens: int = 150,
                  temperature: float = 0.7) -> str:
        """Envía la conversación, imprime la respuesta en streaming y la devuelve."""
        partes: list[str] = []
        for texto in self.preguntar_stream(mensajes, max_tokens, temperature):
            partes.append(texto)
            print(texto, end="", flush=True, file=self.salida)
        print(file=self.salida)
        return "".join(partes)

    def preguntar_stream(self, mensajes: list[dict], max_tokens: int = 150,
                         temperature: float = 0.7) -> Iterator[str]:
        """Devuelve un generador de fragmentos de texto (para interfaces web).

        La validación y la conexión (con reintentos) se hacen YA, antes de
        devolver el generador, así los errores salen antes de pintar nada.
        Al agotar el generador se registra el uso en el CSV y en ``ultimo_uso``.
        """
        validar_peticion(mensajes, max_tokens, temperature)
        payload = {
            "model": self.modelo,
            "messages": mensajes,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},  # tokens reales en el último chunk
        }
        if self.reasoning_effort:  # solo modelos de razonamiento (gpt-oss, o-series...)
            payload["reasoning_effort"] = self.reasoning_effort

        inicio = time.perf_counter()
        resp = self._reintentos(self._abrir_stream, payload)
        return self._generar(resp, mensajes, inicio)

    def _generar(self, resp: httpx.Response, mensajes: list[dict], inicio: float) -> Iterator[str]:
        partes: list[str] = []
        usage = None
        try:
            for texto, uso_chunk in self._leer_sse(resp.iter_lines()):
                if texto:
                    partes.append(texto)
                    yield texto
                if uso_chunk:
                    usage = uso_chunk
        finally:
            resp.close()
        latencia = time.perf_counter() - inicio
        self._registrar(mensajes, "".join(partes), usage, latencia)

    def cerrar(self) -> None:
        self._cliente.close()

    # -- Internos -----------------------------------------------------------
    def _abrir_stream(self, payload: dict) -> httpx.Response:
        """Abre la conexión en modo stream; lanza HTTPStatusError si el código no es 2xx."""
        peticion = self._cliente.build_request(
            "POST", self.api_url, json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        resp = self._cliente.send(peticion, stream=True)
        if resp.status_code >= 400:
            resp.read()   # cargar el cuerpo para que el error sea legible
            resp.close()
            raise httpx.HTTPStatusError(
                f"Error {resp.status_code} de {self.api_url} (modelo '{self.modelo}'). "
                f"Respuesta del servidor: {resp.text[:500]}",
                request=peticion, response=resp,
            )
        return resp

    @staticmethod
    def _leer_sse(lineas: Iterable[str]):
        """Parsea Server-Sent Events: 'data: {json}' ... 'data: [DONE]'."""
        for linea in lineas:
            linea = linea.strip()
            if not linea.startswith("data:"):
                continue  # líneas vacías, comentarios ':' o 'event:'
            datos = linea[len("data:"):].strip()
            if datos == "[DONE]":
                break
            chunk = json.loads(datos)
            texto = ""
            for choice in chunk.get("choices") or []:
                texto += (choice.get("delta") or {}).get("content") or ""
            yield texto, chunk.get("usage")

    def _registrar(self, mensajes: list[dict], respuesta: str,
                   usage: dict | None, latencia: float) -> None:
        if usage:
            tin = int(usage.get("prompt_tokens", 0))
            tout = int(usage.get("completion_tokens", 0))
            estimado = False
        else:  # el proveedor no devolvió 'usage': estimación marcada como tal
            tin = estimar_tokens(" ".join(m["content"] for m in mensajes))
            tout = estimar_tokens(respuesta)
            estimado = True
        coste = calcular_coste(tin, tout, self.precio_entrada_1k, self.precio_salida_1k)
        pregunta = next(m["content"] for m in reversed(mensajes) if m["role"] == "user")

        self.ultimo_uso = {"input_tokens": tin, "output_tokens": tout,
                           "coste_eur": coste, "latencia_s": latencia, "tokens_estimados": estimado}
        nuevo = not self.ruta_csv.exists() or self.ruta_csv.stat().st_size == 0
        with self.ruta_csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if nuevo:
                w.writerow(CABECERA_CSV)
            w.writerow([
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                self.modelo, pregunta, tin, tout, f"{coste:.6f}", f"{latencia:.3f}", estimado,
            ])


# --------------------------------------------------------------------------- #
# Modelo de reglas (línea base)
# --------------------------------------------------------------------------- #
class ModeloReglas:
    """Modelo estático: respuestas predefinidas por palabra clave.

    Misma interfaz que ModeloLLM, sin red, sin coste y determinista.
    Se usa como ``ModeloReglas.preguntar(mensajes)`` sin instanciar.
    """

    modelo = "reglas"
    RESPUESTAS: dict[tuple[str, ...], str] = {
        ("hola", "buenas"): "¡Hola! Soy un modelo de reglas. ¿En qué puedo ayudarte?",
        ("token",): "Un token es un fragmento de texto (palabra o subpalabra) que procesa el modelo.",
        ("bpe", "byte pair"): "BPE fusiona iterativamente el par de símbolos más frecuente para crear el vocabulario.",
        ("softmax",): "Softmax convierte logits en probabilidades: exp(z_i) / Σ exp(z_j).",
        ("temperatura", "temperature"): "La temperatura divide los logits: <1 concentra, >1 aplana la distribución.",
        ("diferencia",): "Top-k fija cuántos tokens se consideran (k); top-p fija la probabilidad "
                         "acumulada (p), así que el número de candidatos varía en cada paso.",
        ("top-p", "top p", "nucleus"): "Top-p muestrea del menor conjunto cuya probabilidad acumulada supera p.",
        ("top-k", "top k"): "Top-k muestrea solo entre los k tokens más probables.",
        ("capital", "francia"): "La capital de Francia es París.",
        ("python",): "Python es un lenguaje de programación interpretado y de propósito general.",
    }
    RESPUESTA_DEFECTO = "No tengo una regla para esa pregunta."

    @staticmethod
    def preguntar(mensajes: list[dict], max_tokens: int = 150, temperature: float = 0.7) -> str:
        validar_peticion(mensajes, max_tokens, temperature)
        pregunta = mensajes[-1]["content"].lower()
        for claves, respuesta in ModeloReglas.RESPUESTAS.items():
            if any(c in pregunta for c in claves):
                return respuesta
        return ModeloReglas.RESPUESTA_DEFECTO

    @staticmethod
    def preguntar_stream(mensajes: list[dict], max_tokens: int = 150,
                         temperature: float = 0.7) -> Iterator[str]:
        """Misma interfaz que ModeloLLM.preguntar_stream (un único fragmento)."""
        return iter([ModeloReglas.preguntar(mensajes, max_tokens, temperature)])
