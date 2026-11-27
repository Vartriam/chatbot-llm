# Actividad · Cliente LLM en `dominio/modelos.py`

Cliente de chat para una API compatible con OpenAI. El proyecto valida cada petición antes de enviarla,
reintenta los errores temporales, muestra la respuesta en streaming y registra los tokens y el coste.
También incluye un modelo de reglas como línea base para comparar.

## Estructura

```
app.py               interfaz web del chatbot (Streamlit)
dominio/modelos.py   ModeloLLM, ModeloReglas, validación, reintentos y registro de uso
comparar.py          10 preguntas a ambos modelos → comparacion.csv (ejercicio 4)
test_modelo.py       14 tests sin red (la API se simula con httpx.MockTransport)
diagnostico.py       comprueba .env, URL, modelo y clave sin mostrar la clave
CONCLUSIONES.md      5 conclusiones con los datos medidos (ejercicio 5)
.env.example         plantilla de configuración (el .env real NO se sube)
```

## Instalación

Requisitos: Python 3.10 o superior. Los comandos son para Windows (PowerShell); en Mac/Linux, usa
`python3` y `source .venv/bin/activate`.

```powershell
git clone https://github.com/<tu-usuario>/<tu-repo>.git
cd <tu-repo>
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edita `.env` con tu clave. Ejemplo con Groq (tiene plan gratuito; la clave se crea en console.groq.com/keys):

```
LLM_API_KEY=gsk_...
LLM_API_URL=https://api.groq.com/openai/v1/chat/completions
LLM_MODELO=openai/gpt-oss-20b
LLM_REASONING_EFFORT=low
LLM_PRECIO_ENTRADA_1K=0
LLM_PRECIO_SALIDA_1K=0.008
```

`LLM_REASONING_EFFORT` solo es necesario con modelos que razonan antes de responder, como gpt-oss.
Sin él, el razonamiento consume `max_tokens` y algunas respuestas salen vacías.

## Chatbot web

```powershell
streamlit run app.py
```

Se abre en el navegador (http://localhost:8501). Funciones:

- **Estilo tipo WhatsApp**: burbujas, hora en cada mensaje, ✓✓ gris al enviar que pasa a azul cuando el bot responde, y estado "escribiendo…" en la cabecera mientras genera la respuesta.
- **Conversación con memoria**: el modelo recuerda los últimos N mensajes (configurable).
- **Streaming**: la respuesta aparece mientras se genera.
- **Selector de motor**: LLM o modelo de reglas, para compararlos en la misma pantalla.
- **Ajustes en vivo**: instrucciones del sistema, temperatura, tokens máximos y memoria.
- **Métricas**: tokens, coste y latencia de cada respuesta, y totales de la sesión en la barra lateral.
- **Herramientas**: botón de nueva conversación, descarga de la conversación en JSON y preguntas sugeridas para empezar.
- **Errores visibles**: los errores de la API o de validación se muestran en la página sin romper la conversación.

![Chatbot](docs/chatbot.png)

## Ejecución y ejemplos de salida

### 1. Tests (no necesitan clave)

```powershell
python -m unittest test_modelo.py -v
```
```
test_400_no_se_reintenta ... ok
test_429_persistente_agota_5_intentos ... ok
test_429_se_reintenta_hasta_exito ... ok
test_formula_coste ... ok
test_mensaje_vacio_lanza_excepcion ... ok
...
Ran 14 tests in 0.026s

OK
```

Cubren: (a) las excepciones de validación sin llegar a enviar nada, (b) el streaming y la fila de
`uso.csv` con el coste correcto, (c) los reintentos (429 → 3 intentos y éxito; 429 persistente →
5 intentos; 400 → sin reintento).

### 2. Una pregunta con streaming

```powershell
python -c "from dominio.modelos import ModeloLLM; ModeloLLM().preguntar([{'role':'user','content':'Hola, preséntate en una frase'}])"
```
```
Soy ChatGPT, un modelo de lenguaje creado por OpenAI diseñado para ayudarte a encontrar información, resolver dudas y generar ideas.
```

El texto aparece poco a poco. El modelo dice ser "ChatGPT", aunque es `gpt-oss-20b` ejecutado en Groq
(se comenta en `CONCLUSIONES.md`).

### 3. Validación previa

```powershell
python -c "from dominio.modelos import ModeloLLM; ModeloLLM().preguntar([])"
```
```
dominio.modelos.PeticionInvalida: La lista de mensajes está vacía
```

### 4. Comparación LLM vs reglas

```powershell
python comparar.py
```
```
[llm] ¿Cuál es la capital de Francia?
La capital de Francia es París.
...
[reglas] Resume en una frase qué es un modelo de lenguaje.
No tengo una regla para esa pregunta.

=== Resumen ===
Tiempo medio LLM:    0.66 s
Tiempo medio reglas: 0.020 ms
Preguntas sin regla: 1/10
Detalle en comparacion.csv; tokens y coste del LLM en uso.csv
```

Extracto de `uso.csv`:

```csv
timestamp,modelo,pregunta,input_tokens,output_tokens,coste_eur,latencia_s,tokens_estimados
2026-11-27T00:18:44+00:00,openai/gpt-oss-20b,"Hola, ¿quién eres?",78,57,0.000456,0.495,False
2026-11-27T00:18:45+00:00,openai/gpt-oss-20b,¿Qué es un token?,76,600,0.004800,0.756,False
2026-11-27T00:18:49+00:00,openai/gpt-oss-20b,¿Cuál es la capital de Francia?,79,21,0.000168,0.228,False
```

El coste es `input_tokens × p_in / 1000 + output_tokens × p_out / 1000`. Por ejemplo,
600 × 0,008 / 1000 = 0,0048 €.

`tokens_estimados=False` indica que el proveedor ha devuelto el recuento real de tokens.

## Decisiones de diseño

| Aspecto | Decisión |
|---|---|
| Streaming | `client.send(..., stream=True)` y parser SSE (`data: ...` / `data: [DONE]`) |
| Reintentos | `tenacity` con espera exponencial y hasta 5 intentos; solo 429, 5xx y errores de red (un 400 no mejora reintentando) |
| Errores | El mensaje del servidor se incluye en la excepción (por ejemplo, `model_not_found`) |
| Tokens | Reales vía `stream_options.include_usage`; si faltan, se estiman y se marca en el CSV |
| Validación | Roles válidos, `system` solo en primera posición, empieza y termina en `user`, `max_tokens > 0`, `0 ≤ temperature ≤ 2` |
| Interfaz común | `preguntar(mensajes) -> str` en ambos modelos, para que sean intercambiables |

## Si se bloquea

| Síntoma | Solución |
|---|---|
| `RuntimeError: Falta LLM_API_KEY` | No existe `.env`, se llama `.env.txt` o ejecutas desde otra carpeta |
| `ModuleNotFoundError: httpx` | Activa el entorno: `.venv\Scripts\activate` |
| `401` | La clave es incorrecta |
| `404 model_not_found` | Ese modelo no está disponible para tu cuenta: `python diagnostico.py` lista los que sí lo están |
| Respuestas vacías o cortadas | Añade `LLM_REASONING_EFFORT=low` o sube `max_tokens` |
| `429` tras varios intentos | Has superado el límite del plan: espera y repite |

## Estado de los ejercicios

| Paso | Estado |
|---|---|
| 1. Dependencias | ✅ |
| 2. `.env` y streaming | ✅ |
| 3. 10 preguntas y `uso.csv` | ✅ |
| 4. `ModeloReglas` y comparación | ✅ |
| 5. Conclusiones | ✅ `CONCLUSIONES.md` |
| 6. Cuaderno del Tema 2 | Pendiente |
