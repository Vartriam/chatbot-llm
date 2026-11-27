# Ejercicio 5 · Conclusiones: ModeloLLM vs ModeloReglas

Datos: 10 preguntas idénticas a ambos modelos (`comparar.py`).
LLM: `openai/gpt-oss-20b` en Groq, `temperature=0.3`, `max_tokens=600`, `reasoning_effort=low`.
Fuentes: `uso.csv` y `comparacion.csv` (27/11/2026).

| Métrica | ModeloLLM | ModeloReglas |
|---|---|---|
| Tiempo medio por pregunta | 0,66 s | 0,020 ms |
| Tokens de entrada (total) | 791 (≈79 por pregunta) | 0 |
| Tokens de salida (total) | 3.804 (≈380 por pregunta) | 0 |
| Coste según la fórmula de [3] | 0,0304 € | 0 € |
| Respuestas cortadas por `max_tokens` | 5/10 | 0/10 |
| Preguntas sin respuesta útil | 0/10 | 1/10 |

1. **Precisión.** El LLM respondió las 10 preguntas, incluida la que no tenía regla ("Resume en una
   frase qué es un modelo de lenguaje"), pero no siempre bien. Interpretó "token" en el sentido de
   seguridad informática y criptomonedas en lugar del de los modelos de lenguaje. En la respuesta
   sobre la temperatura afirmó que con T < 1 la distribución "se aplana", cuando en realidad se
   concentra. Además se presentó como "ChatGPT", aunque es `gpt-oss-20b` ejecutado en Groq.
   El modelo de reglas acertó 9 de 10 y nunca inventó nada, pero solo porque las preguntas
   coincidían con sus palabras clave. Ante la décima devolvió la respuesta por defecto.

2. **Velocidad.** Las reglas responden en unos 0,020 ms; el LLM tarda de media 0,66 s, unas
   33.000 veces más. La latencia del LLM crece con la longitud de la respuesta: 0,22 s para
   "capital de Francia" (21 tokens) frente a 0,99 s para "softmax" (599 tokens). El streaming
   hace que el texto empiece a verse antes de que termine.

3. **Consumo de tokens y coste.** El coste depende casi solo de los tokens de salida, y aquí el LLM
   fue muy poco eficiente. 5 de las 10 respuestas agotaron los 600 tokens y quedaron cortadas;
   solo esas suman 3.000 de los 3.804 tokens de salida (79 %). Las preguntas que pedían "una
   frase" gastaron 50–77 tokens. Cada coste de `uso.csv` coincide con la fórmula de [3]
   (por ejemplo, 600 × 0,008 / 1000 = 0,0048 €), y el total sería 0,0304 €. El coste real fue
   0 € porque el plan gratuito de Groq no cobra; el CSV aplica la tarifa de [3] a modo de
   referencia. Una pregunta de 5 palabras cuenta unos 79 tokens de entrada porque el proveedor
   añade un formato interno a cada mensaje.

4. **Facilidad de uso.** Los dos modelos comparten la interfaz `preguntar(mensajes)`, así que el
   script los usa igual. Ampliar las reglas obliga a escribir cada caso a mano, y el orden importa:
   en una versión anterior, "¿En qué se diferencia top-p de top-k?" activaba la regla de top-k.
   El LLM no requiere programar casos, pero sí más puesta en marcha: clave en `.env`, elegir un
   modelo disponible (`llama-3.1-8b-instant` daba 404 en esta cuenta) y ajustar los parámetros.
   Con `max_tokens=120` y sin `reasoning_effort`, 5 respuestas salieron vacías porque el modelo
   gastaba el límite razonando.

5. **Robustez.** El modelo de reglas es determinista, funciona sin red y no tiene coste. El LLM
   depende de un servicio externo con límites de uso. Para cubrirlo, el código valida cada
   petición antes de enviarla (evita errores 400) y reintenta los 429 y 5xx con espera exponencial
   (hasta 5 intentos). Además, la calidad del LLM depende de parámetros (`max_tokens`,
   `reasoning_effort`, la redacción de la pregunta) que en este experimento cambiaron el resultado
   de "5 respuestas vacías" a "10 respuestas". Conviene pedir respuestas breves en un mensaje
   `system` para controlar el gasto.
