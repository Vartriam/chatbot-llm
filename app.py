"""Interfaz web del chatbot (Streamlit) con estilo tipo WhatsApp.

Uso:  streamlit run app.py
"""
import json
import re
import time
from datetime import datetime

import httpx
import streamlit as st

from dominio.modelos import ModeloLLM, ModeloReglas, PeticionInvalida

st.set_page_config(page_title="Chatbot LLM", page_icon="💬", layout="centered")

SYSTEM_POR_DEFECTO = (
    "Eres un asistente experto en modelos de lenguaje. "
    "Responde en español, de forma clara y breve (máximo 3 párrafos). "
    "Escribe las fórmulas en LaTeX entre $...$ (en línea) o $$...$$ (en bloque)."
)
SUGERENCIAS = [
    "¿Qué es un token en un modelo de lenguaje?",
    "Explica softmax con un ejemplo",
    "¿En qué se diferencia top-p de top-k?",
]

# --------------------------------------------------------------------------- #
# Estilo WhatsApp
# --------------------------------------------------------------------------- #
# Cada mensaje es un st.container(key="wa-user-N" / "wa-bot-N"); Streamlit le añade
# la clase CSS "st-key-<key>", que usamos para darle forma de burbuja.
CSS = """
<style>
.stApp {
    background-color: #efeae2;
    background-image: radial-gradient(rgba(0, 0, 0, .045) 1px, transparent 1px);
    background-size: 18px 18px;
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #ffffff; }

/* Cabecera verde */
.wa-header {
    display: flex; align-items: center; gap: 12px;
    background: #008069; color: #ffffff;
    padding: 10px 16px; border-radius: 10px; margin-bottom: 14px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, .15);
}
.wa-avatar {
    width: 44px; height: 44px; border-radius: 50%; background: #dfe5e7;
    display: flex; align-items: center; justify-content: center; font-size: 26px;
}
.wa-nombre { font-weight: 600; font-size: 17px; line-height: 1.2; }
.wa-estado { font-size: 13px; opacity: .85; }
.wa-estado.escribiendo { font-style: italic; opacity: 1; }

/* Burbujas */
div[class*="st-key-wa-user"], div[class*="st-key-wa-bot"] {
    width: fit-content !important; max-width: 80%; min-width: 90px;
    padding: 7px 10px 6px 10px; border-radius: 8px;
    box-shadow: 0 1px .5px rgba(11, 20, 26, .13);
    height: auto !important; overflow: visible !important;
}
div[class*="st-key-wa-"] [data-testid="stElementContainer"],
div[class*="st-key-wa-"] [data-testid="stMarkdown"],
div[class*="st-key-wa-"] [data-testid="stMarkdownContainer"] {
    margin: 0 !important; height: auto !important; overflow: visible !important;
}
div[class*="st-key-wa-"] .katex-display { overflow-x: auto; overflow-y: hidden; padding: 4px 0; }
div[class*="st-key-wa-user"] {
    margin-left: auto; background: #d9fdd3; border-top-right-radius: 0;
}
div[class*="st-key-wa-bot"] {
    margin-right: auto; background: #ffffff; border-top-left-radius: 0;
}
div[class*="st-key-wa-"] p, div[class*="st-key-wa-"] li { color: #111b21; margin-bottom: .35rem; line-height: 1.45; }

/* Hora, checks y métricas */
.wa-meta {
    display: block; text-align: right; white-space: nowrap;
    font-size: 11px; line-height: 18px; color: #667781;
    margin-top: 4px; padding-left: 24px;
}
.wa-check {
    display: inline-block; margin-left: 4px; padding-right: 3px;
    font-size: 14px; line-height: 18px; vertical-align: middle;
    font-weight: 700; letter-spacing: -5px; color: #8696a0;
}
.wa-check.leido { color: #53bdeb; }
.wa-metricas { margin-right: 8px; color: #8696a0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def obtener_llm() -> ModeloLLM:
    """Un único cliente HTTP para toda la sesión del servidor."""
    return ModeloLLM()


# --------------------------------------------------------------------------- #
# Estado de la sesión
# --------------------------------------------------------------------------- #
ss = st.session_state
if "mensajes" not in ss:
    ss["mensajes"] = []   # [{"role", "content", "hora"}]
    ss["metricas"] = []   # una entrada por mensaje (None en los del usuario)


def nueva_conversacion():
    ss["mensajes"] = []
    ss["metricas"] = []


def construir_historial(system: str, memoria: int) -> list[dict]:
    """System + últimos N mensajes, solo con 'role' y 'content' (la API no admite más campos)."""
    conversacion = [{"role": m["role"], "content": m["content"]} for m in ss["mensajes"][-memoria:]]
    while conversacion and conversacion[0]["role"] != "user":
        conversacion.pop(0)
    return ([{"role": "system", "content": system.strip()}] if system.strip() else []) + conversacion


def formatear_latex(texto: str) -> str:
    r"""Streamlit solo dibuja fórmulas entre $...$ / $$...$$; muchos LLM usan \(...\) / \[...\]."""
    texto = re.sub(r"\\\[(.+?)\\\]", lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", texto, flags=re.S)
    return re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", texto, flags=re.S)


def texto_metricas(m: dict) -> str:
    if m.get("output_tokens") is None:
        return f"{m['modelo']} · {m['latencia_s'] * 1000:.2f} ms"
    aprox = "≈" if m.get("tokens_estimados") else ""
    return (f"{aprox}{m['input_tokens']}→{aprox}{m['output_tokens']} tok · "
            f"{m['coste_eur']:.5f} € · {m['latencia_s']:.2f} s")


def meta_html(hora: str, *, check: str | None = None, metrica: dict | None = None) -> str:
    """Pie de la burbuja: [métricas] hora [✓✓]."""
    partes = []
    if metrica and mostrar_metricas:
        partes.append(f'<span class="wa-metricas">{texto_metricas(metrica)}</span>')
    partes.append(hora)
    if check:
        partes.append(f'<span class="wa-check {check}">✓✓</span>')
    return f'<span class="wa-meta">{"".join(partes)}</span>'


def burbuja(key: str, contenido: str, meta: str) -> None:
    """Texto + pie en UN solo bloque, para que Streamlit no los separe ni los solape.

    Se neutralizan etiquetas HTML del texto ('<div', '</p'...) para que una respuesta
    del modelo no pueda inyectar HTML; '<' en fórmulas como 'T < 1' no se toca.
    """
    trozos = re.split(r"(\$\$.+?\$\$|\$[^$\n]+?\$)", contenido, flags=re.S)  # fórmulas en impares
    seguro = "".join(t if i % 2 else re.sub(r"<(?=[A-Za-z/!])", "&lt;", t)
                     for i, t in enumerate(trozos))
    with st.container(key=key):
        st.markdown(f"{seguro}\n\n{meta}", unsafe_allow_html=True)


def cabecera_html(estado: str) -> str:
    clase = "wa-estado escribiendo" if estado == "escribiendo…" else "wa-estado"
    return (f'<div class="wa-header"><div class="wa-avatar">🤖</div><div>'
            f'<div class="wa-nombre">{nombre_bot}</div>'
            f'<div class="{clase}">{estado}</div></div></div>')


# --------------------------------------------------------------------------- #
# Barra lateral
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Configuración")
    motor = st.radio("Motor", ["LLM", "Reglas"], horizontal=True,
                     help="Reglas = modelo de respuestas predefinidas (línea base)")
    system = st.text_area("Instrucciones del sistema", SYSTEM_POR_DEFECTO, height=110,
                          disabled=motor == "Reglas")
    temperature = st.slider("Temperatura", 0.0, 2.0, 0.7, 0.1,
                            help="Baja = respuestas más predecibles; alta = más variadas")
    max_tokens = st.slider("Máx. tokens de respuesta", 50, 2000, 600, 50)
    memoria = st.slider("Mensajes que recuerda", 2, 40, 20, 2,
                        help="Más memoria = más contexto, pero más tokens de entrada (y coste)")
    mostrar_metricas = st.toggle("Mostrar métricas en los mensajes", value=True)

    st.divider()
    st.subheader("📊 Uso de la sesión")
    usos = [m for m in ss["metricas"] if m and m.get("output_tokens") is not None]
    c1, c2 = st.columns(2)
    c1.metric("Tokens", sum(m["input_tokens"] + m["output_tokens"] for m in usos))
    c2.metric("Coste (€)", f"{sum(m['coste_eur'] for m in usos):.4f}")
    c3, c4 = st.columns(2)
    c3.metric("Respuestas", sum(1 for m in ss["mensajes"] if m["role"] == "assistant"))
    c4.metric("Latencia media",
              f"{sum(m['latencia_s'] for m in usos) / len(usos):.2f} s" if usos else "—")

    st.divider()
    st.button("🗑️ Nueva conversación", on_click=nueva_conversacion, disabled=not ss["mensajes"])
    st.download_button(
        "⬇️ Descargar conversación",
        data=json.dumps({"fecha": datetime.now().isoformat(timespec="seconds"),
                         "mensajes": ss["mensajes"], "metricas": ss["metricas"]},
                        ensure_ascii=False, indent=2),
        file_name="conversacion.json", mime="application/json",
        disabled=not ss["mensajes"],
    )

# --------------------------------------------------------------------------- #
# Cabecera
# --------------------------------------------------------------------------- #
if motor == "LLM":
    try:
        nombre_bot = f"Chatbot LLM · {obtener_llm().modelo}"
    except RuntimeError as e:  # falta la clave
        st.error(f"⚠️ {e}")
        st.stop()
else:
    nombre_bot = "Chatbot de reglas"
cabecera = st.empty()
cabecera.markdown(cabecera_html("en línea"), unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Historial: un mensaje del usuario está "leído" (✓✓ azul) si ya tiene respuesta
# --------------------------------------------------------------------------- #
for i, (mensaje, metrica) in enumerate(zip(ss["mensajes"], ss["metricas"])):
    if mensaje["role"] == "user":
        respondido = any(m["role"] == "assistant" for m in ss["mensajes"][i + 1:])
        burbuja(f"wa-user-{i}", mensaje["content"],
                meta_html(mensaje.get("hora", ""), check="leido" if respondido else "enviado"))
    else:
        burbuja(f"wa-bot-{i}", formatear_latex(mensaje["content"]),
                meta_html(mensaje.get("hora", ""), metrica=metrica))

pregunta = st.chat_input("Escribe un mensaje")
if not ss["mensajes"] and not pregunta:
    st.markdown("#### 👋 ¡Hola! Escríbeme o prueba una sugerencia:")
    for col, sugerencia in zip(st.columns(len(SUGERENCIAS)), SUGERENCIAS):
        if col.button(sugerencia):
            pregunta = sugerencia

# --------------------------------------------------------------------------- #
# Nueva pregunta
# --------------------------------------------------------------------------- #
if pregunta:
    n = len(ss["mensajes"])
    ss["mensajes"].append({"role": "user", "content": pregunta, "hora": datetime.now().strftime("%H:%M")})
    ss["metricas"].append(None)
    burbuja(f"wa-user-{n}", pregunta, meta_html(ss["mensajes"][-1]["hora"], check="enviado"))

    historial = construir_historial(system if motor == "LLM" else "", memoria)
    cabecera.markdown(cabecera_html("escribiendo…"), unsafe_allow_html=True)
    exito = False
    with st.container(key=f"wa-bot-{n + 1}"):
        try:
            inicio = time.perf_counter()
            if motor == "LLM":
                llm = obtener_llm()
                stream = llm.preguntar_stream(historial, max_tokens=max_tokens, temperature=temperature)
                respuesta = st.write_stream(stream)
                metrica = {"modelo": llm.modelo, **llm.ultimo_uso}
            else:
                respuesta = ModeloReglas.preguntar(historial, max_tokens, temperature)
                st.markdown(respuesta)
                metrica = {"modelo": "reglas", "latencia_s": time.perf_counter() - inicio}

            if not respuesta:
                respuesta = "_(respuesta vacía: sube los tokens máximos o usa LLM_REASONING_EFFORT=low)_"
            ss["mensajes"].append({"role": "assistant", "content": respuesta,
                                   "hora": datetime.now().strftime("%H:%M")})
            ss["metricas"].append(metrica)
            exito = True
        except PeticionInvalida as e:
            st.error(f"Petición no válida: {e}")
        except httpx.HTTPStatusError as e:
            st.error(f"La API devolvió un error (tras los reintentos si era temporal):\n\n{e}")
        except httpx.TransportError as e:
            st.error(f"No se pudo conectar con la API: {e}")

    if exito:
        st.rerun()  # repinta: ✓✓ azul, fórmulas formateadas y métricas de la barra lateral
    else:
        cabecera.markdown(cabecera_html("en línea"), unsafe_allow_html=True)
        # se quita la pregunta fallida para no dejar el historial descolocado
        ss["mensajes"].pop()
        ss["metricas"].pop()
