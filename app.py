"""Interfaz conversacional en Streamlit para el chatbot FAQ de la UPQ.

Este archivo solo contiene la interfaz: carga los artefactos entrenados, recibe la
consulta del usuario y muestra la respuesta. La lógica de clasificación, reglas y
fallback vive en `src/inferencia.py`.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

import streamlit as st

from src import inferencia
from src.historial import (
    cargar_chat,
    eliminar_chat,
    guardar_chat,
    listar_chats,
    nuevo_id,
)
from src.inferencia import (  # noqa: F401  (re-exportados para src/test_*.py)
    CORPUS_PATH,
    DETECTOR_PATH,
    MODEL_PATH,
    SII_URL,
    TERMINOS_DOMINIO,
    VECTORIZER_PATH,
    cargar_umbral_calibrado,
    responder_consulta,
)

BASE_DIR = Path(__file__).resolve().parent
HISTORIAL_DIR = BASE_DIR / "historial"

# Umbral de fallback calibrado en el entrenamiento (reports/metrics.json).
UMBRAL_CALIBRADO = cargar_umbral_calibrado()

# Nombre legible de cada intención, para mostrar el tema de la respuesta oficial.
TEMAS = {
    "admisiones": "Admisiones",
    "oferta_educativa": "Oferta educativa",
    "costos_pagos": "Costos y pagos",
    "becas": "Becas",
    "servicios_escolares": "Servicios escolares",
    "calendario_horarios": "Calendario y horarios",
    "estancias_estadias": "Estancias y estadías",
    "servicio_social": "Servicio social",
    "titulacion": "Titulación",
    "idiomas_ingles": "Idiomas (inglés)",
    "ubicacion_transporte": "Ubicación y transporte",
    "actividades_extracurriculares": "Actividades extracurriculares",
    "biblioteca_instalaciones": "Biblioteca e instalaciones",
    "plataforma_sistemas": "Plataforma SII",
    "contacto_directorio": "Contacto y directorio",
}

# Preguntas de ejemplo que se ofrecen cuando el chat está vacío.
SUGERENCIAS = [
    "¿Qué carreras ofrece la UPQ?",
    "¿Cuánto cuesta la colegiatura?",
    "¿Cómo solicito una beca?",
    "¿Cómo llego a la universidad?",
    "¿Cuándo empiezan las clases?",
    "¿Cómo recupero mi contraseña del SII?",
]

st.set_page_config(
    page_title="Asistente UPQ",
    page_icon=":material/school:",
    layout="centered",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def cargar_artefactos(ruta_modelo: Path, ruta_vectorizador: Path):
    """Carga el clasificador entrenado y el vectorizador TF-IDF (en caché)."""
    return inferencia.cargar_artefactos(ruta_modelo, ruta_vectorizador)


@st.cache_resource
def cargar_detector(ruta_detector: Path):
    """Carga el detector de consultas fuera de dominio (en caché)."""
    return inferencia.cargar_detector(ruta_detector)


@st.cache_data
def cargar_respuestas(ruta_csv: Path, mtime: float | None = None) -> dict[str, str]:
    """Diccionario {intencion: respuesta_oficial} leído de data/corpus_upq.csv.

    `mtime` (fecha de modificación del CSV) solo forma parte de la clave del caché:
    cuando el archivo cambia, Streamlit vuelve a leerlo en lugar de servir la copia vieja.
    """
    return inferencia.cargar_respuestas(ruta_csv)


@st.cache_data
def cargar_resumen_modelo(ruta_metricas: Path) -> dict | None:
    """Datos del modelo entrenado para la barra lateral (None si falta metrics.json)."""
    try:
        with ruta_metricas.open(encoding="utf-8") as f:
            metricas = json.load(f)
        return {
            "modelo": metricas["winner"],
            "f1_test": metricas["winner_f1_macro_test"],
            "f1_cv": metricas["winner_f1_macro_cv"],
            "preguntas": metricas["dataset_size"],
            "intenciones": metricas["num_classes"],
        }
    except (OSError, ValueError, KeyError):
        return None


def aplicar_estilos() -> None:
    """Inyecta estilos CSS minimalistas con la paleta #7EEDAF, #EDCA8B, #9100ED, #83988D y #6E6A62."""
    st.markdown(
        """
        <style>
        /* Fondo con luz sutil morado/azul oscuro emergiendo desde abajo */
        .stApp {
            background-color: #14121B;
            background-image:
                radial-gradient(
                    ellipse 90% 48% at 50% 100%,
                    rgba(145, 0, 237, 0.17) 0%,
                    rgba(26, 22, 68, 0.48) 46%,
                    transparent 78%
                ),
                linear-gradient(180deg, #151412 0%, #14121B 58%, #16102A 100%);
            background-attachment: fixed;
        }

        /* Barra superior limpia y discreta */
        [data-testid="stHeader"] {
            background: rgba(21, 20, 18, 0.82);
            backdrop-filter: blur(8px);
        }

        /* Barra lateral izquierda oscura y minimalista */
        [data-testid="stSidebar"] {
            background-color: #0E0D0C;
            border-right: 1px solid rgba(110, 106, 98, 0.24);
        }

        /* Encabezado compacto en la barra lateral */
        .upq-sidebar-brand {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.5rem 0.25rem 0.75rem 0.25rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid rgba(110, 106, 98, 0.25);
        }
        .upq-sidebar-brand-title {
            font-weight: 600;
            font-size: 0.92rem;
            color: #F2F1EE;
            letter-spacing: 0.01em;
        }
        .upq-sidebar-brand-sub {
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #83988D;
            border: 1px solid rgba(131, 152, 141, 0.35);
            padding: 0.1rem 0.45rem;
            border-radius: 999px;
        }

        /* Encabezado editorial minimalista */
        .upq-hero {
            padding: 0.4rem 0 1.15rem 0;
            margin-bottom: 1.35rem;
            border-bottom: 1px solid rgba(110, 106, 98, 0.30);
        }
        .upq-hero-accent {
            width: 36px;
            height: 2px;
            background: linear-gradient(90deg, #9100ED 0%, #7EEDAF 100%);
            border-radius: 2px;
            margin-bottom: 0.75rem;
        }
        .upq-hero-tag {
            display: inline-block;
            font-size: 0.70rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #EDCA8B;
            margin-bottom: 0.35rem;
        }
        .upq-hero-title {
            margin: 0 0 0.4rem 0;
            font-size: 1.85rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            line-height: 1.2;
            color: #F2F1EE;
        }
        .upq-hero-desc {
            margin: 0;
            font-size: 0.90rem;
            line-height: 1.55;
            color: #9FB0A7;
        }

        /* Mensajes del chat: superficies planas con bordes sutiles */
        [data-testid="stChatMessage"] {
            background-color: #1A1916;
            border: 1px solid rgba(110, 106, 98, 0.28);
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.65rem;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            background-color: rgba(145, 0, 237, 0.08);
            border-color: rgba(145, 0, 237, 0.32);
        }
        [data-testid="stChatMessageAvatarAssistant"] {
            background-color: #16241D;
            color: #7EEDAF;
            border: 1px solid rgba(126, 237, 175, 0.38);
        }
        [data-testid="stChatMessageAvatarUser"] {
            background-color: #24211E;
            color: #EDCA8B;
            border: 1px solid rgba(110, 106, 98, 0.48);
        }

        /* Etiquetas discretas de respuesta oficial y tema */
        .upq-meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-top: 0.6rem;
        }
        .upq-badge-oficial {
            font-size: 0.72rem;
            font-weight: 500;
            color: #7EEDAF;
            background: rgba(126, 237, 175, 0.09);
            border: 1px solid rgba(126, 237, 175, 0.28);
            border-radius: 999px;
            padding: 0.14rem 0.55rem;
        }
        .upq-badge-tema {
            font-size: 0.72rem;
            font-weight: 500;
            color: #EDCA8B;
            background: rgba(237, 202, 139, 0.09);
            border: 1px solid rgba(237, 202, 139, 0.28);
            border-radius: 999px;
            padding: 0.14rem 0.55rem;
        }

        /* Botón primario con acento #9100ED */
        .stButton > button[kind="primary"] {
            background-color: #9100ED;
            border: 1px solid rgba(145, 0, 237, 0.85);
            color: #FFFFFF;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #A21CFF;
            border-color: #B44DFF;
        }

        /* Botones secundarios en barra lateral */
        [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background-color: transparent;
            border: 1px solid rgba(110, 106, 98, 0.28);
            color: #D6D5D0;
            transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
        }
        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background-color: rgba(131, 152, 141, 0.12);
            border-color: #83988D;
            color: #F2F1EE;
        }

        /* Expanders minimalistas */
        [data-testid="stExpander"] {
            background-color: rgba(255, 255, 255, 0.015);
            border: 1px solid rgba(110, 106, 98, 0.26);
            border-radius: 10px;
        }

        /* Sugerencias (pills) en estado vacío */
        [data-testid="stPills"] button {
            background-color: transparent;
            border: 1px solid rgba(110, 106, 98, 0.48);
            color: #E5E4DF;
            border-radius: 999px;
            transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease;
        }
        [data-testid="stPills"] button:hover {
            background-color: rgba(126, 237, 175, 0.08);
            border-color: #7EEDAF;
            color: #7EEDAF;
        }

        /* Contenedor inferior transparente para dejar pasar la luz sutil */
        [data-testid="stBottom"] {
            background: linear-gradient(180deg, rgba(20, 14, 38, 0) 0%, rgba(18, 12, 34, 0.55) 100%);
        }
        [data-testid="stBottom"] > div {
            background: transparent;
        }
        [data-testid="stChatInput"] {
            background-color: rgba(24, 21, 32, 0.88);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(110, 106, 98, 0.42);
            border-radius: 12px;
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: #9100ED;
            box-shadow: 0 0 0 2px rgba(145, 0, 237, 0.24);
        }

        /* Enlaces en tono menta #7EEDAF */
        .stMarkdown a {
            color: #7EEDAF;
            text-decoration-color: rgba(126, 237, 175, 0.45);
        }
        .stMarkdown a:hover {
            color: #EDCA8B;
            text-decoration-color: rgba(237, 202, 139, 0.55);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def renderizar_encabezado() -> None:
    """Dibuja el encabezado minimalista principal del asistente."""
    st.markdown(
        """
        <div class="upq-hero">
            <div class="upq-hero-accent"></div>
            <span class="upq-hero-tag">Universidad Politécnica de Querétaro </span>
            <h1 class="upq-hero-title">Asistente virtual UPQ</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )


def nuevo_chat() -> None:
    """Empieza una conversación vacía."""
    st.session_state.chat_id = nuevo_id()
    st.session_state.messages = []


def mostrar_depuracion(intencion: str, confianza: float, es_fallback: bool, top3) -> None:
    """Muestra la intención predicha, la confianza y el Top-3 bajo una respuesta."""
    estado = " (FALLBACK ACTIVADO)" if es_fallback else " (RESPUESTA OFICIAL)"
    st.caption(
        f"**Intención:** `{intencion}`{estado} | **Confianza:** **{confianza * 100:.1f}%**"
    )
    if top3:
        detalles_top3 = " • ".join(
            [f"`{clase}`: **{prob * 100:.1f}%**" for clase, prob in top3]
        )
        st.caption(f"**Top-3 candidatas:** {detalles_top3}")


def mostrar_respuesta(mensaje: dict, modo_depuracion: bool) -> None:
    """Dibuja una respuesta del asistente con su tema y, si aplica, la depuración."""
    st.markdown(mensaje["content"])
    intencion = mensaje.get("intencion", "")
    if not mensaje.get("es_fallback") and intencion in TEMAS:
        tema_seguro = html.escape(TEMAS[intencion])
        st.markdown(
            f'<div class="upq-meta-row">'
            f'<span class="upq-badge-oficial">Respuesta oficial</span>'
            f'<span class="upq-badge-tema">Tema: {tema_seguro}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    if modo_depuracion:
        mostrar_depuracion(
            intencion or "desconocida",
            mensaje.get("confianza", 0.0),
            mensaje.get("es_fallback", False),
            mensaje.get("top3", []),
        )


def barra_lateral() -> tuple[float, bool]:
    """Configuración, información del modelo e historial. Devuelve (umbral, depuración)."""
    with st.sidebar:
        st.markdown(
            """
            <div class="upq-sidebar-brand">
                <span class="upq-sidebar-brand-title">Asistente UPQ</span>
                <span class="upq-sidebar-brand-sub">Local</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Nuevo chat",
            icon=":material/add:",
            type="primary",
            use_container_width=True,
            on_click=nuevo_chat,
        )

        st.subheader("Historial")
        chats = listar_chats(HISTORIAL_DIR)
        if not chats:
            st.caption("Aún no hay conversaciones guardadas.")
        for chat in chats:
            col_titulo, col_borrar = st.columns([5, 1], vertical_alignment="center")
            activo = chat["id"] == st.session_state.chat_id
            if col_titulo.button(
                chat["titulo"],
                key=f"abrir_{chat['id']}",
                use_container_width=True,
                type="primary" if activo else "secondary",
                help=f"Última actividad: {chat['actualizado'].replace('T', ' ')}",
            ):
                st.session_state.chat_id = chat["id"]
                st.session_state.messages = cargar_chat(HISTORIAL_DIR, chat["id"])
                st.rerun()
            if col_borrar.button("", icon=":material/delete:", key=f"borrar_{chat['id']}", help="Eliminar chat"):
                eliminar_chat(HISTORIAL_DIR, chat["id"])
                if activo:
                    nuevo_chat()
                st.rerun()

        st.divider()
        with st.expander("Configuración"):
            umbral = st.slider(
                "Umbral de confianza (fallback)",
                min_value=0.0,
                max_value=1.0,
                value=UMBRAL_CALIBRADO,
                step=0.01,
                help=(
                    f"Valor óptimo calibrado en el entrenamiento: {UMBRAL_CALIBRADO:.2f} "
                    "(reports/metrics.json). Consultas con confianza máxima menor "
                    "activarán el mensaje de respaldo."
                ),
            )
            depuracion = st.toggle(
                "Modo depuración (Top-3)",
                value=False,
                help="Muestra las 3 intenciones con mayor probabilidad y el porcentaje de confianza en cada consulta.",
            )

        resumen = cargar_resumen_modelo(inferencia.METRICS_PATH)
        if resumen:
            with st.expander("Acerca del modelo"):
                st.markdown(
                    f"- **Clasificador:** `{resumen['modelo']}`\n"
                    "- **Vectorización:** TF-IDF (palabras + caracteres)\n"
                    f"- **Corpus:** {resumen['preguntas']} preguntas, "
                    f"{resumen['intenciones']} intenciones\n"
                    f"- **F1 macro:** {resumen['f1_test']:.4f} (test) · "
                    f"{resumen['f1_cv']:.4f} (CV 5-fold)\n"
                    f"- **Umbral calibrado:** {UMBRAL_CALIBRADO:.2f}"
                )
    return umbral, depuracion


def main() -> None:
    if "chat_id" not in st.session_state:
        nuevo_chat()

    aplicar_estilos()
    umbral_confianza, modo_depuracion = barra_lateral()
    renderizar_encabezado()

    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        st.warning(
            "Aún no existen los artefactos entrenados (`models/modelo.pkl` y `models/vectorizador.pkl`). "
            "Ejecuta `python src/entrenamiento.py` para generarlos."
        )
        st.stop()

    if not CORPUS_PATH.exists():
        st.error(
            f"No se encontró el corpus en `{CORPUS_PATH.relative_to(BASE_DIR)}`."
        )
        st.stop()

    modelo, vectorizador = cargar_artefactos(MODEL_PATH, VECTORIZER_PATH)
    respuestas = cargar_respuestas(CORPUS_PATH, os.path.getmtime(CORPUS_PATH))
    detector = cargar_detector(DETECTOR_PATH)

    # Chat vacío: bienvenida y preguntas de ejemplo
    sugerencia = None
    if not st.session_state.messages:
        with st.chat_message("assistant"):
            st.markdown(
                "¡Hola! Soy el asistente virtual de la UPQ. Pregúntame sobre admisiones, "
                "carreras, costos, becas, trámites escolares, estadías, titulación y más. "
                "Puedes empezar con una de estas preguntas:"
            )
            sugerencia = st.pills(
                "Preguntas de ejemplo",
                SUGERENCIAS,
                label_visibility="collapsed",
                key=f"sugerencias_{st.session_state.chat_id}",
            )

    # Historial de la conversación actual
    for mensaje in st.session_state.messages:
        with st.chat_message(mensaje["role"]):
            if mensaje["role"] == "assistant":
                mostrar_respuesta(mensaje, modo_depuracion)
            else:
                st.markdown(mensaje["content"])

    prompt = st.chat_input("Escribe tu pregunta sobre la UPQ...") or sugerencia
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    respuesta, intencion, confianza, es_fallback, top3 = responder_consulta(
        prompt, modelo, vectorizador, respuestas, umbral_confianza, detector
    )
    mensaje = {
        "role": "assistant",
        "content": respuesta,
        "intencion": intencion,
        "confianza": confianza,
        "es_fallback": es_fallback,
        "top3": top3,
    }
    st.session_state.messages.append(mensaje)
    guardar_chat(HISTORIAL_DIR, st.session_state.chat_id, st.session_state.messages)

    # Recargar para que el chat aparezca en el historial y desaparezcan las sugerencias
    st.rerun()


if __name__ == "__main__":
    main()
