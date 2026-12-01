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
    page_icon="🎓",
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
    """Inyecta estilos CSS minimalistas con paleta oscura e iluminación animada inferior."""
    st.markdown(
        """
        <style>
        /* Animaciones suaves para la iluminación ambiental inferior */
        @keyframes upqGlowPrimary {
            0% {
                transform: translate3d(-9%, 10px, 0) scale(1);
                opacity: 0.62;
            }
            50% {
                transform: translate3d(6%, -14px, 0) scale(1.07);
                opacity: 0.88;
            }
            100% {
                transform: translate3d(10%, 4px, 0) scale(0.98);
                opacity: 0.66;
            }
        }
        @keyframes upqGlowSecondary {
            0% {
                transform: translate3d(10%, 4px, 0) scale(1);
                opacity: 0.42;
            }
            50% {
                transform: translate3d(-10%, -14px, 0) scale(1.09);
                opacity: 0.68;
            }
            100% {
                transform: translate3d(-3%, 8px, 0) scale(0.97);
                opacity: 0.46;
            }
        }

        /* Lienzo principal minimalista oscuro con iluminación móvil en la parte inferior */
        .stApp {
            background-color: #100F13;
            overflow-x: hidden;
        }
        .stApp::before,
        .stApp::after {
            content: "";
            position: fixed;
            pointer-events: none;
            z-index: 0;
            will-change: transform, opacity;
        }
        .stApp::before {
            bottom: -70px;
            left: -15%;
            width: 130%;
            height: 480px;
            filter: blur(68px);
            background: radial-gradient(
                ellipse 68% 62% at 50% 78%,
                rgba(145, 0, 237, 0.72) 0%,
                rgba(24, 21, 68, 0.78) 46%,
                transparent 76%
            );
            animation: upqGlowPrimary 13s ease-in-out infinite alternate;
        }
        .stApp::after {
            bottom: -90px;
            left: 5%;
            width: 110%;
            height: 400px;
            filter: blur(78px);
            background: radial-gradient(
                ellipse 56% 54% at 62% 76%,
                rgba(126, 237, 175, 0.22) 0%,
                rgba(145, 0, 237, 0.48) 42%,
                transparent 74%
            );
            animation: upqGlowSecondary 18s ease-in-out infinite alternate;
        }
        @media (prefers-reduced-motion: reduce) {
            .stApp::before,
            .stApp::after {
                animation: none;
            }
        }

        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: transparent !important;
        }
        [data-testid="stMain"] {
            position: relative;
            z-index: 1;
        }

        /* Barra superior minimalista */
        [data-testid="stHeader"] {
            background: rgba(16, 15, 19, 0.72);
            backdrop-filter: blur(10px);
        }

        /* Barra lateral izquierda oscura y limpia */
        [data-testid="stSidebar"] {
            background-color: #0C0C0E;
            border-right: 1px solid rgba(110, 106, 98, 0.26);
            z-index: 2;
        }

        /* Marca minimalista en la barra lateral */
        .upq-sidebar-brand {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.25rem 0.1rem 0.85rem 0.1rem;
        }
        .upq-sidebar-brand-title {
            font-weight: 700;
            font-size: 0.96rem;
            color: #F3F4F6;
            letter-spacing: -0.01em;
        }
        .upq-sidebar-brand-sub {
            font-size: 0.66rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #83988D;
            border: 1px solid rgba(131, 152, 141, 0.35);
            padding: 0.14rem 0.52rem;
            border-radius: 999px;
        }

        /* Encabezado minimalista sin recuadro */
        .upq-header {
            padding: 0.35rem 0 1.05rem 0;
            margin-bottom: 1.25rem;
            border-bottom: 1px solid rgba(110, 106, 98, 0.28);
        }
        .upq-header-accent {
            width: 34px;
            height: 2.5px;
            border-radius: 999px;
            background: linear-gradient(90deg, #7EEDAF 0%, #9100ED 100%);
            margin-bottom: 0.85rem;
        }
        .upq-header-eyebrow {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #EDCA8B;
            margin: 0 0 0.45rem 0;
        }
        .upq-header-title {
            margin: 0;
            font-size: 2.25rem;
            font-weight: 700;
            line-height: 1.15;
            letter-spacing: -0.02em;
            color: #F5F5F7;
        }

        /* Tarjetas de mensajes en el chat */
        [data-testid="stChatMessage"] {
            background-color: rgba(24, 24, 26, 0.74);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(110, 106, 98, 0.34);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            background-color: rgba(145, 0, 237, 0.08);
            border-color: rgba(145, 0, 237, 0.28);
        }
        [data-testid="stChatMessageAvatarAssistant"] {
            background-color: rgba(126, 237, 175, 0.10);
            border: 1px solid rgba(126, 237, 175, 0.38);
            color: #7EEDAF;
            border-radius: 8px;
        }
        [data-testid="stChatMessageAvatarUser"] {
            background-color: rgba(237, 202, 139, 0.10);
            border: 1px solid rgba(237, 202, 139, 0.32);
            color: #EDCA8B;
            border-radius: 8px;
        }

        /* Etiquetas sutiles de respuesta oficial y tema */
        .upq-meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.65rem;
        }
        .upq-badge-oficial {
            font-size: 0.72rem;
            font-weight: 600;
            color: #7EEDAF;
            background: rgba(126, 237, 175, 0.10);
            border: 1px solid rgba(126, 237, 175, 0.28);
            border-radius: 999px;
            padding: 0.14rem 0.6rem;
        }
        .upq-badge-tema {
            font-size: 0.72rem;
            font-weight: 600;
            color: #EDCA8B;
            background: rgba(237, 202, 139, 0.10);
            border: 1px solid rgba(237, 202, 139, 0.28);
            border-radius: 999px;
            padding: 0.14rem 0.6rem;
        }

        /* Botón primario en #9100ED */
        .stButton > button[kind="primary"] {
            background-color: #9100ED;
            border: 1px solid rgba(145, 0, 237, 0.85);
            color: #FFFFFF;
            border-radius: 8px;
            font-weight: 600;
            box-shadow: 0 4px 16px rgba(145, 0, 237, 0.32);
            transition: filter 0.15s ease, box-shadow 0.15s ease;
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.10);
            box-shadow: 0 6px 22px rgba(145, 0, 237, 0.46);
        }

        /* Botones secundarios en barra lateral */
        [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background-color: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(110, 106, 98, 0.38);
            color: #E5E7EB;
            border-radius: 8px;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background-color: rgba(145, 0, 237, 0.14);
            border-color: rgba(145, 0, 237, 0.55);
            color: #FFFFFF;
        }

        /* Expanders de configuración e info */
        [data-testid="stExpander"] {
            background-color: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(110, 106, 98, 0.35);
            border-radius: 10px;
        }

        /* Sugerencias (pills) minimalistas */
        [data-testid="stPills"] button {
            background-color: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(110, 106, 98, 0.45);
            color: #E4E4E7;
            border-radius: 999px;
            transition: all 0.15s ease;
        }
        [data-testid="stPills"] button:hover {
            background-color: rgba(145, 0, 237, 0.16);
            border-color: #9100ED;
            color: #FFFFFF;
        }

        /* Contenedor inferior transparente para dejar ver la iluminación animada */
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {
            background: transparent !important;
        }
        [data-testid="stChatInput"] {
            background-color: rgba(24, 24, 26, 0.84);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(110, 106, 98, 0.45);
            border-radius: 12px;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.40);
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: #9100ED;
            box-shadow: 0 0 0 2px rgba(145, 0, 237, 0.25);
        }

        /* Enlaces en menta suave */
        .stMarkdown a {
            color: #7EEDAF;
            text-decoration-color: rgba(126, 237, 175, 0.45);
        }
        .stMarkdown a:hover {
            color: #A7F3CB;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def renderizar_encabezado() -> None:
    """Dibuja el encabezado minimalista del asistente."""
    st.markdown(
        """
        <div class="upq-header">
            <div class="upq-header-accent"></div>
            <p class="upq-header-eyebrow">Universidad Politécnica de Querétaro</p>
            <h1 class="upq-header-title">Asistente virtual UPQ</h1>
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
                <span class="upq-sidebar-brand-sub">LOCAL</span>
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
