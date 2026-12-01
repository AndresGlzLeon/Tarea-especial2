"""Interfaz conversacional en Streamlit para el chatbot FAQ de la UPQ.

Este archivo solo contiene la interfaz: carga los artefactos entrenados, recibe la
consulta del usuario y muestra la respuesta. La lógica de clasificación, reglas y
fallback vive en `src/inferencia.py`.
"""

from __future__ import annotations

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

st.set_page_config(
    page_title="Chatbot",
    layout="centered",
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


def main() -> None:
    st.title("Chatbot", anchor=False)
    st.caption(
        "Asistente local inteligente de la Universidad Politécnica de Querétaro. "
        "Clasificación supervisada con TF-IDF y Machine Learning local."
    )

    with st.sidebar:
        st.header("Configuración")
        umbral_confianza = st.slider(
            "Umbral de confianza (Fallback)",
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
        modo_depuracion = st.toggle(
            "Modo depuración (Top-3)",
            value=False,
            help="Muestra las 3 intenciones con mayor probabilidad y el porcentaje de confianza en cada consulta.",
        )

    if "chat_id" not in st.session_state:
        st.session_state.chat_id = nuevo_id()
        st.session_state.messages = []

    with st.sidebar:
        st.divider()
        st.header("Historial")
        if st.button("➕ Nuevo chat", use_container_width=True):
            st.session_state.chat_id = nuevo_id()
            st.session_state.messages = []
            st.rerun()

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
            if col_borrar.button("🗑", key=f"borrar_{chat['id']}", help="Eliminar chat"):
                eliminar_chat(HISTORIAL_DIR, chat["id"])
                if activo:
                    st.session_state.chat_id = nuevo_id()
                    st.session_state.messages = []
                st.rerun()

    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        st.warning(
            "Aún no existen los artefactos entrenados (`models/modelo.pkl` y `models/vectorizador.pkl`). "
            "Ejecuta el script de entrenamiento para generarlos."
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

    # Renderizar historial de mensajes
    for mensaje in st.session_state.messages:
        with st.chat_message(mensaje["role"]):
            st.markdown(mensaje["content"])
            if modo_depuracion and mensaje["role"] == "assistant":
                mostrar_depuracion(
                    mensaje.get("intencion", "desconocida"),
                    mensaje.get("confianza", 0.0),
                    mensaje.get("es_fallback", False),
                    mensaje.get("top3", []),
                )

    prompt = st.chat_input("Escribe tu pregunta sobre la UPQ...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        respuesta, intencion, confianza, es_fallback, top3 = responder_consulta(
            prompt, modelo, vectorizador, respuestas, umbral_confianza, detector
        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": respuesta,
                "intencion": intencion,
                "confianza": confianza,
                "es_fallback": es_fallback,
                "top3": top3,
            }
        )
        es_chat_nuevo = len(st.session_state.messages) == 2
        guardar_chat(HISTORIAL_DIR, st.session_state.chat_id, st.session_state.messages)
        with st.chat_message("assistant"):
            st.markdown(respuesta)
            if modo_depuracion:
                mostrar_depuracion(intencion, confianza, es_fallback, top3)

        # El sidebar ya se dibujó antes de guardar: recargar para que el chat
        # recién creado aparezca en el historial.
        if es_chat_nuevo:
            st.rerun()


if __name__ == "__main__":
    main()
