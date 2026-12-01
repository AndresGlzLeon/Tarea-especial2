"""Interfaz conversacional en Streamlit para el chatbot FAQ de la UPQ.

Este archivo solo contiene la interfaz: carga los artefactos entrenados, recibe la
consulta del usuario y muestra la respuesta. La lógica de clasificación, reglas y
fallback vive en `src/inferencia.py`.
"""

from __future__ import annotations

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

AVATARES = {"user": "🧑‍🎓", "assistant": "🎓"}

st.set_page_config(
    page_title="Asistente UPQ",
    page_icon="🎓",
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
        st.caption(f"📘 Respuesta oficial · Tema: **{TEMAS[intencion]}**")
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
        st.button("➕ Nuevo chat", use_container_width=True, type="primary", on_click=nuevo_chat)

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
                type="secondary",
                icon="💬" if activo else None,
                help=f"Última actividad: {chat['actualizado'].replace('T', ' ')}",
            ):
                st.session_state.chat_id = chat["id"]
                st.session_state.messages = cargar_chat(HISTORIAL_DIR, chat["id"])
                st.rerun()
            if col_borrar.button("🗑", key=f"borrar_{chat['id']}", help="Eliminar chat"):
                eliminar_chat(HISTORIAL_DIR, chat["id"])
                if activo:
                    nuevo_chat()
                st.rerun()

        st.divider()
        with st.expander("⚙️ Configuración"):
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
            with st.expander("📊 Acerca del modelo"):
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

    umbral_confianza, modo_depuracion = barra_lateral()

    st.title("🎓 Asistente virtual UPQ", anchor=False)
    st.caption(
        "Resuelve dudas frecuentes de la Universidad Politécnica de Querétaro con "
        "información oficial. Funciona de forma local con clasificación supervisada "
        "(TF-IDF + scikit-learn), sin servicios externos."
    )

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
        with st.chat_message("assistant", avatar=AVATARES["assistant"]):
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
        with st.chat_message(mensaje["role"], avatar=AVATARES[mensaje["role"]]):
            if mensaje["role"] == "assistant":
                mostrar_respuesta(mensaje, modo_depuracion)
            else:
                st.markdown(mensaje["content"])

    prompt = st.chat_input("Escribe tu pregunta sobre la UPQ...") or sugerencia
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARES["user"]):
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
