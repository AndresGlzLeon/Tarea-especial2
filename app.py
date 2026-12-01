"""Interfaz conversacional en Streamlit para el chatbot FAQ de la UPQ."""

from __future__ import annotations

import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.historial import (
    cargar_chat,
    eliminar_chat,
    guardar_chat,
    listar_chats,
    nuevo_id,
)
from src.preprocess import limpiar_texto

BASE_DIR = Path(__file__).resolve().parent
HISTORIAL_DIR = BASE_DIR / "historial"
MODEL_PATH = BASE_DIR / "models" / "modelo.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizador.pkl"
CORPUS_PATH = BASE_DIR / "data" / "corpus_upq.csv"
DETECTOR_PATH = BASE_DIR / "models" / "detector_ood.pkl"

FALLBACK_MESSAGE = (
    "Lo siento, no estoy seguro de haber entendido tu consulta sobre la UPQ. "
    "Por favor intenta reformular tu pregunta o verificar palabras clave. "
    "Puedo orientarte en temas como: admisiones, oferta educativa e ingenierías, "
    "costos y pagos (colegiaturas), becas, servicios escolares (constancias, kárdex), "
    "calendario y horarios, estancias y estadías, servicio social, titulación, "
    "cursos de idiomas (inglés), transporte y ubicación del campus, actividades "
    "culturales y deportivas, biblioteca y laboratorios, plataforma del SII o "
    "directorio de contacto institucional."
)

SALUDO_MESSAGE = (
    "¡Hola! Soy el asistente virtual de la Universidad Politécnica de Querétaro. "
    "Puedo ayudarte con dudas sobre: admisiones, oferta educativa e ingenierías, "
    "costos y pagos (colegiaturas), becas, servicios escolares (constancias, kárdex), "
    "calendario y horarios, estancias y estadías, servicio social, titulación, "
    "cursos de idiomas (inglés), transporte y ubicación del campus, actividades "
    "culturales y deportivas, biblioteca y laboratorios, plataforma del SII o "
    "directorio de contacto institucional. ¿En qué te puedo ayudar?"
)

DESPEDIDA_MESSAGE = (
    "¡Con gusto! Si tienes otra duda sobre la UPQ, aquí estaré para ayudarte."
)

# Un mensaje es de cortesía solo si TODAS sus palabras (ya normalizadas con
# limpiar_texto) están en estos conjuntos y además contiene al menos una palabra
# "núcleo". Así "que dias" o "como esta" no se confunden con un saludo.
NUCLEO_SALUDO = {
    "hola", "holi", "ola", "hey", "hi", "hello", "saludos", "buenas", "buenos",
    "buen", "tal", "onda",
}
NUCLEO_DESPEDIDA = {
    "gracias", "adios", "bye", "hasta", "vemos", "ok", "okay", "vale",
    "perfecto", "excelente",
}
PALABRAS_RELLENO = {
    "dia", "dias", "tardes", "noches", "que", "como", "estas", "muchas", "mil",
    "muy", "amable", "luego", "pronto", "nos", "por", "tu", "su", "la", "el",
    "toda", "todo", "ayuda", "informacion", "info", "atencion",
}
PALABRAS_CORTESIA = NUCLEO_SALUDO | NUCLEO_DESPEDIDA | PALABRAS_RELLENO


HISTORIA_MESSAGE = (
    "La Universidad Politécnica de Querétaro (UPQ) se fundó oficialmente mediante "
    "decreto publicado el 25 de octubre de 2005 en el diario oficial \"La Sombra de "
    "Arteaga\". Sin embargo, inició sus actividades académicas el 30 de enero de 2006, "
    "con una matrícula inicial de 270 alumnos y tres ingenierías: Sistemas "
    "Computacionales, Mecatrónica y Procesos de Manufactura Avanzada."
)

# Palabras que indican historia/fundación; siempre se exige además que se
# mencione a la institución (evita responder "¿Cuándo se fundó la UNAM?").
# No se incluyen "creo" (choca con el verbo creer tras quitar acentos) ni "anos"
# (choca con "¿cuántos años dura la carrera?"); esos casos se cubren con frases.
PALABRAS_HISTORIA = {
    "fundo", "fundada", "fundado", "fundacion", "fundaron", "fundador",
    "fundadores", "aniversario", "historia", "creada", "creado", "creacion",
    "inauguro", "inaugurada", "inaugurado", "nacio", "surgio", "antiguedad",
}
FRASES_HISTORIA = re.compile(r"\b(se creo|fue creada|cuantos anos tiene|que edad tiene)\b")
PALABRAS_INSTITUCION = {"upq", "universidad", "politecnica", "escuela", "uni"}

GENERAL_MESSAGE = (
    "La Universidad Politécnica de Querétaro (UPQ) es una universidad pública ubicada "
    "en el municipio de El Marqués, Querétaro. Inició actividades en 2006 y ofrece "
    "programas con modelo por competencias: ingenierías (Mecatrónica, Manufactura "
    "Avanzada, Tecnología Automotriz, Tecnologías de la Información e Innovación "
    "Digital, y Datos e Inteligencia Artificial), licenciaturas (Administración, y "
    "Comercio Internacional y Aduanas) y posgrados. Sus carreras tienen salida "
    "intermedia como Técnico Superior Universitario (TSU) y se cursan por "
    "cuatrimestres, con estancias y estadías en empresas. ¿Quieres saber algo más, "
    "como admisiones, costos o becas?"
)

# "¿Qué es la UPQ?" y variantes: tras quitar estas palabras de relleno solo deben
# quedar nombres de la institución, y debe aparecer un disparador. Así "¿qué es la
# estadía en la UPQ?" sigue yendo al clasificador.
DISPARADORES_GENERAL = {
    "es", "hablame", "cuentame", "dime", "explicame", "informacion", "general",
    "dedica", "conoces",
}
RELLENO_GENERAL = DISPARADORES_GENERAL | {
    "que", "la", "el", "un", "una", "de", "del", "sobre", "acerca", "me", "a", "se",
    "quiero", "saber", "queretaro", "mas", "algo", "tu", "en",
}

SII_URL = "https://sistemaintegral.upq.edu.mx/alumnos.php/"


def enlazar_sii(texto: str) -> str:
    """Convierte la mención del SII en un enlace Markdown al portal de alumnos."""
    if "sistemaintegral.upq.edu.mx" in texto:
        return texto.replace(
            "sistemaintegral.upq.edu.mx", f"[sistemaintegral.upq.edu.mx]({SII_URL})", 1
        )
    return re.sub(r"\bSII\b", f"[SII]({SII_URL})", texto, count=1)


def es_pregunta_historia(texto_limpio: str) -> bool:
    """Detecta preguntas sobre la fundación o historia de la UPQ."""
    tokens = set(texto_limpio.split())
    if not tokens & PALABRAS_INSTITUCION:
        return False
    return bool(tokens & PALABRAS_HISTORIA) or bool(FRASES_HISTORIA.search(texto_limpio))


def es_pregunta_general(texto_limpio: str) -> bool:
    """Detecta preguntas generales del tipo "¿Qué es la UPQ?"."""
    tokens = set(texto_limpio.split())
    if not tokens & PALABRAS_INSTITUCION or not tokens & DISPARADORES_GENERAL:
        return False
    return tokens - RELLENO_GENERAL <= PALABRAS_INSTITUCION


def detectar_cortesia(texto_limpio: str) -> str | None:
    """Devuelve 'saludo' o 'despedida' si el mensaje es solo de cortesía, si no None."""
    tokens = set(texto_limpio.split())
    if not tokens or not tokens <= PALABRAS_CORTESIA:
        return None
    if tokens & NUCLEO_DESPEDIDA:
        return "despedida"
    if tokens & NUCLEO_SALUDO:
        return "saludo"
    return None



st.set_page_config(
    page_title="Chatbot",
    layout="centered",
)


@st.cache_resource
def cargar_artefactos(ruta_modelo: Path, ruta_vectorizador: Path):
    """Carga el clasificador entrenado y el vectorizador TF-IDF."""
    modelo = joblib.load(ruta_modelo)
    vectorizador = joblib.load(ruta_vectorizador)
    return modelo, vectorizador


@st.cache_resource
def cargar_detector(ruta_detector: Path):
    """Carga el detector de consultas fuera de dominio (None si no existe)."""
    return joblib.load(ruta_detector) if ruta_detector.exists() else None


# Prefijos de términos que solo tienen sentido en el contexto universitario. Si la
# consulta contiene alguno, nunca se descarta como fuera de dominio aunque el
# detector dude (p. ej. "como pido una beca"). Palabras ambiguas como "carrera",
# "costo", "horario" o "examen" NO van aquí: "carrera de caballos" debe rechazarse.
TERMINOS_DOMINIO = re.compile(
    r"\b(upq|politecnica|universidad|uni|beca|kardex|colegiatura|cuatri|estadia|"
    r"estancia|practica|servicio social|titul|sii|inscri|reinscri|admision|aspirante|"
    r"ficha|ingenieria|licenciatura|tsu|maestria|carreras|constancia|credencial|"
    r"control escolar|moodle|classroom|qrobus|calificacion|califs|materia|alumno|"
    r"egel|ceneval|idioma|ingles|biblioteca|laboratorio|cardenales|vinculacion|"
    r"baja temporal|nuevo ingreso|plan de estudio)"
)
UMBRAL_FUERA_DOMINIO = 0.5


def es_fuera_de_dominio(texto_limpio: str, detector) -> bool:
    """True si la consulta no trata sobre la UPQ.

    Combina un léxico de términos universitarios (que siempre acepta) con el
    detector binario entrenado en src/entrenamiento.py.
    """
    if detector is None or TERMINOS_DOMINIO.search(texto_limpio):
        return False
    prob_fuera = float(detector.predict_proba([texto_limpio])[0][list(detector.classes_).index(0)])
    return prob_fuera >= UMBRAL_FUERA_DOMINIO


@st.cache_data
def cargar_respuestas(ruta_csv: Path, mtime: float | None = None) -> dict[str, str]:
    """Construye el diccionario {intencion: respuesta_oficial} leyendo data/corpus_upq.csv.

    `mtime` (fecha de modificación del CSV) solo forma parte de la clave del caché:
    cuando el archivo cambia, Streamlit vuelve a leerlo en lugar de servir la copia vieja.
    """
    df = pd.read_csv(ruta_csv, encoding="utf-8")
    columnas_requeridas = {"intencion", "respuesta_oficial"}
    if not columnas_requeridas.issubset(df.columns):
        raise ValueError(
            "El archivo data/corpus_upq.csv debe contener las columnas 'intencion' y 'respuesta_oficial'."
        )
    df_unico = df.dropna(subset=["intencion", "respuesta_oficial"]).drop_duplicates(
        subset=["intencion"]
    )
    respuestas = dict(
        zip(
            df_unico["intencion"].astype(str),
            df_unico["respuesta_oficial"].astype(str).map(enlazar_sii),
        )
    )
    respuestas["_fallback"] = FALLBACK_MESSAGE
    return respuestas


def responder_consulta(
    consulta: str,
    modelo,
    vectorizador,
    respuestas: dict[str, str],
    umbral: float,
    detector=None,
) -> tuple[str, str, float, bool, list[tuple[str, float]]]:
    """Clasifica la consulta y devuelve:
    (respuesta, intencion_ganadora, confianza, es_fallback, top3_candidatas)
    """
    texto_limpio = limpiar_texto(consulta)
    fallback = respuestas.get("_fallback", FALLBACK_MESSAGE)

    # Contrato técnico: longitud mínima de 2 caracteres en el texto limpio
    if not texto_limpio or len(texto_limpio) < 2:
        return fallback, "ninguna", 0.0, True, []

    # Saludos y agradecimientos se atienden con una regla antes del clasificador
    cortesia = detectar_cortesia(texto_limpio)
    if cortesia == "saludo":
        return SALUDO_MESSAGE, "saludo", 1.0, False, []
    if cortesia == "despedida":
        return DESPEDIDA_MESSAGE, "despedida", 1.0, False, []
    if es_pregunta_historia(texto_limpio):
        return HISTORIA_MESSAGE, "historia", 1.0, False, []
    if es_pregunta_general(texto_limpio):
        return GENERAL_MESSAGE, "informacion_general", 1.0, False, []

    if detector is None:
        detector = cargar_detector(DETECTOR_PATH)
    if es_fuera_de_dominio(texto_limpio, detector):
        return fallback, "fuera_de_dominio", 0.0, True, []

    X_vectorizado = vectorizador.transform([texto_limpio])
    probabilidades = modelo.predict_proba(X_vectorizado)[0]

    # Ordenar probabilidades de mayor a menor para extraer Top-3
    indices_ordenados = np.argsort(probabilidades)[::-1]
    indice_max = int(indices_ordenados[0])
    confianza = float(probabilidades[indice_max])
    intencion = str(modelo.classes_[indice_max])

    top3 = [
        (str(modelo.classes_[i]), float(probabilidades[i]))
        for i in indices_ordenados[:3]
    ]

    # Criterio de fallback por umbral de confianza calibrado
    if confianza < umbral:
        return fallback, intencion, confianza, True, top3

    respuesta = respuestas.get(intencion, fallback)
    return respuesta, intencion, confianza, False, top3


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
            value=0.46,
            step=0.01,
            help="Valor óptimo calibrado en la Fase 4 (0.46). Consultas con confianza máxima menor activarán el mensaje de respaldo.",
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

    # Renderizar historial de mensajes
    for mensaje in st.session_state.messages:
        with st.chat_message(mensaje["role"]):
            st.markdown(mensaje["content"])
            if modo_depuracion and mensaje["role"] == "assistant":
                intencion = mensaje.get("intencion", "desconocida")
                confianza = mensaje.get("confianza", 0.0)
                estado = " (FALLBACK ACTIVADO)" if mensaje.get("es_fallback") else " (RESPUESTA OFICIAL)"
                top3 = mensaje.get("top3", [])

                st.caption(
                    f"**Intención:** `{intencion}`{estado} | **Confianza:** **{confianza * 100:.1f}%**"
                )
                if top3:
                    detalles_top3 = " • ".join(
                        [f"`{clase}`: **{prob * 100:.1f}%**" for clase, prob in top3]
                    )
                    st.caption(f"**Top-3 candidatas:** {detalles_top3}")

    prompt = st.chat_input("Escribe tu pregunta sobre la UPQ...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        respuesta, intencion, confianza, es_fallback, top3 = responder_consulta(
            prompt, modelo, vectorizador, respuestas, umbral_confianza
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
                estado = " (FALLBACK ACTIVADO)" if es_fallback else " (RESPUESTA OFICIAL)"
                st.caption(
                    f"**Intención:** `{intencion}`{estado} | **Confianza:** **{confianza * 100:.1f}%**"
                )
                if top3:
                    detalles_top3 = " • ".join(
                        [f"`{clase}`: **{prob * 100:.1f}%**" for clase, prob in top3]
                    )
                    st.caption(f"**Top-3 candidatas:** {detalles_top3}")

        # El sidebar ya se dibujó antes de guardar: recargar para que el chat
        # recién creado aparezca en el historial.
        if es_chat_nuevo:
            st.rerun()


if __name__ == "__main__":
    main()
