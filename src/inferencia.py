"""Lógica de inferencia del chatbot FAQ de la UPQ (sin dependencias de Streamlit).

Flujo de `responder_consulta`:

1. Limpieza del texto con `limpiar_texto` (mismo preprocesamiento que en el entrenamiento).
2. Reglas de conversación que no son intenciones del corpus: saludos/despedidas,
   historia de la UPQ y "¿qué es la UPQ?".
3. Fallback capa 1: `detector_ood.pkl` (clasificador binario UPQ vs. fuera de dominio).
4. Clasificación de la intención con `modelo.pkl` + `vectorizador.pkl`.
5. Fallback capa 2: si la confianza máxima es menor al umbral calibrado
   (`reports/metrics.json`), se responde con el mensaje de respaldo.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocess import limpiar_texto

# ── Rutas de artefactos ───────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "modelo.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizador.pkl"
DETECTOR_PATH = BASE_DIR / "models" / "detector_ood.pkl"
CORPUS_PATH = BASE_DIR / "data" / "corpus_upq.csv"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"

# Umbral usado solo si reports/metrics.json falta o está dañado.
UMBRAL_POR_DEFECTO = 0.5
# Probabilidad mínima de "fuera de dominio" para que el detector rechace la consulta.
UMBRAL_FUERA_DOMINIO = 0.5

SII_URL = "https://sistemaintegral.upq.edu.mx/alumnos.php/"

TEMAS = (
    "admisiones, oferta educativa e ingenierías, "
    "costos y pagos (colegiaturas), becas, servicios escolares (constancias, kárdex), "
    "calendario y horarios, estancias y estadías, servicio social, titulación, "
    "cursos de idiomas (inglés), transporte y ubicación del campus, actividades "
    "culturales y deportivas, biblioteca y laboratorios, plataforma del SII o "
    "directorio de contacto institucional"
)

FALLBACK_MESSAGE = (
    "Lo siento, no estoy seguro de haber entendido tu consulta sobre la UPQ. "
    "Por favor intenta reformular tu pregunta o verificar palabras clave. "
    f"Puedo orientarte en temas como: {TEMAS}."
)

SALUDO_MESSAGE = (
    "¡Hola! Soy el asistente virtual de la Universidad Politécnica de Querétaro. "
    f"Puedo ayudarte con dudas sobre: {TEMAS}. ¿En qué te puedo ayudar?"
)

DESPEDIDA_MESSAGE = (
    "¡Con gusto! Si tienes otra duda sobre la UPQ, aquí estaré para ayudarte."
)

HISTORIA_MESSAGE = (
    "La Universidad Politécnica de Querétaro (UPQ) se fundó oficialmente mediante "
    "decreto publicado el 25 de octubre de 2005 en el diario oficial \"La Sombra de "
    "Arteaga\". Sin embargo, inició sus actividades académicas el 30 de enero de 2006, "
    "con una matrícula inicial de 270 alumnos y tres ingenierías: Sistemas "
    "Computacionales, Mecatrónica y Procesos de Manufactura Avanzada."
)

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

# ── Reglas de cortesía ────────────────────────────────────────────────────────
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

# ── Reglas de historia ────────────────────────────────────────────────────────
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

# ── Reglas de "¿qué es la UPQ?" ───────────────────────────────────────────────
# Tras quitar estas palabras de relleno solo deben quedar nombres de la
# institución, y debe aparecer un disparador. Así "¿qué es la estadía en la UPQ?"
# sigue yendo al clasificador.
DISPARADORES_GENERAL = {
    "es", "hablame", "cuentame", "dime", "explicame", "informacion", "general",
    "dedica", "conoces",
}
RELLENO_GENERAL = DISPARADORES_GENERAL | {
    "que", "la", "el", "un", "una", "de", "del", "sobre", "acerca", "me", "a", "se",
    "quiero", "saber", "queretaro", "mas", "algo", "tu", "en",
}

# ── Léxico de dominio ─────────────────────────────────────────────────────────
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


# ── Carga de artefactos ───────────────────────────────────────────────────────
def cargar_artefactos(ruta_modelo: Path = MODEL_PATH, ruta_vectorizador: Path = VECTORIZER_PATH):
    """Carga el clasificador entrenado y el vectorizador TF-IDF."""
    return joblib.load(ruta_modelo), joblib.load(ruta_vectorizador)


@lru_cache(maxsize=None)
def cargar_detector(ruta_detector: Path = DETECTOR_PATH):
    """Carga el detector de consultas fuera de dominio (None si no existe)."""
    return joblib.load(ruta_detector) if ruta_detector.exists() else None


def cargar_umbral_calibrado(
    ruta_metricas: Path = METRICS_PATH, por_defecto: float = UMBRAL_POR_DEFECTO
) -> float:
    """Lee el umbral de fallback calibrado en el entrenamiento (`reports/metrics.json`).

    Si el archivo falta o no tiene un valor válido en [0, 1], devuelve `por_defecto`.
    """
    try:
        with Path(ruta_metricas).open(encoding="utf-8") as f:
            umbral = float(json.load(f)["umbral_fallback_calibrado"])
    except (OSError, ValueError, KeyError, TypeError):
        return por_defecto
    return umbral if 0.0 <= umbral <= 1.0 else por_defecto


def enlazar_sii(texto: str) -> str:
    """Convierte la mención del SII en un enlace Markdown al portal de alumnos."""
    if "sistemaintegral.upq.edu.mx" in texto:
        return texto.replace(
            "sistemaintegral.upq.edu.mx", f"[sistemaintegral.upq.edu.mx]({SII_URL})", 1
        )
    return re.sub(r"\bSII\b", f"[SII]({SII_URL})", texto, count=1)


def cargar_respuestas(ruta_csv: Path = CORPUS_PATH) -> dict[str, str]:
    """Construye el diccionario {intencion: respuesta_oficial} a partir del corpus."""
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


# ── Reglas previas al clasificador ────────────────────────────────────────────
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


def es_fuera_de_dominio(texto_limpio: str, detector) -> bool:
    """True si la consulta no trata sobre la UPQ (fallback capa 1).

    Combina un léxico de términos universitarios (que siempre acepta) con el
    detector binario entrenado en src/entrenamiento.py.
    """
    if detector is None or TERMINOS_DOMINIO.search(texto_limpio):
        return False
    clases = list(detector.classes_)
    prob_fuera = float(detector.predict_proba([texto_limpio])[0][clases.index(0)])
    return prob_fuera >= UMBRAL_FUERA_DOMINIO


# ── Inferencia principal ──────────────────────────────────────────────────────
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

    Si no se pasa `detector`, se carga `models/detector_ood.pkl` (si existe).
    """
    texto_limpio = limpiar_texto(consulta)
    fallback = respuestas.get("_fallback", FALLBACK_MESSAGE)

    # Contrato técnico: longitud mínima de 2 caracteres en el texto limpio
    if not texto_limpio or len(texto_limpio) < 2:
        return fallback, "ninguna", 0.0, True, []

    # Reglas de conversación que no forman parte de las 15 intenciones del corpus
    cortesia = detectar_cortesia(texto_limpio)
    if cortesia == "saludo":
        return SALUDO_MESSAGE, "saludo", 1.0, False, []
    if cortesia == "despedida":
        return DESPEDIDA_MESSAGE, "despedida", 1.0, False, []
    if es_pregunta_historia(texto_limpio):
        return HISTORIA_MESSAGE, "historia", 1.0, False, []
    if es_pregunta_general(texto_limpio):
        return GENERAL_MESSAGE, "informacion_general", 1.0, False, []

    # Fallback capa 1: detector binario de consultas ajenas a la UPQ
    if detector is None:
        detector = cargar_detector(DETECTOR_PATH)
    if es_fuera_de_dominio(texto_limpio, detector):
        return fallback, "fuera_de_dominio", 0.0, True, []

    # Clasificación supervisada de la intención
    X_vectorizado = vectorizador.transform([texto_limpio])
    probabilidades = modelo.predict_proba(X_vectorizado)[0]

    indices_ordenados = np.argsort(probabilidades)[::-1]
    indice_max = int(indices_ordenados[0])
    confianza = float(probabilidades[indice_max])
    intencion = str(modelo.classes_[indice_max])
    top3 = [
        (str(modelo.classes_[i]), float(probabilidades[i]))
        for i in indices_ordenados[:3]
    ]

    # Fallback capa 2: umbral de confianza calibrado
    if confianza < umbral:
        return fallback, intencion, confianza, True, top3

    return respuestas.get(intencion, fallback), intencion, confianza, False, top3
