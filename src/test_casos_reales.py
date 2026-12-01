"""Batería de casos de usuario real para app.py (reglas de cortesía/historia + modelo).

Uso:  python src/test_casos_reales.py
Sale con código 1 si alguna prueba obligatoria falla. Las limitaciones conocidas
del modelo (OOD que superan el umbral, consultas de 1 palabra con poca señal) se
reportan como informativas y no hacen fallar la ejecución.
"""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app import (  # noqa: E402
    CORPUS_PATH,
    MODEL_PATH,
    SII_URL,
    VECTORIZER_PATH,
    cargar_artefactos,
    cargar_respuestas,
    responder_consulta,
)
from src.inferencia import cargar_umbral_calibrado  # noqa: E402

# Mismo umbral que usa app.py por defecto (reports/metrics.json)
UMBRAL = cargar_umbral_calibrado()
FB = "FALLBACK"

# (categoría, consulta, esperado). "esperado" puede ser una intención, "FALLBACK"
# o una tupla de intenciones aceptables.
OBLIGATORIAS: list[tuple[str, str, object]] = [
    # A. Preguntas naturales inéditas
    ("A", "¿Qué necesito para hacer el examen de admisión?", "admisiones"),
    ("A", "¿Qué carreras tiene la UPQ?", "oferta_educativa"),
    ("A", "¿Cuánto tengo que pagar por cuatrimestre?", "costos_pagos"),
    ("A", "¿Cómo pido una beca?", "becas"),
    ("A", "¿Cuándo empiezan las clases?", "calendario_horarios"),
    ("A", "¿Cuándo se hace la estadía en empresa?", "estancias_estadias"),
    ("A", "¿Cuántas horas de servicio social tengo que hacer?", "servicio_social"),
    ("A", "¿Qué opciones de titulación hay?", "titulacion"),
    ("A", "¿Dónde tomo clases de inglés?", "idiomas_ingles"),
    ("A", "¿Cómo llego a la universidad en camión?", "ubicacion_transporte"),
    ("A", "¿Hay equipo de fútbol en la UPQ?", "actividades_extracurriculares"),
    ("A", "¿A qué hora abre la biblioteca?", "biblioteca_instalaciones"),
    ("A", "Se me olvidó mi contraseña del SII, ¿cómo la recupero?", "plataforma_sistemas"),
    ("A", "¿Cuál es el teléfono de la universidad?", "contacto_directorio"),
    # C. Ortografía / jerga
    ("C", "cuanto sale el cuatri y donde pago", "costos_pagos"),
    ("C", "donde checo mis califs en el sii", "plataforma_sistemas"),
    ("C", "q camion qrobus me deja en la poli", "ubicacion_transporte"),
    ("C", "info de servicio sosial", "servicio_social"),
    ("C", "nesecito una konstancia de estudios", "servicios_escolares"),
    # SII. Procesos del Sistema Integral de Información
    ("SII", "¿Cómo hago la liberación de mi servicio social?", "servicio_social"),
    ("SII", "¿Dónde checo Pagos en Proceso y Pagos Realizados?", "costos_pagos"),
    ("SII", "Ya pagué en el banco pero no aparece liberado mi pago en el sistema", "costos_pagos"),
    ("SII", "¿Cómo contesto la evaluación docente para poder ver mis calificaciones?", "plataforma_sistemas"),
    ("SII", "¿Dónde veo mi avance reticular en el SII?", "plataforma_sistemas"),
    ("SII", "¿Dónde descargo la carta de liberación de mi estadía en el SII?", "estancias_estadias"),
    ("SII", "¿Dónde reviso el estatus y porcentaje de mi beca en el SII?", "becas"),
    ("SII", "¿Cómo saco mi folio de aspirante en el Módulo de Admisiones del SII?", "admisiones"),
    # E. Cortesía
    ("E", "hola", "saludo"),
    ("E", "buenos días", "saludo"),
    ("E", "hola buenas tardes", "saludo"),
    ("E", "qué tal", "saludo"),
    ("E", "muchas gracias", "despedida"),
    ("E", "gracias por tu ayuda", "despedida"),
    ("E", "gracias por la información", "despedida"),
    ("E", "ok gracias, hasta luego", "despedida"),
    ("E", "hola, ¿cómo pido una beca en la UPQ?", "becas"),
    ("E", "Hola, ¿cómo tramito una beca por promedio?", "becas"),
    # H. Historia (regla) — verdaderos positivos
    ("H", "¿Cuándo se fundó la UPQ?", "historia"),
    ("H", "¿En qué año se creó la universidad?", "historia"),
    ("H", "Cuéntame la historia de la UPQ", "historia"),
    ("H", "¿Cuántos años tiene la UPQ?", "historia"),
    ("H", "¿Cuál es la antigüedad de la politécnica?", "historia"),
    # H. Historia (regla) — falsos positivos que NO deben disparar historia
    ("H-FP", "¿Cuántos años dura una ingeniería en la UPQ?", "oferta_educativa"),
    ("H-FP", "Creo que perdí mi credencial de la UPQ", ("servicios_escolares", FB)),
    ("H-FP", "Creo que no puedo entrar al SII de la universidad", "plataforma_sistemas"),
    ("H-FP", "¿Quién fundó Microsoft?", FB),
    # E-FP. Cortesía — no debe absorber consultas
    ("E-FP", "qué días", ("calendario_horarios", FB)),
    ("E-FP", "cómo está", FB),
    # G. Entradas inválidas
    ("G", "", FB),
    ("G", "   ", FB),
    ("G", "?", FB),
    ("G", "12345", FB),
    ("G", "😀🎓", FB),
    ("G", "<script>alert(1)</script>", FB),
    # F. OOD que sí se rechazan
    ("F", "¿Quién es el presidente de México?", FB),
    ("F", "Dame una receta de enchiladas", FB),
    ("F", "¿Cómo está el clima hoy en Querétaro?", FB),
    ("F", "¿Qué es una red neuronal?", FB),
    ("F", "¿Cuál es la capital de Japón?", FB),
]

# Limitaciones conocidas de TF-IDF: solo se reportan.
INFORMATIVAS: list[tuple[str, str, object]] = [
    ("A", "Necesito mi kárdex, ¿dónde lo pido?", "servicios_escolares"),
    ("F", "¿Cuál es la historia de México?", FB),
    ("B", "costos", "costos_pagos"),
    ("B", "admisiones", "admisiones"),
    ("B", "ubicacion", "ubicacion_transporte"),
    ("C", "komo me inskribo a la upq", "admisiones"),
    ("F", "¿Cuánto cuesta un iPhone 16?", FB),
    ("F", "Resuelve la integral de x cuadrada", FB),
    ("F", "¿Qué hora es?", FB),
    ("F", "¿Cuándo juega el Cruz Azul?", FB),
    ("F", "¿Cuándo se fundó la UNAM?", FB),
]


def evaluar(casos, modelo, vectorizador, respuestas) -> int:
    fallos = 0
    for cat, consulta, esperado in casos:
        resp, intencion, conf, es_fb, _ = responder_consulta(
            consulta, modelo, vectorizador, respuestas, UMBRAL
        )
        obtenido = FB if es_fb else intencion
        aceptables = esperado if isinstance(esperado, tuple) else (esperado,)
        ok = obtenido in aceptables
        fallos += not ok
        detalle = f"(top: {intencion} {conf:.1%})" if es_fb else f"{conf:.1%}"
        print(f"  {'✓' if ok else '✗'} [{cat:4s}] {consulta[:52]!r:56s} → {obtenido:28s} {detalle}"
              + ("" if ok else f"   esperado: {'/'.join(aceptables)}"))
    return fallos


def main() -> int:
    modelo, vectorizador = cargar_artefactos(MODEL_PATH, VECTORIZER_PATH)
    respuestas = cargar_respuestas(CORPUS_PATH)

    print(f"OBLIGATORIAS (umbral {UMBRAL}):")
    fallos = evaluar(OBLIGATORIAS, modelo, vectorizador, respuestas)

    print("\nLINK SII:")
    resp, *_ = responder_consulta("Se me olvidó mi contraseña del SII",
                                  modelo, vectorizador, respuestas, UMBRAL)
    link_ok = f"]({SII_URL})" in resp
    fallos += not link_ok
    print(f"  {'✓' if link_ok else '✗'} respuesta de plataforma_sistemas contiene enlace Markdown al SII")

    print("\nINFORMATIVAS (limitaciones conocidas, no cuentan como fallo):")
    evaluar(INFORMATIVAS, modelo, vectorizador, respuestas)

    total = len(OBLIGATORIAS) + 1
    print(f"\nResultado: {total - fallos}/{total} obligatorias pasan.")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
