# Cronograma de Trabajo y Avance Real del Equipo (`chatbot-upq`)

Planificación oficial del equipo y registro del **avance real verificado contra el historial de commits en Git** (`main` y `origin/main`) para la **Tarea Especial 2/2: Modelo matemático de ML con aprendizaje supervisado para el manejo y recuperación de información oficial de la UPQ**.

- **Fecha límite de entrega:** Martes 1 de diciembre, 11:00 a.m.
- **Revisión presencial:** Martes 1 de diciembre y jueves 3 de diciembre.

---

## 1. Integrantes, Usuarios Git y Aportes Reales Verificados

| Integrante | Usuario Git | Rol Real (según historial de commits) | Entregables Ejecutados |
| :--- | :--- | :--- | :--- |
| **Andrés González** | `AndresGlzLeon` | **Arquitectura Base, Preprocesamiento, Integración y Documentación** | Esqueleto inicial (`4a2ddc9`), refactorización a CSV + notebook + contratos (`ec9b1b4`), `src/preprocess.py`, `app.py` base y fix (`92d2595`), flujo de trabajo (`21c6ba6`), merges a `main` (`213ec7b`, `fd2c506`) y actualización de `README.md`/`docs/` (`f25d4aa`, `900982a`). |
| **Marco Trejo** | `Infiernox23` | **Corpus de Datos, Entrenamiento Final, Calibración OOD e Inferencia** | Validador `src/validate_corpus.py` y corpus de 375 filas (`68af775`), expansión final del corpus a **810 filas** (15 × 54), `src/entrenamiento.py`, Fase 4 en notebook (análisis de errores, calibración OOD `0.46`, exportación de `models/*.pkl` y `reports/*`), actualización de `app.py` (Top-3 y pruebas rápidas) y `src/test_app.py` (`3a4a378`). |
| **Fernanda López** | `marfer246` | **Evaluación ML (Fase 3) y Pulido de Entorno/Documentación (Fase 6)** | Estructura inicial `src/entrenamiento.py` (`4ca9c62`), **Implementación Fase 3** en `notebooks/entrenamiento_evaluacion.ipynb` (CV 5-fold con `Pipeline`, comparativa formal de 3 modelos y justificación técnica, `2772d77`), sección de requisitos previos en `README.md` y versión de `scikit-learn==1.9.1` en `requirements.txt` (`0bf75c6`). |

---

## 2. Cronograma de Actividades por Fase — Avance Real (19 nov – 1 dic)

| Fase | Fechas | Actividad | Quién lo realizó (Git) | Commits de respaldo | Estado | Entregable Verificable |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **Fase 0** | 19–20 nov | Creación del esqueleto del proyecto, `src/preprocess.py` (`limpiar_texto`), `app.py` inicial, migración a CSV de 3 columnas y notebook base. | **Andrés González** | `4a2ddc9`, `ec9b1b4` | `Completado` | Estructura base funcional en `main` |
| **Fase 1** | 23–25 nov | Cierre de contratos técnicos (`docs/CONTRATOS.md`), flujo de trabajo en ramas, creación de `src/entrenamiento.py` base y validador automático `src/validate_corpus.py`. | **Andrés González**, **Fernanda López** y **Marco Trejo** | `21c6ba6`, `4ca9c62`, `68af775` | `Completado` | `docs/CONTRATOS.md`, `src/validate_corpus.py` |
| **Fase 2** | 25–28 nov | Expansión del corpus oficial de la UPQ (primero a 375 filas y luego a **810 filas**: 15 intenciones × 54 variantes) y validación automática sin nulos ni duplicados. | **Marco Trejo** | `68af775`, `3a4a378` | `Completado` | `data/corpus_upq.csv` validado (`exit code 0`) |
| **Fase 3** | 26 nov | Implementación en `notebooks/entrenamiento_evaluacion.ipynb`: split 80/20 estratificado, TF-IDF solo en train, validación cruzada 5-fold con `Pipeline`, comparativa de 3 modelos y justificación técnica. | **Fernanda López** | `2772d77` | `Completado` | `notebooks/entrenamiento_evaluacion.ipynb` (Fase 3) |
| **Fase 4** | 28 nov | Análisis automático de errores, calibración de fallback con consultas OOD (`0.46`), script reproducible `src/entrenamiento.py` y exportación final de `models/*.pkl` y `reports/*` (`F1 Test = 0.8167`, `CV = 0.8124 ± 0.0170`). | **Marco Trejo** | `3a4a378` | `Completado` | `models/modelo.pkl`, `models/vectorizador.pkl`, `reports/*`, `src/entrenamiento.py` |
| **Fase 5** | 28 nov | Actualización de `app.py` (umbral `0.46`, mensaje de fallback con 15 temas, pruebas rápidas y Top-3 en modo depuración) y batería automatizada `src/test_app.py`. | **Marco Trejo** (mejora y pruebas) · **Andrés González** (base y fix) | `92d2595`, `3a4a378` | `Completado` | `app.py`, `src/test_app.py` (15/15 válidas, 8/8 borde, 6/6 typos, 6/8 OOD) |
| **Fase 6** | 28–29 nov | Integración de todas las ramas en `main`, nombres del equipo, URL oficial, requisitos previos en `README.md`, `scikit-learn==1.9.1` sin BOM y prueba de instalación limpia en `.venv` nuevo. | **Andrés González** (merges, `README.md`, validación limpia) · **Fernanda López** (requisitos y `requirements.txt`) | `fd2c506`, `f25d4aa`, `900982a`, `0bf75c6` | `Completado` | `README.md`, `requirements.txt` y entorno limpio verificados |
| **Fase 7** | 30 nov | Ensayo de defensa presencial (TF-IDF, prevención de *data leakage*, CV 5-fold, matrices de confusión, análisis de errores y fallback `0.46`) y verificación de permisos de lectura en GitHub. | **Todos** (Andrés, Marco, Fernanda) | — | `Pendiente` | Repositorio auditado y equipo listo para defensa |
| **Entrega** | 1 dic (< 11:00 a.m.) | Envío de la liga del repositorio en Classroom mencionando los nombres completos de los tres integrantes. | **Andrés González** / Equipo | — | `Pendiente` | Entrega confirmada en Classroom |

---

## 3. Acuerdos de Calidad y Git

1. **Fuente única de datos:** Toda relación `intencion -> respuesta_oficial` vive exclusivamente en `data/corpus_upq.csv` con exactamente 3 columnas (`texto,intencion,respuesta_oficial`).
2. **Flujo de ramas obligatorio:** Trabajar en ramas de equipo/feature e integrar hacia `main` revisando conflictos y validando antes de subir.
3. **Versionado de artefactos:** Los archivos `models/modelo.pkl` y `models/vectorizador.pkl` se mantienen versionados en Git mediante `!models/*.pkl` en `.gitignore`.
4. **Regla de validación continua:** Cualquier modificación en `data/corpus_upq.csv` o `src/preprocess.py` exige correr `python src/validate_corpus.py`, re-ejecutar el entrenamiento/notebook con salidas guardadas y comprobar `python src/test_app.py` y `streamlit run app.py`.

---

## 4. Checklist de Avance Real en `main`

| # | Bloque / Área | Tarea / Entregable | Archivo / Ubicación | Realizado por (Git) | Estado |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | **A. Arquitectura y Contratos** | Crear esqueleto base, `.gitignore` (`!models/*.pkl`), `docs/CONTRATOS.md` y flujo de trabajo | `.gitignore`, `docs/` | **Andrés González** (`4a2ddc9`, `ec9b1b4`, `21c6ba6`) | ✅ `Completado` |
| 2 | **A. Arquitectura y Contratos** | Implementar `limpiar_texto` consistente entre entrenamiento e inferencia | `src/preprocess.py` | **Andrés González** (`4a2ddc9`) | ✅ `Completado` |
| 3 | **B. Corpus y Validación** | Implementar validador automático de calidad de datos con exit code `0`/`1` | `src/validate_corpus.py` | **Marco Trejo** (`68af775`, `3a4a378`) | ✅ `Completado` |
| 4 | **B. Corpus y Validación** | Escalar corpus a 15 intenciones oficiales × 54 variantes (**810 filas**) sin nulos ni duplicados | `data/corpus_upq.csv` | **Marco Trejo** (`68af775`, `3a4a378`) | ✅ `Completado` |
| 5 | **C. Modelado y Evaluación ML** | Implementar Fase 3 en notebook (split 80/20, TF-IDF en train, CV 5-fold con `Pipeline` y comparativa) | `notebooks/entrenamiento_evaluacion.ipynb` | **Fernanda López** (`2772d77`) | ✅ `Completado` |
| 6 | **C. Modelado y Evaluación ML** | Implementar Fase 4 (análisis de errores, calibración OOD `0.46`, `src/entrenamiento.py` y exportación `.pkl`/`reports/`) | `notebooks/`, `src/entrenamiento.py`, `models/`, `reports/` | **Marco Trejo** (`3a4a378`) | ✅ `Completado` |
| 7 | **D. Interfaz Streamlit** | Desarrollar `app.py` base, corregir `SyntaxError` e integrar umbral `0.46`, pruebas rápidas y Top-3 | `app.py` | **Andrés González** (`4a2ddc9`, `92d2595`) y **Marco Trejo** (`3a4a378`) | ✅ `Completado` |
| 8 | **D. Interfaz Streamlit** | Crear y ejecutar batería automatizada de pruebas (válidas, borde `< 2 chars`, typos y OOD) | `src/test_app.py` | **Marco Trejo** (`3a4a378`) | ✅ `Completado` |
| 9 | **E. Integración y Documentación** | Integrar ramas `origin/fernanda` y `origin/Marco` en `main`, actualizar nombres, URL y resultados en `README.md` | `main`, `README.md`, `docs/` | **Andrés González** (`213ec7b`, `fd2c506`, `f25d4aa`, `900982a`) | ✅ `Completado` |
| 10 | **E. Integración y Documentación** | Agregar sección de requisitos previos en `README.md` y fijar `scikit-learn==1.9.1` en `requirements.txt` | `README.md`, `requirements.txt` | **Fernanda López** (`0bf75c6` en `origin/main`) | ✅ `Completado` |
| 11 | **F. Cierre y Entrega** | Sincronizar `main` con `origin/main`, limpiar BOM de `requirements.txt`, verificar instalación limpia en `.venv` nuevo y subir a `origin/main` | `requirements.txt`, `README.md`, `docs/` | **Andrés González** | ✅ `Completado` |
| 12 | **F. Cierre y Entrega** | Verificar permiso de lectura del profesor en GitHub, ensayar defensa presencial y entregar liga en Classroom (< 1 dic, 11:00 a.m.) | GitHub / Classroom | **Todos** | ⏳ `Pendiente` |
