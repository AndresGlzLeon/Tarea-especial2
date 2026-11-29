# Cronograma de Trabajo y Acuerdos del Equipo (`chatbot-upq`)

Planificación oficial del equipo y seguimiento consolidado en `main` (tras integrar las ramas `origin/fernanda` y `origin/Marco`) para la **Tarea Especial 2/2: Modelo matemático de ML con aprendizaje supervisado para el manejo y recuperación de información oficial de la UPQ**.

- **Fecha límite de entrega:** Martes 1 de diciembre, 11:00 a.m.
- **Revisión presencial:** Martes 1 de diciembre y jueves 3 de diciembre.

---

## 1. Integrantes y Distribución de Roles

| Rol | Integrante | Responsabilidad Principal | Entregables Clave |
| :--- | :--- | :--- | :--- |
| **Ingeniería de Datos, Calibración y Pruebas** | **Marco Trejo** | Curaduría y expansión del corpus a 15 intenciones (54 variantes por clase, 810 filas), calibración de fallback OOD (`0.46`), exportación de `.pkl` y pruebas automatizadas. | `data/corpus_upq.csv`, `src/validate_corpus.py`, `src/entrenamiento.py`, `src/test_app.py` |
| **Preprocesamiento y Modelado (ML)** | **Fernanda López** | Limpieza de texto (`limpiar_texto`), desarrollo y evaluación del notebook (split 80/20, TF-IDF solo en train, CV 5-fold y comparativa de 3 modelos). | `src/preprocess.py`, `notebooks/entrenamiento_evaluacion.ipynb`, `models/*.pkl`, `reports/*` |
| **Arquitectura, Interfaz, Integración y Repo** | **Andrés González** | Arquitectura base del proyecto, contratos técnicos, interfaz conversacional en Streamlit, integración de ramas en `main` y documentación final. | `app.py`, `requirements.txt`, `README.md`, `docs/*` |

---

## 2. Cronograma de Actividades por Fase (23 nov – 1 dic)

| Fase | Fechas | Actividad | Responsable | Estado | Entregable Verificable |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Fase 1** | 23 nov | Cierre de contratos técnicos, definición de las 15 intenciones oficiales de la UPQ y creación del script validador de calidad de datos. | Andrés González / Equipo | `Completado` | `docs/CONTRATOS.md`, `src/validate_corpus.py` |
| **Fase 2** | 23–25 nov | Expansión del corpus a 15 intenciones × 54 variantes (**810 filas**) y verificación manual de cada respuesta oficial contra `www.upq.mx`. | Marco Trejo | `Completado` | `data/corpus_upq.csv` validado (`exit code 0`) |
| **Fase 3** | 26 nov | Ejecución completa del Jupyter Notebook (split 80/20 estratificado, TF-IDF solo en train, CV 5-fold con `Pipeline` y comparativa de 3 modelos). | Fernanda López | `Completado` | `notebooks/entrenamiento_evaluacion.ipynb` con salidas visibles |
| **Fase 4** | 27 nov | Análisis automático de errores, justificación técnica del ganador (`CalibratedClassifierCV(LinearSVC)`, `F1 Test = 0.8167`, `CV = 0.8124 ± 0.0170`), calibración OOD (`0.46`) y exportación de `.pkl`. | Marco Trejo | `Completado` | `models/modelo.pkl`, `models/vectorizador.pkl`, `reports/*` |
| **Fase 5** | 28 nov | Integración final en Streamlit (`app.py`), umbral calibrado (`0.46`), botones de pruebas rápidas, modo depuración Top-3 y batería de pruebas (`src/test_app.py`). | Marco Trejo / Andrés González | `Completado` | `app.py`, `src/test_app.py` (15/15 válidas, 8/8 borde, 6/6 typos, 6/8 OOD) |
| **Fase 6** | 29 nov | Integración final en `main`, actualización de nombres y URL en `README.md`, `git push origin main` y prueba de instalación limpia desde cero. | Andrés González / Equipo | `En progreso` | `README.md`, `requirements.txt` y entorno limpio verificados |
| **Fase 7** | 30 nov | Ensayo de defensa presencial (TF-IDF, prevención de data leakage, CV 5-fold, matrices de confusión, análisis de errores y fallback `0.46`) y permisos de lectura del repositorio. | Todos | `Pendiente` | Repositorio auditado y listo en GitHub |
| **Entrega** | 1 dic (< 11:00 a.m.) | Envío de la liga del repositorio en Classroom incluyendo los nombres completos de todos los integrantes. | Andrés González | `Pendiente` | Entrega confirmada en Classroom |

---

## 3. Acuerdos de Calidad y Git

1. **Fuente única de datos:** Toda relación `intencion -> respuesta_oficial` vive exclusivamente en `data/corpus_upq.csv` con exactamente 3 columnas (`texto,intencion,respuesta_oficial`).
2. **Flujo de ramas obligatorio:** Trabajar en ramas de equipo/feature e integrar hacia `main` revisando conflictos y validando antes de subir.
3. **Versionado de artefactos:** Los archivos `models/modelo.pkl` y `models/vectorizador.pkl` se mantienen versionados en Git mediante `!models/*.pkl` en `.gitignore`.
4. **Regla de validación continua:** Cualquier modificación en `data/corpus_upq.csv` o `src/preprocess.py` exige correr `python src/validate_corpus.py`, re-ejecutar el notebook completo con salidas guardadas y comprobar `python src/test_app.py` y `streamlit run app.py`.

---

## 4. Checklist Consolidado de Progreso en `main`

| # | Bloque / Área | Tarea / Entregable | Archivo / Ubicación | Responsable | Estado |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | **A. Contratos y Datos** | Actualizar `docs/CONTRATOS.md` y `docs/CRONOGRAMA.md` con reglas de volumen y flujo Git | `docs/` | Andrés González | ✅ `Completado` |
| 2 | **A. Contratos y Datos** | Implementar validador automático de calidad de datos con exit code `0`/`1` | `src/validate_corpus.py` | Marco Trejo | ✅ `Completado` |
| 3 | **A. Contratos y Datos** | Escalar corpus a 15 intenciones oficiales × 54 variantes (**810 filas**) sin nulos ni duplicados | `data/corpus_upq.csv` | Marco Trejo | ✅ `Completado` |
| 4 | **A. Contratos y Datos** | Verificar manualmente cada respuesta oficial contra el portal vigente `www.upq.mx` | `data/corpus_upq.csv` | Marco Trejo | ✅ `Completado` |
| 5 | **B. Modelado ML** | Implementar y mantener `limpiar_texto` consistente entre entrenamiento e inferencia | `src/preprocess.py` | Fernanda López | ✅ `Completado` |
| 6 | **B. Modelado ML** | Ejecutar notebook completo (80/20, TF-IDF en train, 3 modelos, CV 5-fold, matrices, errores, OOD) | `notebooks/entrenamiento_evaluacion.ipynb` | Fernanda López / Marco Trejo | ✅ `Completado` |
| 7 | **B. Modelado ML** | Exportar `models/vectorizador.pkl` y `models/modelo.pkl` (15 clases, 5,238 términos) y reportes | `models/*.pkl`, `reports/*`, `.gitignore` | Marco Trejo | ✅ `Completado` |
| 8 | **C. Interfaz Streamlit** | Calibrar umbral de fallback (`0.46`), botones de pruebas rápidas y Top-3 en modo depuración | `app.py` | Marco Trejo / Andrés González | ✅ `Completado` |
| 9 | **C. Interfaz Streamlit** | Ejecutar batería de pruebas (válidas, borde `< 2 chars`, errores ortográficos y OOD) | `src/test_app.py` | Marco Trejo | ✅ `Completado` |
| 10 | **D. Integración Git** | Integrar ramas de compañeros (`origin/fernanda` y `origin/Marco`) en `main` | `main` | Andrés González | ✅ `Completado` |
| 11 | **D. Cierre y Entrega** | Colocar nombres completos de los integrantes en `README.md` y `docs/CRONOGRAMA.md`, y poner URL real del repo en `README.md` | `README.md`, `docs/` | Andrés González | ✅ `Completado` |
| 12 | **D. Cierre y Entrega** | Hacer `git push origin main` y verificar instalación limpia desde cero en un nuevo `.venv` (`pip install -r requirements.txt` + `streamlit run app.py`) | `requirements.txt`, `README.md` | Todos | ⏳ `Pendiente` |
| 13 | **D. Cierre y Entrega** | Verificar permiso de lectura del profesor en GitHub, ensayar defensa presencial y subir liga a Classroom (< 1 dic, 11:00 a.m.) | GitHub / Classroom | Todos | ⏳ `Pendiente` |
