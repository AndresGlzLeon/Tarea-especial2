# Cronograma de Trabajo y Avance Real del Equipo (`chatbot-upq`)

Planificación oficial del equipo y registro del **avance real verificado contra el historial de commits en Git** (`main` y `origin/main`) para la **Tarea Especial 2/2: Modelo matemático de ML con aprendizaje supervisado para el manejo y recuperación de información oficial de la UPQ**.

- **Fecha límite de entrega:** Martes 1 de diciembre, 11:00 a.m.
- **Revisión presencial:** Martes 1 de diciembre y jueves 3 de diciembre.

### Estado final del proyecto (commit `35d8890`)

| Elemento | Valor final |
| :--- | :--- |
| Corpus `data/corpus_upq.csv` | **1206 filas**, 15 intenciones (70–98 variantes por intención) |
| Vectorizador `models/vectorizador.pkl` | TF-IDF híbrido con `FeatureUnion`: palabras `(1, 2)` + caracteres `char_wb (2, 5)`, ambos con `sublinear_tf=True` |
| Modelo `models/modelo.pkl` | `CalibratedClassifierCV(LinearSVC)` — F1 macro test **0.8887**, CV 5-fold **0.8694 ± 0.0209** |
| Detector `models/detector_ood.pkl` | Clasificador binario UPQ vs. fuera de dominio — F1 macro CV 0.8876 ± 0.0153 |
| Umbral de fallback | **0.56**, calibrado en el entrenamiento y leído por `app.py` desde `reports/metrics.json` |
| Lógica de inferencia | `src/inferencia.py` (reglas, fallback en dos capas y respuesta oficial); `app.py` solo contiene la interfaz |
| Pruebas | `validate_corpus.py` ✅ · `test_casos_reales.py` 60/60 ✅ · `test_app.py` ✅ (OOD independiente 54/63 = 85.7 %) |

---

## 1. Integrantes, Usuarios Git y Aportes Reales Verificados

| Integrante | Usuario Git | Rol Real (según historial de commits) | Entregables Ejecutados |
| :--- | :--- | :--- | :--- |
| **Andrés González** | `AndresGlzLeon` | **Arquitectura Base, Preprocesamiento, Fallback, Interfaz, Integración y Documentación** | Esqueleto inicial (`4a2ddc9`), refactorización a CSV + notebook + contratos (`ec9b1b4`), `src/preprocess.py`, `app.py` base y fix (`92d2595`), flujo de trabajo (`21c6ba6`), merges a `main` (`213ec7b`, `fd2c506`, `16bce87`), `README.md`/`docs/` (`f25d4aa`, `900982a`), TF-IDF híbrido con `FeatureUnion`, detector `detector_ood.pkl`, `data/fuera_dominio.csv` y `src/test_casos_reales.py` (`89068d2`), historial de chats `src/historial.py` (`d5751bb`), corrección de datos de estadías (`57acce6`) e integración final: notebook alineado con `src/entrenamiento.py`, `src/inferencia.py`, umbral dinámico desde `reports/metrics.json`, preguntas de prueba fuera de dominio (hoy filas `uso=prueba` de `data/fuera_dominio.csv`), `README.md` y `requirements.txt` con versiones fijas (`35d8890`). |
| **Marco Trejo** | `Infiernox23` | **Corpus de Datos, Entrenamiento Final, Calibración OOD e Inferencia** | Validador `src/validate_corpus.py` y corpus de 375 filas (`68af775`), expansión del corpus a 810 filas (15 × 54), `src/entrenamiento.py`, Fase 4 en notebook (análisis de errores, calibración OOD, exportación de `models/*.pkl` y `reports/*`), actualización de `app.py` (Top-3 y pruebas rápidas) y `src/test_app.py` (`3a4a378`), y extensión final del corpus con información del SII hasta **1206 filas** (`881e08e`, `08f556d`). |
| **Fernanda López** | `marfer246` | **Evaluación ML (Fase 3), Entorno/Documentación y Pruebas OOD** | Estructura inicial `src/entrenamiento.py` (`4ca9c62`), **Implementación Fase 3** en `notebooks/entrenamiento_evaluacion.ipynb` (CV 5-fold con `Pipeline`, comparativa formal de 3 modelos y justificación técnica, `2772d77`), requisitos previos en `README.md` y `scikit-learn==1.9.1` en `requirements.txt` (`0bf75c6`), prueba ampliada de fuera de dominio por categorías en `src/test_app.py` y opción `--solo-detector` en `src/entrenamiento.py` (`7587b40`). |

---

## 2. Cronograma de Actividades por Fase — Avance Real (19 nov – 1 dic)

| Fase | Fechas | Actividad | Quién lo realizó (Git) | Commits de respaldo | Estado | Entregable Verificable |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **Fase 0** | 19–20 nov | Creación del esqueleto del proyecto, `src/preprocess.py` (`limpiar_texto`), `app.py` inicial, migración a CSV de 3 columnas y notebook base. | **Andrés González** | `4a2ddc9`, `ec9b1b4` | `Completado` | Estructura base funcional en `main` |
| **Fase 1** | 23–25 nov | Cierre de contratos técnicos (`docs/CONTRATOS.md`), flujo de trabajo en ramas, creación de `src/entrenamiento.py` base y validador automático `src/validate_corpus.py`. | **Andrés González**, **Fernanda López** y **Marco Trejo** | `21c6ba6`, `4ca9c62`, `68af775` | `Completado` | `docs/CONTRATOS.md`, `src/validate_corpus.py` |
| **Fase 2** | 25–28 nov | Expansión del corpus oficial de la UPQ (primero a 375 filas y luego a 810 filas: 15 intenciones × 54 variantes) y validación automática sin nulos ni duplicados. *Ampliado después a 1206 filas en la Fase 9.* | **Marco Trejo** | `68af775`, `3a4a378` | `Completado` | `data/corpus_upq.csv` validado (`exit code 0`) |
| **Fase 3** | 26 nov | Implementación en `notebooks/entrenamiento_evaluacion.ipynb`: split 80/20 estratificado, TF-IDF solo en train, validación cruzada 5-fold con `Pipeline`, comparativa de 3 modelos y justificación técnica. | **Fernanda López** | `2772d77` | `Completado` | `notebooks/entrenamiento_evaluacion.ipynb` (Fase 3) |
| **Fase 4** | 28 nov | Análisis automático de errores, calibración de fallback con consultas OOD, script reproducible `src/entrenamiento.py` y exportación de `models/*.pkl` y `reports/*`. *Valores de esa versión (TF-IDF de palabras, 810 filas): umbral 0.46, F1 test 0.8167; reemplazados por los finales de la Fase 11.* | **Marco Trejo** | `3a4a378` | `Completado` | `models/modelo.pkl`, `models/vectorizador.pkl`, `reports/*`, `src/entrenamiento.py` |
| **Fase 5** | 28 nov | Actualización de `app.py` (mensaje de fallback con 15 temas, pruebas rápidas y Top-3 en modo depuración) y batería automatizada `src/test_app.py`. | **Marco Trejo** (mejora y pruebas) · **Andrés González** (base y fix) | `92d2595`, `3a4a378` | `Completado` | `app.py`, `src/test_app.py` |
| **Fase 6** | 28–29 nov | Integración de todas las ramas en `main`, nombres del equipo, URL oficial, requisitos previos en `README.md`, `scikit-learn==1.9.1` sin BOM y prueba de instalación limpia en `.venv` nuevo. | **Andrés González** (merges, `README.md`, validación limpia) · **Fernanda López** (requisitos y `requirements.txt`) | `fd2c506`, `f25d4aa`, `900982a`, `0bf75c6`, `16bce87` | `Completado` | `README.md`, `requirements.txt` y entorno limpio verificados |
| **Fase 7** | 29–30 nov | Fallback en dos capas: TF-IDF híbrido con `FeatureUnion` (palabras + caracteres `char_wb`), detector binario `models/detector_ood.pkl` entrenado con `data/fuera_dominio.csv`, léxico de dominio y batería `src/test_casos_reales.py`. | **Andrés González** | `89068d2` | `Completado` | `models/detector_ood.pkl`, `data/fuera_dominio.csv`, `src/test_casos_reales.py` |
| **Fase 8** | 30 nov | Historial de conversaciones en la interfaz (nuevo chat, reabrir y eliminar). | **Andrés González** | `d5751bb` | `Completado` | `src/historial.py`, barra lateral de `app.py` |
| **Fase 9** | 30 nov | Extensión del corpus con procesos del SII hasta **1206 filas** y corrección de datos de estadías; reentrenamiento de artefactos. | **Marco Trejo** (corpus SII) · **Andrés González** (corrección) | `881e08e`, `08f556d`, `57acce6` | `Completado` | `data/corpus_upq.csv` (1206 filas), `models/*.pkl`, `reports/metrics.json` |
| **Fase 10** | 1 dic | Prueba de fuera de dominio ampliada por categorías con conjunto independiente y opción `--solo-detector` para reentrenar únicamente el detector. | **Fernanda López** | `7587b40` | `Completado` | `src/test_app.py`, `src/entrenamiento.py --solo-detector` |
| **Fase 11** | 1 dic | Integración final: notebook re-ejecutado e idéntico a `src/entrenamiento.py` (1206 filas, F1 0.8887, CV 0.8694, umbral 0.56), lógica movida a `src/inferencia.py`, `app.py` lee el umbral de `reports/metrics.json`, 55 preguntas de prueba fuera de dominio sin traslape con el entrenamiento (unificadas después en `data/fuera_dominio.csv` con la columna `uso`), `README.md` y `requirements.txt` con versiones fijas. | **Andrés González** | `35d8890` | `Completado` | Notebook, `src/inferencia.py`, `app.py`, `README.md`, `requirements.txt`, pruebas en verde |
| **Fase 12** | 30 nov – 1 dic | Ensayo de defensa presencial (TF-IDF híbrido, prevención de *data leakage*, CV 5-fold, matrices de confusión, análisis de errores y fallback en dos capas con umbral 0.56) y verificación de permisos de lectura en GitHub (repositorio público). | **Todos** (Andrés, Marco, Fernanda) | — | `Completado` | Repositorio auditado y equipo listo para defensa |
| **Entrega** | 1 dic (< 11:00 a.m.) | Envío de la liga del repositorio en Classroom mencionando los nombres completos de los tres integrantes. | **Andrés González** / Equipo | — | `Pendiente` | Entrega confirmada en Classroom |

---

## 3. Acuerdos de Calidad y Git

1. **Fuente única de datos:** Toda relación `intencion -> respuesta_oficial` vive exclusivamente en `data/corpus_upq.csv` con exactamente 3 columnas (`texto,intencion,respuesta_oficial`).
2. **Flujo de ramas obligatorio:** Trabajar en ramas de equipo/feature e integrar hacia `main` revisando conflictos y validando antes de subir.
3. **Versionado de artefactos:** Los archivos `models/modelo.pkl`, `models/vectorizador.pkl` y `models/detector_ood.pkl` se mantienen versionados en Git mediante `!models/*.pkl` en `.gitignore`.
4. **Una sola fuente de entrenamiento:** El notebook importa las funciones de `src/entrenamiento.py` (`crear_vectorizador`, `crear_clasificadores`, `exportar_artefactos`, etc.), por lo que ambos producen exactamente los mismos artefactos y métricas.
5. **Regla de validación continua:** Cualquier modificación en `data/corpus_upq.csv` o `src/preprocess.py` exige correr `python src/validate_corpus.py`, re-ejecutar `python src/entrenamiento.py` y el notebook con salidas guardadas, y comprobar `python src/test_app.py`, `python src/test_casos_reales.py` y `streamlit run app.py`.

---

## 4. Checklist de Avance Real en `main`

| # | Bloque / Área | Tarea / Entregable | Archivo / Ubicación | Realizado por (Git) | Estado |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | **A. Arquitectura y Contratos** | Crear esqueleto base, `.gitignore` (`!models/*.pkl`), `docs/CONTRATOS.md` y flujo de trabajo | `.gitignore`, `docs/` | **Andrés González** (`4a2ddc9`, `ec9b1b4`, `21c6ba6`) | ✅ `Completado` |
| 2 | **A. Arquitectura y Contratos** | Implementar `limpiar_texto` consistente entre entrenamiento e inferencia | `src/preprocess.py` | **Andrés González** (`4a2ddc9`) | ✅ `Completado` |
| 3 | **B. Corpus y Validación** | Implementar validador automático de calidad de datos con exit code `0`/`1` | `src/validate_corpus.py` | **Marco Trejo** (`68af775`, `3a4a378`) | ✅ `Completado` |
| 4 | **B. Corpus y Validación** | Escalar corpus a 15 intenciones oficiales (**1206 filas**, 70–98 variantes por intención) sin nulos ni duplicados | `data/corpus_upq.csv` | **Marco Trejo** (`68af775`, `3a4a378`, `881e08e`, `08f556d`) · **Andrés González** (`57acce6`) | ✅ `Completado` |
| 5 | **C. Modelado y Evaluación ML** | Implementar Fase 3 en notebook (split 80/20, TF-IDF en train, CV 5-fold con `Pipeline` y comparativa) | `notebooks/entrenamiento_evaluacion.ipynb` | **Fernanda López** (`2772d77`) | ✅ `Completado` |
| 6 | **C. Modelado y Evaluación ML** | Implementar Fase 4 (análisis de errores, calibración OOD, `src/entrenamiento.py` y exportación `.pkl`/`reports/`) | `notebooks/`, `src/entrenamiento.py`, `models/`, `reports/` | **Marco Trejo** (`3a4a378`) | ✅ `Completado` |
| 7 | **C. Modelado y Evaluación ML** | TF-IDF híbrido con `FeatureUnion` y detector fuera de dominio `detector_ood.pkl` | `src/entrenamiento.py`, `models/detector_ood.pkl`, `data/fuera_dominio.csv` | **Andrés González** (`89068d2`) | ✅ `Completado` |
| 8 | **C. Modelado y Evaluación ML** | Alinear notebook con `src/entrenamiento.py` y re-ejecutarlo (F1 0.8887, CV 0.8694, umbral 0.56) | `notebooks/entrenamiento_evaluacion.ipynb`, `reports/metrics.json` | **Andrés González** (`35d8890`) | ✅ `Completado` |
| 9 | **D. Interfaz Streamlit** | Desarrollar `app.py` base, corregir `SyntaxError`, pruebas rápidas y Top-3 | `app.py` | **Andrés González** (`4a2ddc9`, `92d2595`) y **Marco Trejo** (`3a4a378`) | ✅ `Completado` |
| 10 | **D. Interfaz Streamlit** | Historial de chats en la barra lateral | `src/historial.py`, `app.py` | **Andrés González** (`d5751bb`) | ✅ `Completado` |
| 11 | **D. Interfaz Streamlit** | Mover reglas y fallback a `src/inferencia.py` y leer el umbral por defecto (0.56) desde `reports/metrics.json` | `src/inferencia.py`, `app.py` | **Andrés González** (`35d8890`) | ✅ `Completado` |
| 12 | **D. Interfaz Streamlit** | Baterías automatizadas de pruebas (válidas, borde `< 2 chars`, typos, OOD y casos reales) | `src/test_app.py`, `src/test_casos_reales.py` | **Marco Trejo** (`3a4a378`) · **Andrés González** (`89068d2`) · **Fernanda López** (`7587b40`) | ✅ `Completado` |
| 13 | **D. Interfaz Streamlit** | Conjunto independiente de prueba fuera de dominio, sin traslape con el entrenamiento (filas `uso=prueba`) | `data/fuera_dominio.csv` | **Andrés González** (`35d8890`) | ✅ `Completado` |
| 14 | **E. Integración y Documentación** | Integrar ramas `origin/fernanda` y `origin/Marco` en `main`, actualizar nombres, URL y resultados en `README.md` | `main`, `README.md`, `docs/` | **Andrés González** (`213ec7b`, `fd2c506`, `f25d4aa`, `900982a`, `16bce87`) | ✅ `Completado` |
| 15 | **E. Integración y Documentación** | Agregar sección de requisitos previos en `README.md` y fijar `scikit-learn==1.9.1` en `requirements.txt` | `README.md`, `requirements.txt` | **Fernanda López** (`0bf75c6`) | ✅ `Completado` |
| 16 | **E. Integración y Documentación** | `README.md` con cifras finales y `requirements.txt` con todas las versiones fijas | `README.md`, `requirements.txt` | **Andrés González** (`35d8890`) | ✅ `Completado` |
| 17 | **F. Cierre y Entrega** | Sincronizar `main` con `origin/main`, verificar instalación y pruebas desde un clon limpio | `main` | **Andrés González** | ✅ `Completado` |
| 18 | **F. Cierre y Entrega** | Verificar permiso de lectura en GitHub (repositorio público) y ensayar defensa presencial | GitHub | **Todos** | ✅ `Completado` |
| 19 | **F. Cierre y Entrega** | Entregar liga en Classroom (< 1 dic, 11:00 a.m.) | Classroom | **Andrés González** / Equipo | ⏳ `Pendiente` |
