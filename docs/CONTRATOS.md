# Contratos Técnicos del Proyecto (`chatbot-upq`)

Este documento define los acuerdos de interfaz, formatos de datos, artefactos de Machine Learning y reglas de colaboración del equipo para garantizar una integración limpia, reproducible y auditable entre el corpus, el preprocesamiento, el entrenamiento (script y Jupyter Notebook), la lógica de inferencia y la aplicación en Streamlit.

---

## 1. Contrato de Datos (`data/corpus_upq.csv`)

- **Ruta única:** `data/corpus_upq.csv` (prohibido usar archivos JSON o fuentes externas adicionales para las respuestas de las intenciones).
- **Codificación:** `UTF-8` estricta.
- **Separador:** Coma (`,`), con comillas dobles (`"..."`) en campos que contengan comas.
- **Esquema obligatorio (exactamente 3 columnas):**
  1. `texto` (`str`): Pregunta o consulta formulada por el usuario, aspirante o estudiante.
  2. `intencion` (`str`): Etiqueta de clase supervisada en formato `snake_case` estricto (`^[a-z0-9]+(?:_[a-z0-9]+)*$`), sin acentos, sin mayúsculas ni espacios sobrantes.
  3. `respuesta_oficial` (`str`): Respuesta institucional única asociada a la intención correspondiente.
- **Volumen mínimo obligatorio:**
  - Entre **10 y 15 intenciones** oficiales de la UPQ.
  - Al menos **20 variantes únicas** de preguntas por intención.
- **Estado final del corpus:** **1206 filas**, **15 intenciones** y entre **70 y 98 variantes** por intención (incluye procesos del Sistema Integral de Información).
- **Reglas estrictas de integridad (verificadas automáticamente por `src/validate_corpus.py`):**
  - **0 valores nulos** y **0 cadenas vacías** (o solo espacios) en cualquiera de las 3 columnas.
  - **0 duplicados exactos** en la columna `texto` en todo el corpus.
  - **1 única `respuesta_oficial` por `intencion`**: todas las filas con la misma `intencion` deben contener exactamente la misma cadena en `respuesta_oficial`, para que `src/inferencia.py` (`cargar_respuestas`) construya el diccionario `{intencion: respuesta_oficial}` directamente desde el CSV.
  - **Sin clase de respaldo en el CSV:** los casos fuera de dominio o de baja confianza se manejan con el fallback en dos capas de `src/inferencia.py` (detector fuera de dominio + umbral de confianza), no con una intención del corpus.

### Catálogo de 15 intenciones oficiales de la UPQ

| # | Intención (`snake_case`) | Alcance semántico |
| :---: | :--- | :--- |
| 1 | `admisiones` | Convocatorias de ingreso, fichas, examen de admisión, registro y requisitos de aspirantes |
| 2 | `oferta_educativa` | Ingenierías, licenciaturas, posgrados, modelo cuatrimestral y planes de estudio |
| 3 | `costos_pagos` | Tabulador de cuotas, líneas de captura, Multipagos, bancos autorizados y recargos |
| 4 | `becas` | Becas institucionales (excelencia, socioeconómica, deportiva, cultural), externas y renovación |
| 5 | `servicios_escolares` | Constancias, kardex, credenciales, reinscripciones, bajas, seguro facultativo IMSS |
| 6 | `calendario_horarios` | Fechas de inicio/fin de cuatrimestre, vacaciones, exámenes y horarios de atención/clases |
| 7 | `estancias_estadias` | Estancia I, Estancia II, Estadía profesional, cartas de presentación y liberación |
| 8 | `servicio_social` | Requisitos de créditos, horas obligatorias, registro, reportes y carta de liberación |
| 9 | `titulacion` | Modalidades de titulación, requisitos académicos, trámite de título y cédula profesional |
| 10 | `idiomas_ingles` | Niveles de inglés obligatorios, examen de colocación, certificaciones y centro de idiomas |
| 11 | `ubicacion_transporte` | Dirección del campus (Carretera Estatal 420 S/N, El Marqués, Qro.), rutas y transporte |
| 12 | `actividades_extracurriculares` | Talleres culturales, equipos deportivos, clubes estudiantiles y actividades formativas |
| 13 | `biblioteca_instalaciones` | Préstamo de libros, salas de estudio, laboratorios, cafetería y servicios del campus |
| 14 | `plataforma_sistemas` | Sistema Integral de Información (SII), correo institucional, aula virtual y recuperación de contraseña |
| 15 | `contacto_directorio` | Teléfonos oficiales, correos de departamentos, portal institucional y redes oficiales |

### Datos auxiliares de fuera de dominio

Todas las preguntas ajenas a la UPQ viven en un solo archivo, `data/fuera_dominio.csv` (UTF-8), con las columnas `texto,uso,categoria`. No contiene respuestas.

| Valor de `uso` | Filas | `categoria` | Para qué se usa |
| :--- | :---: | :--- | :--- |
| `entrenamiento` | 215 | vacía | Ejemplos negativos para **entrenar** `models/detector_ood.pkl` (`src/entrenamiento.py` filtra solo estas filas). |
| `prueba` | 55 | 11 categorías (comida, deportes, trámites de gobierno, palabras ambiguas…) | Conjunto **independiente** para **evaluar** el fallback en `src/test_app.py`. Nunca se usa para entrenar. |

- **Regla anti-contaminación:** ninguna pregunta con `uso=prueba` puede coincidir con una de `uso=entrenamiento` tras `limpiar_texto`; `src/test_app.py` lo verifica y falla si hay contaminación.

---

## 2. Contrato de Validación de Datos (`src/validate_corpus.py`)

- **Comando:** `python src/validate_corpus.py`
- **Verificaciones automatizadas:** codificación UTF-8, exactamente 3 columnas requeridas, cero nulos/vacíos, entre 10 y 15 intenciones válidas en `snake_case`, mínimo 20 variantes únicas por intención, cero duplicados exactos en `texto` y consistencia 1 a 1 entre `intencion` y `respuesta_oficial`.
- **Códigos de salida:** `0` si el corpus cumple el 100% del contrato; `1` si existe cualquier incumplimiento.

---

## 3. Contrato de Preprocesamiento (`src/preprocess.py`)

- **Función pública:** `limpiar_texto(texto: str) -> str`
- **Comportamiento acordado:**
  1. Si la entrada no es `str` (por ejemplo `None` o `NaN`) o está vacía, devuelve `""`.
  2. Convierte todo el texto a minúsculas.
  3. Elimina acentos y diacríticos mediante normalización Unicode `NFD`.
  4. Elimina signos de puntuación y caracteres no alfanuméricos (`[^a-z0-9\s]`).
  5. Colapsa espacios múltiples y recorta espacios iniciales y finales.
- **Uso obligatorio:** `src/entrenamiento.py`, `notebooks/entrenamiento_evaluacion.ipynb` y `src/inferencia.py` deben aplicar `limpiar_texto` antes de vectorizar cualquier texto, para que el modelo vea el mismo tipo de texto al entrenar y al responder.

---

## 4. Contrato de Entrenamiento y Artefactos (`src/entrenamiento.py` y `notebooks/entrenamiento_evaluacion.ipynb`)

- **Restricción de tecnología:** Algoritmos de aprendizaje supervisado 100% locales en Python (`scikit-learn`). Prohibido el uso de APIs comerciales, LLMs o servicios externos.
- **Una sola fuente de verdad:** `src/entrenamiento.py` define el pipeline (`crear_vectorizador`, `crear_clasificadores`, `entrenar_y_evaluar`, `validacion_cruzada`, `analisis_errores`, `calibracion_ood`, `entrenar_detector_ood`, `tabla_comparativa`, `exportar_artefactos`). El notebook importa estas funciones, por lo que `python src/entrenamiento.py` y la ejecución del notebook producen exactamente los mismos artefactos y métricas.
- **Partición de datos:** `train_test_split` con proporción **80% entrenamiento / 20% prueba**, `stratify=y` y `random_state=42` (964 / 242 preguntas).
- **Vectorización (`crear_vectorizador`):** TF-IDF híbrido con `FeatureUnion`:
  - `palabras`: `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)`.
  - `caracteres`: `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)`, que da tolerancia a faltas de ortografía y abreviaturas.
- **Prevención de fuga de datos (*data leakage*):**
  - El vectorizador se ajusta **únicamente** con `X_train` (`fit_transform`); `X_test` solo se transforma (`transform`).
  - En validación cruzada (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), cada pliegue encapsula su propio vectorizador dentro de un `Pipeline` ajustado exclusivamente con los datos de entrenamiento del pliegue.
- **Modelos comparados sobre la misma partición (`crear_clasificadores`):**
  1. `LogisticRegression(max_iter=1000, random_state=42)`
  2. `CalibratedClassifierCV(LinearSVC(random_state=42, dual="auto"), cv=3)`
  3. `MultinomialNB()`
- **Criterio de selección:** Mayor `F1-score macro` en el conjunto de prueba, respaldado por validación cruzada estratificada (5 folds), matrices de confusión, análisis de errores y justificación escrita en el notebook. **Ganador:** `CalibratedClassifierCV(LinearSVC)` con F1 macro test **0.8887** y CV **0.8694 ± 0.0209**.
- **Calibración del umbral de fallback (`calibracion_ood`):** se compara la confianza máxima del modelo en las preguntas válidas de prueba contra 30 consultas fuera de dominio (`CONSULTAS_OOD`), se prueban umbrales de 0.10 a 0.89 y se elige el que maximiza *(% válidas aceptadas) + (% ajenas rechazadas)*. **Umbral final: 0.56**, guardado en `reports/metrics.json` (`umbral_fallback_calibrado`).
- **Detector fuera de dominio (`entrenar_detector_ood`):** `Pipeline` con el mismo vectorizador híbrido + `CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3)`, entrenado con las preguntas del corpus (clase 1) y las filas `uso=entrenamiento` de `data/fuera_dominio.csv` (clase 0). Se evalúa con CV 5-fold (F1 macro 0.8876 ± 0.0153) y con `CONSULTAS_OOD`, que no forman parte de su entrenamiento.
  - `python src/entrenamiento.py --solo-detector` reentrena únicamente el detector, sin tocar `modelo.pkl`, `vectorizador.pkl` ni `reports/metrics.json`.
- **Artefactos exportados (`exportar_artefactos`, con `joblib.dump` y versionados en Git):**
  - `models/vectorizador.pkl`: `FeatureUnion` TF-IDF entrenado.
  - `models/modelo.pkl`: Clasificador ganador con soporte para `predict_proba` y atributo `classes_`.
  - `models/detector_ood.pkl`: Detector binario UPQ (1) vs. fuera de dominio (0).
  - `reports/metrics.json`: métricas de los 3 modelos (test y CV), ganador, umbral calibrado, tamaños de los conjuntos y métricas del detector.
  - `reports/confusion_matrix_*.png`, `reports/confusion_matrices_comparativa.png` y `reports/calibracion_ood.png`, además de las salidas y gráficas guardadas en el notebook.

---

## 5. Contrato de Inferencia e Interfaz (`src/inferencia.py` y `app.py`)

- **Separación de responsabilidades:**
  - `src/inferencia.py`: carga de artefactos, lectura del umbral, reglas de conversación, fallback en dos capas y búsqueda de la respuesta oficial (`responder_consulta`). No depende de Streamlit.
  - `app.py`: solo la interfaz de Streamlit (chat, barra lateral, historial y modo depuración). Carga los artefactos en caché, recibe el input del usuario, llama a `responder_consulta` y muestra la respuesta. Re-exporta `CORPUS_PATH`, `MODEL_PATH`, `VECTORIZER_PATH`, `DETECTOR_PATH`, `SII_URL`, `TERMINOS_DOMINIO`, `cargar_artefactos`, `cargar_respuestas` y `responder_consulta` para las pruebas en `src/test_*.py`.
- **Entradas requeridas al iniciar:**
  - `models/modelo.pkl`
  - `models/vectorizador.pkl`
  - `data/corpus_upq.csv`
  - `models/detector_ood.pkl` (si falta, se omite la capa 1 del fallback)
  - `reports/metrics.json` (si falta o es inválido, el umbral por defecto es `0.5`)
- **Responsabilidad estricta:** ni `app.py` ni `src/inferencia.py` entrenan modelos ni consultan servicios externos.
- **Umbral de confianza:** `cargar_umbral_calibrado()` lee `umbral_fallback_calibrado` de `reports/metrics.json` (**0.56**). Es el valor por defecto del slider de `app.py` y el que usan `src/test_app.py` y `src/test_casos_reales.py`.
- **Flujo de inferencia por consulta (`responder_consulta`):**
  1. Limpiar la pregunta con `limpiar_texto(consulta)`; si el texto limpio está vacío o tiene menos de 2 caracteres, devolver el mensaje de respaldo.
  2. Reglas de conversación que no son intenciones del corpus: saludos y despedidas, historia de la UPQ y "¿qué es la UPQ?".
  3. **Fallback capa 1 — fuera de dominio:** si la consulta no contiene términos universitarios (`TERMINOS_DOMINIO`) y `detector_ood.pkl` estima probabilidad de "fuera de dominio" ≥ 0.5, devolver el mensaje de respaldo.
  4. Transformar el texto limpio con `vectorizador.transform([texto_limpio])` y calcular `modelo.predict_proba(X_vectorizado)[0]`.
  5. Obtener la intención con mayor probabilidad (`confianza = max(probabilidades)`) y el Top-3 de intenciones candidatas.
  6. **Fallback capa 2 — umbral:** si `confianza < umbral` (0.56 por defecto), devolver el mensaje de respaldo, que lista brevemente los temas soportados; en caso contrario, devolver `respuestas[intencion]`.
- **Mensajes fuera del CSV:** el mensaje de respaldo y las respuestas de las reglas de conversación (saludo, despedida, historia, información general) se definen exclusivamente en `src/inferencia.py`.

---

## 6. Flujo de Trabajo en Git y Reglas de Integración

### Flujo real seguido por el equipo

- **Ramas personales para el trabajo grande:** las primeras fases se desarrollaron en `origin/fernanda` (evaluación en notebook) y `origin/Marco` (corpus, entrenamiento final y pruebas), y se integraron a `main` con merges (`213ec7b`, `fd2c506`). Se creó `origin/backup_main` como respaldo de `main`.
- **Commits directos a `main` para los cambios del cierre:** la extensión del corpus, el fallback, el historial de chats, la interfaz y la integración final se subieron directamente a `main` (no se usaron Pull Requests).
- **Conflictos:** cuando el remoto tenía cambios nuevos, se hizo `git pull --rebase origin main` (o `git fetch` + revisión con `git diff`) antes de `push`, resolviendo los conflictos a mano y conservando el trabajo de todos.
- **Responsables por área** (ver `docs/CRONOGRAMA.md`):
  - Datos: `data/corpus_upq.csv`, `data/fuera_dominio.csv` y `src/validate_corpus.py`.
  - Modelo: `src/preprocess.py`, `src/entrenamiento.py`, `notebooks/entrenamiento_evaluacion.ipynb`, `models/` y `reports/`.
  - Interfaz y documentación: `src/inferencia.py`, `app.py`, `src/historial.py`, `requirements.txt`, `README.md` y `docs/`.

### Verificación obligatoria antes de cada `push` a `main`

1. Ejecutar `python src/validate_corpus.py` y confirmar código de salida `0`.
2. Siempre que cambien `data/corpus_upq.csv`, `data/fuera_dominio.csv` o `src/preprocess.py`, re-ejecutar `python src/entrenamiento.py` y todas las celdas de `notebooks/entrenamiento_evaluacion.ipynb` (guardando salidas y gráficas), y confirmar que el notebook, `reports/metrics.json` y `README.md` muestran las mismas cifras.
3. Regenerar y confirmar que `models/modelo.pkl`, `models/vectorizador.pkl` y `models/detector_ood.pkl` estén actualizados y rastreados por Git (`!models/*.pkl` en `.gitignore`).
4. Ejecutar `python src/test_app.py` y `python src/test_casos_reales.py` (código de salida `0`), comprobar sintaxis (`python -m py_compile src/preprocess.py src/validate_corpus.py src/inferencia.py src/entrenamiento.py app.py`) y verificar que `streamlit run app.py` arranque sin errores.
5. Hacer `git pull --rebase origin main` antes de `git push` y usar mensajes de commit descriptivos.
