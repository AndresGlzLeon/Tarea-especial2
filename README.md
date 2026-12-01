# Chatbot FAQ - UPQ (`chatbot-upq`)

Chatbot local para responder preguntas frecuentes de la Universidad Politécnica de Querétaro (UPQ). Utiliza clasificación supervisada con `TF-IDF` y `scikit-learn`, con interfaz en `Streamlit` y sin depender de APIs externas ni LLMs.

## Integrantes

| Integrante | Rol |
| :--- | :--- |
| **Marco Trejo** | Corpus de datos, entrenamiento final, calibración OOD y pruebas (`data/corpus_upq.csv`, `src/validate_corpus.py`, `src/entrenamiento.py`, `src/test_app.py`) |
| **Fernanda López** | Evaluación ML en notebook (Fase 3) y documentación/entorno (`notebooks/entrenamiento_evaluacion.ipynb`, `requirements.txt`, `README.md`) |
| **Andrés González** | Arquitectura base, preprocesamiento, interfaz Streamlit, integración Git y documentación (`src/preprocess.py`, `app.py`, `docs/`, `README.md`) |

## Cómo funciona

- **Corpus (`data/corpus_upq.csv`):** 1206 preguntas en 15 intenciones (de 70 a 98 variantes por intención), con columnas `texto`, `intencion` y `respuesta_oficial` (una respuesta oficial por intención). `data/fuera_dominio.csv` reúne las preguntas ajenas a la UPQ en columnas `texto`, `uso` y `categoria`: 215 con `uso=entrenamiento` entrenan el detector de fallback y 55 distintas con `uso=prueba` (11 categorías) solo se usan para evaluarlo en `src/test_app.py`.
- **Preprocesamiento (`src/preprocess.py`):** `limpiar_texto` pasa a minúsculas, quita acentos y signos de puntuación, y normaliza espacios. La misma función se usa al entrenar y en la app.
- **Vectorización TF-IDF híbrida:** `crear_vectorizador()` en `src/entrenamiento.py` une con `FeatureUnion` dos TF-IDF con `sublinear_tf=True`:
  - n-gramas de **palabras** `(1, 2)`: capturan términos y frases como "servicio social";
  - n-gramas de **caracteres** `char_wb (2, 5)`: fragmentos de letras dentro de cada palabra que hacen al modelo tolerante a faltas de ortografía y abreviaturas ("kardex"/"kárdex", "califs", "inskribo").
- **Entrenamiento (`src/entrenamiento.py` y `notebooks/entrenamiento_evaluacion.ipynb`):** partición estratificada 80/20 (`random_state=42`), vectorizador ajustado solo con train, comparación de 3 clasificadores con F1 macro y matrices de confusión, y validación cruzada de 5 pliegues con `Pipeline`. El notebook importa las funciones del script, así que ambos generan exactamente los mismos artefactos y métricas.
- **Fallback en dos capas:** un clasificador de intenciones siempre elige alguna intención, aunque la pregunta no sea sobre la UPQ. Por eso:
  1. `models/detector_ood.pkl` (clasificador binario UPQ vs. fuera de dominio) rechaza primero las consultas ajenas ("¿quién ganó el mundial?"). Las consultas con términos claramente universitarios (beca, kárdex, estadía, SII…) nunca se rechazan.
  2. Si la confianza máxima del modelo de intenciones es menor al **umbral calibrado de 0.56**, se responde con el mensaje de respaldo. El umbral se calcula al entrenar y se guarda en `reports/metrics.json`; `app.py` lo lee de ahí como valor por defecto.
- **Inferencia (`src/inferencia.py`):** limpieza, reglas de conversación (saludos, despedidas, historia de la UPQ y "¿qué es la UPQ?"), las dos capas de fallback y la búsqueda de la respuesta oficial.
- **Interfaz (`app.py`):** chat en Streamlit que carga los `.pkl`, llama a `responder_consulta` y muestra la respuesta. Incluye un modo de depuración con el Top-3 de intenciones.
- **Historial de chats (`src/historial.py`):** cada conversación se guarda como JSON en `historial/` (ignorada por Git). Desde la barra lateral se puede iniciar un chat nuevo, reabrir conversaciones anteriores o eliminarlas.

## Resultados

Conjunto de prueba: 242 preguntas (20 % estratificado). Fuente: `reports/metrics.json`.

| Modelo | Accuracy (Test) | Precision Macro | Recall Macro | F1 Macro (Test) | F1 Macro CV (5-fold) | Errores (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CalibratedClassifierCV(LinearSVC)`** (seleccionado) | **0.8884** | **0.8907** | **0.8898** | **0.8887** | **0.8694 ± 0.0209** | **27 / 242** |
| `LogisticRegression` | 0.8719 | 0.8829 | 0.8721 | 0.8733 | 0.8679 ± 0.0156 | 31 / 242 |
| `MultinomialNB` | 0.8388 | 0.8582 | 0.8376 | 0.8405 | 0.8356 ± 0.0092 | 39 / 242 |

- **Modelo seleccionado:** `LinearSVC` calibrado. Tiene el mejor F1 macro en prueba y en validación cruzada, y la calibración de Platt le da `predict_proba`, necesario para el umbral de fallback.
- **Umbral de fallback calibrado:** 0.56 (acepta el 81 % de las preguntas válidas del test y rechaza el 80 % de las consultas ajenas de calibración).
- **Detector fuera de dominio:** F1 macro CV 0.8876 ± 0.0153; rechaza el 90 % de consultas ajenas no vistas en su entrenamiento.
- **Prueba independiente de fallback (`src/test_app.py` con las filas `uso=prueba` de `data/fuera_dominio.csv`):** el sistema completo rechaza 54 de 63 preguntas ajenas (85.7 %). Las que se escapan comparten vocabulario con la UPQ, por ejemplo "credencial del INE", "inscripción al gimnasio" o "¿qué idioma se habla en Brasil?".
- **Análisis de errores:** la intención más difícil es `contacto_directorio` (F1 0.71), porque sus preguntas mencionan el tema del trámite. 19 de los 27 errores tienen confianza menor al umbral, así que en la app se responden con el fallback. Detalle en el notebook.

## Estructura

```text
chatbot-upq/
├── .streamlit/
│   └── config.toml                 # Configuración de la interfaz de Streamlit
├── data/
│   ├── corpus_upq.csv              # Corpus: texto, intencion, respuesta_oficial
│   └── fuera_dominio.csv           # Preguntas ajenas a la UPQ (uso: entrenamiento / prueba)
├── docs/
│   ├── CONTRATOS.md
│   └── CRONOGRAMA.md
├── models/
│   ├── detector_ood.pkl            # Detector UPQ vs. fuera de dominio
│   ├── modelo.pkl                  # LinearSVC calibrado (15 intenciones)
│   └── vectorizador.pkl            # TF-IDF híbrido (palabras + caracteres)
├── notebooks/
│   └── entrenamiento_evaluacion.ipynb
├── reports/
│   ├── calibracion_ood.png
│   ├── confusion_matrices_comparativa.png
│   ├── confusion_matrix_linear_svc_calibrated.png
│   ├── confusion_matrix_logistic_regression.png
│   ├── confusion_matrix_multinomial_nb.png
│   └── metrics.json                # Métricas y umbral calibrado
├── src/
│   ├── __init__.py
│   ├── entrenamiento.py            # Pipeline de entrenamiento y evaluación
│   ├── historial.py                # Historial de conversaciones
│   ├── inferencia.py               # Lógica de respuesta y fallback
│   ├── preprocess.py               # limpiar_texto
│   ├── test_app.py                 # Pruebas de inferencia
│   ├── test_casos_reales.py        # Casos de usuario real
│   └── validate_corpus.py          # Validación del corpus
├── app.py                          # Interfaz Streamlit
├── requirements.txt
└── README.md
```

## Requisitos previos

Antes de instalar y ejecutar el chatbot, es necesario contar con lo siguiente:

- **Python 3.11 o superior** (recomendado 3.12). El proyecto se desarrolló con Python 3.14 y las dependencias se resuelven en 3.11, 3.12, 3.13 y 3.14. No funciona con Python 3.10, porque `scikit-learn` 1.9.x (la versión con la que se entrenaron los `.pkl`) no se publica para esa versión.
- **Git:** necesario para clonar el repositorio.
- **Conexión a internet:** necesaria para descargar las dependencias del proyecto durante la instalación.

## Instalación y uso

1. Clonar el repositorio y entrar a la carpeta:
   ```bash
   git clone https://github.com/AndresGlzLeon/Tarea-especial2.git
   cd Tarea-especial2
   ```

2. Crear y activar el entorno virtual:
   - Linux / macOS:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```

3. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```

4. (Opcional) Validar el corpus y correr la batería de pruebas:
   ```bash
   python src/validate_corpus.py
   python src/test_app.py
   python src/test_casos_reales.py
   ```

5. Entrenar el modelo (regenera `models/modelo.pkl`, `models/vectorizador.pkl`, `models/detector_ood.pkl` y `reports/`):
   ```bash
   python src/entrenamiento.py
   ```
   Los artefactos ya vienen incluidos en el repositorio, por lo que este paso es opcional para usar la app.

   Para reentrenar solo el detector fuera de dominio (sin tocar `modelo.pkl`, `vectorizador.pkl` ni `metrics.json`):
   ```bash
   python src/entrenamiento.py --solo-detector
   ```

6. Ejecutar la aplicación:
   ```bash
   streamlit run app.py
   ```

7. (Opcional) Abrir o re-ejecutar el notebook de entrenamiento (produce los mismos artefactos que el paso 5):
   ```bash
   jupyter notebook notebooks/entrenamiento_evaluacion.ipynb
   # o, sin abrir el navegador:
   jupyter nbconvert --to notebook --execute --inplace notebooks/entrenamiento_evaluacion.ipynb
   ```

## Fuentes de información

Las respuestas oficiales de `data/corpus_upq.csv` se redactaron a partir de información institucional pública de la Universidad Politécnica de Querétaro:

- **Portal oficial de la UPQ:** [www.upq.mx](https://www.upq.mx).
- **Sistema Integral de Información (SII):** [sistemaintegral.upq.edu.mx](https://sistemaintegral.upq.edu.mx/alumnos.php/), módulo de alumnos (pagos, calificaciones, avance reticular, convocatorias y becas, liberación de servicio social y estadías).
- **Convocatorias vigentes de la UPQ:** admisión, becas y certificación de lengua extranjera.
- **Reglamentos y lineamientos vigentes de la UPQ**, incluido el tabulador oficial de cuotas y servicios.

Los montos, fechas y requisitos pueden cambiar cada cuatrimestre; por eso varias respuestas remiten a consultar la versión vigente en www.upq.mx o en el SII.

## Documentación

- [Contratos del equipo](docs/CONTRATOS.md)
- [Cronograma de trabajo](docs/CRONOGRAMA.md)


(hola andres)