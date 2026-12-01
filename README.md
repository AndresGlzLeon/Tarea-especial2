# Chatbot FAQ - UPQ (`chatbot-upq`)

Chatbot local para responder preguntas frecuentes de la Universidad Politécnica de Querétaro (UPQ). Utiliza clasificación supervisada con `TF-IDF` y `scikit-learn`, con interfaz en `Streamlit` y sin depender de APIs externas ni LLMs.

## Integrantes

| Integrante | Rol |
| :--- | :--- |
| **Marco Trejo** | Corpus de datos, entrenamiento final, calibración OOD y pruebas (`data/corpus_upq.csv`, `src/validate_corpus.py`, `src/entrenamiento.py`, `src/test_app.py`) |
| **Fernanda López** | Evaluación ML en notebook (Fase 3) y documentación/entorno (`notebooks/entrenamiento_evaluacion.ipynb`, `requirements.txt`, `README.md`) |
| **Andrés González** | Arquitectura base, preprocesamiento, interfaz Streamlit, integración Git y documentación (`src/preprocess.py`, `app.py`, `docs/`, `README.md`) |

## Cómo funciona

- **Corpus (`data/corpus_upq.csv`):** 810 preguntas distribuidas en 15 intenciones (54 por clase), con columnas `texto`, `intencion` y `respuesta_oficial`.
- **Preprocesamiento (`src/preprocess.py`):** `limpiar_texto` pasa a minúsculas, quita acentos y signos de puntuación, y normaliza espacios.
- **Entrenamiento (`notebooks/entrenamiento_evaluacion.ipynb` y `src/entrenamiento.py`):** Partición estratificada 80/20 (`random_state=42`), `TfidfVectorizer(ngram_range=(1, 2))` ajustado solo en entrenamiento y validación cruzada de 5 pliegues con `Pipeline`.
- **Interfaz (`app.py`):** Carga `models/vectorizador.pkl` y `models/modelo.pkl`, predice la intención con Top-3 y aplica un umbral calibrado de `0.46` para descartar preguntas fuera de tema.
- **Historial de chats (`src/historial.py`):** Cada conversación se guarda automáticamente como JSON en `historial/` (ignorada por Git). Desde la barra lateral se puede iniciar un chat nuevo, reabrir conversaciones anteriores o eliminarlas.

## Resultados

| Modelo | Accuracy (Test) | Precision Macro | Recall Macro | F1 Macro (Test) | F1 Macro CV (5-fold) | Errores (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CalibratedClassifierCV(LinearSVC)`** 🏆 | **0.8148** | **0.8290** | **0.8164** | **0.8167** | **0.8124 ± 0.0170** | **30 / 162** |
| `LogisticRegression` | 0.8148 | 0.8306 | 0.8152 | 0.8157 | 0.8013 ± 0.0261 | 30 / 162 |
| `MultinomialNB` | 0.8086 | 0.8288 | 0.8091 | 0.8089 | 0.7792 ± 0.0198 | 31 / 162 |

## Estructura

```text
chatbot-upq/
├── data/
│   └── corpus_upq.csv
├── docs/
│   ├── CONTRATOS.md
│   └── CRONOGRAMA.md
├── models/
│   ├── modelo.pkl
│   └── vectorizador.pkl
├── notebooks/
│   └── entrenamiento_evaluacion.ipynb
├── reports/
│   ├── calibracion_ood.png
│   ├── confusion_matrices_comparativa.png
│   ├── confusion_matrix_linear_svc_calibrated.png
│   ├── confusion_matrix_logistic_regression.png
│   ├── confusion_matrix_multinomial_nb.png
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── entrenamiento.py
│   ├── historial.py
│   ├── preprocess.py
│   ├── test_app.py
│   └── validate_corpus.py
├── app.py
├── requirements.txt
└── README.md
```

## Requisitos previos

Antes de instalar y ejecutar el chatbot, es necesario contar con lo siguiente:

- **Python 3:** instalado en el equipo para ejecutar la aplicación y sus scripts.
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
   ```

5. Entrenar el modelo (regenera `models/modelo.pkl`, `models/vectorizador.pkl` y `reports/`):
   ```bash
   python src/entrenamiento.py
   ```
   Los artefactos ya vienen incluidos en el repositorio, por lo que este paso es opcional para usar la app.

6. Ejecutar la aplicación:
   ```bash
   streamlit run app.py
   ```

7. (Opcional) Re-ejecutar el notebook de entrenamiento:
   ```bash
   jupyter notebook notebooks/entrenamiento_evaluacion.ipynb
   ```

## Documentación

- [Contratos del equipo](docs/CONTRATOS.md)
- [Cronograma de trabajo](docs/CRONOGRAMA.md)
