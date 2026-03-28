# Guía de Estudio: Inteligencia Artificial para Desarrolladores de Software
**Perfil:** Desarrollador con experiencia (Go / Java) | Exposición previa a IA | Meta: comprensión profunda y retención

---

## Cómo usar esta guía

Esta guía está organizada en **5 módulos progresivos**. Cada módulo construye sobre el anterior. No tienes que dominar todo un módulo antes de avanzar — pero sí debes tener claridad en los conceptos clave antes de pasar al siguiente.

Para cada módulo encontrarás:
- 🎯 **Qué aprenderás** — los conceptos centrales
- 🧠 **Por qué importa** — contexto como desarrollador
- 🛠️ **Cómo practicarlo** — ejercicios concretos
- 📚 **Recursos recomendados** — gratuitos y de calidad
- ✅ **Criterio de avance** — cómo saber si estás listo para el siguiente módulo

> **Nota sobre lenguajes:** Python es el estándar de facto en IA/ML. Sin embargo, en esta guía se indica dónde Go y Java son opciones viables (especialmente en integración y producción). Se recomienda aprender Python básico para los módulos 1–3; en los módulos 4–5 podrás trabajar más en Go/Java.

---

## [Módulo 0 — Fundamentos Matemáticos (1–2 semanas)](./modulo-0-fundamentos-matematicos/README.md)

### 🎯 Qué aprenderás
Aunque no necesitas ser matemático, estos conceptos aparecen constantemente en IA y entenderlos te quitará el miedo a los papers y las implementaciones.

**Álgebra Lineal (esencial)**
- Vectores, matrices y sus operaciones (multiplicación, transposición, inversión)
- Producto punto y su interpretación geométrica (similitud, proyección)
- Valores propios (eigenvalues) — base del PCA y muchos algoritmos
- Normas de vectores (L1, L2) — aparecen en regularización

**Cálculo (conceptual)**
- Derivadas y gradientes — la base del entrenamiento de modelos
- Regla de la cadena — el corazón de backpropagation
- Funciones de pérdida (loss functions) — qué son y por qué las minimizamos

**Estadística y Probabilidad (esencial)**
- Distribuciones (normal, Bernoulli, multinomial)
- Media, varianza, covarianza
- Bayes: P(A|B) = P(B|A) * P(A) / P(B) — base de muchos modelos
- Máxima verosimilitud (MLE) — cómo los modelos "aprenden"

### 🧠 Por qué importa
Cuando leas que un modelo minimiza una función de pérdida con gradiente descendente, sabrás exactamente qué está pasando geometricamente. Sin esto, los modelos son cajas negras mágicas.

### 🛠️ Cómo practicarlo
- Implementa multiplicación de matrices desde cero en Go o Java
- Grafica funciones simples y sus derivadas (usa Python + matplotlib para visualizar)
- Resuelve 10–15 ejercicios de álgebra lineal con NumPy

### 📚 Recursos
- **3Blue1Brown — "Essence of Linear Algebra"** (YouTube, gratuito) — la mejor visualización existente
- **3Blue1Brown — "Essence of Calculus"** (YouTube, gratuito)
- **Khan Academy — Estadística y Probabilidad** (gratuito)
- **"Mathematics for Machine Learning"** — Deisenroth et al. (PDF gratuito en mml-book.github.io)

### ✅ Criterio de avance
Puedes explicar con palabras propias qué es un gradiente, por qué multiplicamos matrices, y cómo funciona el teorema de Bayes.

---

## Módulo 1 — Machine Learning Clásico (3–4 semanas)

### 🎯 Qué aprenderás

**Conceptos fundamentales**
- Aprendizaje supervisado vs. no supervisado vs. por refuerzo
- Overfitting, underfitting y el bias-variance tradeoff
- Train/validation/test split — por qué existe cada conjunto
- Métricas de evaluación: accuracy, precision, recall, F1, AUC-ROC, MSE, RMSE

**Algoritmos clave**
| Algoritmo | Tipo | Para qué sirve |
|---|---|---|
| Regresión lineal / logística | Supervisado | Predicción de valores / clasificación binaria |
| Árboles de decisión | Supervisado | Clasificación e interpretabilidad |
| Random Forest | Supervisado (ensemble) | Tabular data, muy robusto |
| Gradient Boosting (XGBoost, LightGBM) | Supervisado (ensemble) | Estado del arte en tabular data |
| SVM | Supervisado | Clasificación con margen máximo |
| K-Means / DBSCAN | No supervisado | Clustering |
| PCA | No supervisado | Reducción de dimensionalidad |
| K-Nearest Neighbors | Supervisado | Clasificación / recomendación simple |

**Flujo de trabajo de un proyecto ML**
1. Definir el problema (¿qué optimizamos?)
2. Recolección y exploración de datos (EDA)
3. Preprocesamiento (normalización, encoding, missing values)
4. Feature engineering
5. Selección y entrenamiento de modelo
6. Evaluación y ajuste (hyperparameter tuning)
7. Interpretación del modelo

### 🧠 Por qué importa
Antes de LLMs, antes de deep learning — el 80% de los problemas reales de negocio se resuelven con estos algoritmos. Son más rápidos, más interpretables y más fáciles de producción. Un buen ingeniero de IA sabe cuándo NO usar deep learning.

### 🛠️ Cómo practicarlo
- Completa el tutorial de **Titanic en Kaggle** (clasificación clásica)
- Completa el tutorial de **House Prices en Kaggle** (regresión)
- Implementa un árbol de decisión desde cero en Python (sin sklearn) — esto te fuerza a entender el algoritmo
- Experimenta con scikit-learn: entrena, evalúa y compara 3 modelos en el mismo dataset

### 📚 Recursos
- **"Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow"** — Aurélien Géron (el libro más recomendado para devs)
- **fast.ai — Practical Deep Learning** (tiene módulos de ML clásico también)
- **Kaggle Learn** — micro-cursos gratuitos muy prácticos
- **StatQuest with Josh Starmer** (YouTube) — explicaciones visuales e intuitivas de cada algoritmo

### ✅ Criterio de avance
Puedes tomar un dataset nuevo, explorar los datos, elegir un algoritmo apropiado, entrenarlo, evaluarlo con métricas correctas y explicar por qué elegiste ese algoritmo.

---

## Módulo 2 — Deep Learning y Redes Neuronales (4–6 semanas)

### 🎯 Qué aprenderás

**Fundamentos de redes neuronales**
- La neurona artificial: pesos, bias, función de activación
- Feedforward network (MLP): capas, forward pass
- Funciones de activación: ReLU, sigmoid, softmax — cuándo usar cada una
- Loss functions: cross-entropy, MSE — y su conexión con MLE
- Backpropagation: cómo fluyen los gradientes hacia atrás
- Gradient descent y sus variantes: SGD, Adam, RMSprop
- Regularización: Dropout, Batch Normalization, L2

**Arquitecturas fundamentales**

| Arquitectura | Sigla | Úsala para |
|---|---|---|
| Multilayer Perceptron | MLP | Datos tabulares, clasificación general |
| Convolutional Neural Network | CNN | Imágenes, patrones locales |
| Recurrent Neural Network | RNN / LSTM / GRU | Secuencias, texto, series de tiempo |
| Transformer | — | Texto, audio, imágenes (arquitectura dominante hoy) |
| Autoencoder | AE | Compresión, detección de anomalías |
| Generative Adversarial Network | GAN | Generación de imágenes (base de Stable Diffusion, etc.) |

**El Transformer (crucial)**
- Mecanismo de atención (self-attention): qué es y por qué reemplazó a las RNNs
- Multi-head attention
- Positional encoding
- Encoder vs. Decoder vs. Encoder-Decoder
- Por qué los Transformers escalan tan bien (la clave de los LLMs)

### 🧠 Por qué importa
Deep learning es la base técnica de todo lo que está revolucionando la industria. Entender backpropagation y la arquitectura Transformer te da el mapa del territorio completo.

### 🛠️ Cómo practicarlo
- Implementa una red neuronal simple desde cero con NumPy (sin frameworks) — solo una capa oculta, para entender backprop
- Entrena una CNN en el dataset MNIST (clasificación de dígitos) con PyTorch
- Implementa un Transformer mínimo desde cero (el paper "Attention Is All You Need" + el blog de Andrej Karpathy "nanoGPT")
- Experimenta con Transfer Learning: toma un modelo preentrenado y afínalo a un problema nuevo

### 📚 Recursos
- **"Dive into Deep Learning"** — d2l.ai (libro interactivo gratuito, con código en PyTorch)
- **fast.ai — Practical Deep Learning for Coders** (gratuito, orientado a practicantes)
- **Andrej Karpathy — "Neural Networks: Zero to Hero"** (YouTube, lo mejor que existe para devs)
- **Paper: "Attention Is All You Need"** — Vaswani et al. (2017) — léelo cuando termines el módulo

### ✅ Criterio de avance
Puedes explicar cómo fluyen los gradientes en backpropagation, qué hace el mecanismo de atención y por qué los Transformers son mejores que las RNNs para secuencias largas.

---

## Módulo 3 — LLMs e IA Generativa (4–6 semanas)

### 🎯 Qué aprenderás

**Cómo funcionan los LLMs por dentro**
- Tokenización: cómo el texto se convierte en números (BPE, WordPiece)
- Pre-entrenamiento: next-token prediction a escala masiva
- Fine-tuning: adaptar un modelo base a una tarea específica
- RLHF (Reinforcement Learning from Human Feedback): cómo se "alinean" modelos como GPT
- Parámetros clave: temperatura, top-p, top-k, context window
- Scaling laws: por qué más datos + más parámetros = mejor modelo (con límites)

**Técnicas de uso e integración**
- Prompt engineering: zero-shot, few-shot, chain-of-thought
- RAG (Retrieval-Augmented Generation): arquitectura, cuándo usarlo
- Function calling / Tool use: cómo los LLMs pueden ejecutar código y llamar APIs
- Embeddings: qué son, cómo usarlos para búsqueda semántica y similitud
- Vector databases: Pinecone, Weaviate, pgvector, Qdrant

**Modelos y APIs principales**
- OpenAI API (GPT-4, GPT-4o)
- Anthropic API (Claude)
- Google Gemini API
- Modelos open-source: Llama 3, Mistral, Qwen — cómo correrlos localmente con Ollama
- Hugging Face Hub: el repositorio central de modelos

**Frameworks de desarrollo**
- LangChain / LangGraph: orquestación de LLMs y agentes
- LlamaIndex: especializado en RAG
- Vercel AI SDK (si trabajas con JS/TS también)

### 🧠 Por qué importa
Esta es la capa donde como desarrollador puedes crear el mayor impacto hoy. Entender los internos te da ventaja enorme: sabes qué falla, por qué y cómo arreglarlo — no solo copiar ejemplos de la documentación.

### 🛠️ Cómo practicarlo
- Construye un chatbot con memoria usando LangChain + OpenAI API (Python)
- Implementa RAG desde cero: ingesta documentos, crea embeddings, guárdalos en una vector DB, búsqueda semántica
- Corre Llama 3 localmente con Ollama e intégralo en una app de Go (existen clientes HTTP simples)
- Construye un agente simple con tools (function calling): búsqueda web + calculadora + base de datos
- Experimenta con fine-tuning de un modelo pequeño (Mistral 7B) en Google Colab

### 📚 Recursos
- **"Build a Large Language Model from Scratch"** — Sebastian Raschka (2024, el más técnico y práctico)
- **Anthropic / OpenAI Cookbooks** (GitHub, gratuitos) — ejemplos de producción reales
- **Andrej Karpathy — "Let's build GPT"** (YouTube) — implementa GPT desde cero
- **DeepLearning.AI short courses** — cursos de 1–4 horas sobre RAG, agents, fine-tuning (gratuitos)
- **Paper: "Language Models are Few-Shot Learners"** — Brown et al. (GPT-3 paper)

### ✅ Criterio de avance
Puedes construir un sistema RAG funcional, explicar cómo funciona RLHF, y distinguir cuándo usar RAG vs. fine-tuning para un caso de uso dado.

---

## Módulo 4 — MLOps e IA en Producción (4–6 semanas)

### 🎯 Qué aprenderás

**El pipeline de ML en producción**
```
Data → Feature Engineering → Training → Evaluation → Registry → Deployment → Monitoring → Retrain
```

**Gestión de datos y features**
- Feature stores: Feast, Hopsworks — qué problema resuelven
- Data versioning: DVC (Data Version Control)
- Data pipelines: Apache Airflow, Prefect, Dagster
- Data quality y validación: Great Expectations, Pandera

**Entrenamiento a escala**
- Distributed training: data parallelism vs. model parallelism
- Experiment tracking: MLflow, Weights & Biases (W&B)
- Hyperparameter optimization: Optuna, Ray Tune
- Model registry: versionado, staging, producción

**Deployment y serving**
- Model serialization: ONNX, TorchScript, SavedModel
- Serving frameworks: Triton Inference Server, BentoML, TorchServe, vLLM (para LLMs)
- REST APIs para modelos: FastAPI (Python), **Gin/Echo (Go)**, **Spring Boot (Java)**
- Containerización: Docker + Kubernetes para modelos
- Serverless ML: AWS Lambda, Google Cloud Run
- Latencia vs. throughput: batching, caching, cuantización

**LLMOps (específico para LLMs)**
- Prompt versioning y management
- Evaluación de LLMs: RAGAS, LangSmith, PromptFlow
- Observabilidad: tracing de cadenas de LLM (LangSmith, Langfuse)
- Guardrails y safety: NeMo Guardrails, LlamaGuard
- Costos: cómo optimizar el uso de tokens y elegir el modelo correcto

**Monitoreo en producción**
- Data drift: cómo detectar cuando los datos cambian
- Model drift: degradación del rendimiento en el tiempo
- Métricas de negocio vs. métricas de modelo
- A/B testing para modelos
- Alertas y dashboards: Grafana, Prometheus

**Go y Java en MLOps**
- Go: excelente para microservicios de inference (baja latencia, alta concurrencia)
  - Clientes HTTP para APIs de modelos (OpenAI, Ollama)
  - Orquestadores de pipelines (Go se usa en Argo Workflows)
- Java: muy usado en data engineering y pipelines empresariales
  - Apache Spark (Scala/Java) para procesamiento a escala
  - Spring AI: integración de LLMs en apps Java/Spring

### 🧠 Por qué importa
El 90% de los modelos de ML nunca llegan a producción. MLOps es la disciplina que cierra esa brecha. Como desarrollador de software, aquí tienes ventaja sobre los data scientists puros.

### 🛠️ Cómo practicarlo
- Crea un pipeline completo end-to-end: entrena un modelo, registra con MLflow, sirve con FastAPI, monitorea con Prometheus/Grafana
- Containeriza un modelo con Docker y despliégalo en Cloud Run
- Implementa un servidor de inference para un LLM pequeño en Go (cliente HTTP → Ollama → respuesta)
- Configura experiment tracking con Weights & Biases en un proyecto de entrenamiento
- Implementa drift detection: guarda predicciones en producción y compara con el baseline

### 📚 Recursos
- **"Designing Machine Learning Systems"** — Chip Huyen (el mejor libro de MLOps, orientado a ingeniería)
- **"Machine Learning Engineering"** — Andriy Burkov (conciso y práctico)
- **Full Stack Deep Learning** — fullstackdeeplearning.com (gratuito, cubre todo el stack)
- **MLOps.community** — newsletter, podcast, casos reales
- **Documentación de MLflow, W&B, vLLM** — siempre actualizadas

### ✅ Criterio de avance
Puedes diseñar la arquitectura de un sistema de ML en producción, explicar cómo detectar model drift y elegir el stack de serving apropiado para un caso de uso dado.

---

## Plan de Estudio Sugerido

### Cronograma orientativo (~6 meses a ritmo de 8–10 horas/semana)

| Semana | Módulo | Foco principal |
|---|---|---|
| 1–2 | Módulo 0 | Álgebra lineal + cálculo + probabilidad |
| 3–6 | Módulo 1 | ML clásico + proyectos en Kaggle |
| 7–12 | Módulo 2 | Deep learning + Transformer desde cero |
| 13–18 | Módulo 3 | LLMs + RAG + agentes |
| 19–24 | Módulo 4 | MLOps + deployment + monitoreo |

### Principios de retención

**Aprende haciendo, no solo leyendo.** Por cada concepto, escribe código. Si no puedes implementarlo (aunque sea de forma simplificada), no lo entendiste.

**Enseña lo que aprendes.** Escribe posts en LinkedIn, notas en Notion, o explícale a alguien más. El efecto Feynman es real.

**Construye proyectos propios.** Un proyecto real que te importe > 100 ejercicios de tutorial.

**Lee papers (aunque no los entiendas del todo al principio).** Empieza con los abstractos y conclusiones. Con el tiempo, los internos se vuelven accesibles.

---

## Proyectos de Referencia (para el portafolio)

| Proyecto | Módulos | Descripción |
|---|---|---|
| 🔍 Buscador semántico | 3 | RAG sobre tus propios documentos, con embeddings y vector DB |
| 📊 Predictor de churn | 1 | ML clásico end-to-end con datos tabulares reales |
| 🤖 Agente con herramientas | 3 | LLM que puede buscar, calcular y consultar una BD |
| 🖼️ Clasificador de imágenes | 2 | CNN entrenada con transfer learning |
| 🏭 Pipeline en producción | 4 | Modelo servido con API, Docker, monitoreo |
| 💬 Chatbot con dominio propio | 3–4 | Fine-tuning o RAG + deployment en producción |

---

## Papers Fundamentales (lectura progresiva)

1. **"A Few Useful Things to Know About Machine Learning"** — Domingos (2012) — empieza aquí
2. **"Attention Is All You Need"** — Vaswani et al. (2017) — el paper del Transformer
3. **"BERT: Pre-training of Deep Bidirectional Transformers"** — Devlin et al. (2018)
4. **"Language Models are Few-Shot Learners"** — Brown et al. (2020) — paper de GPT-3
5. **"Training language models to follow instructions with human feedback"** — Ouyang et al. (2022) — RLHF
6. **"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"** — Lewis et al. (2020)
7. **"Scaling Laws for Neural Language Models"** — Kaplan et al. (2020)

---

## Comunidades y fuentes para mantenerse actualizado

- **Hacker News** — busca "Ask HN: What are you building with LLMs"
- **r/MachineLearning** (Reddit)
- **Papers with Code** — paperswithcode.com — papers + código + benchmarks
- **The Batch** (DeepLearning.AI newsletter) — resumen semanal del campo
- **Ahead of AI** — newsletter de Sebastian Raschka
- **Latent Space Podcast** — para devs que construyen con IA

---

*Guía creada el 26 de marzo de 2026 | Versión 1.0*
