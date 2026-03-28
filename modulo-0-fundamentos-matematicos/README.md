# Módulo 0 — Fundamentos Matemáticos

**Duración estimada:** 1–2 semanas
**Prerequisitos:** Matemáticas de secundaria/preparatoria
**Objetivo:** Construir la intuición matemática necesaria para entender cómo aprenden los modelos de IA

---

## Por qué este módulo existe

No necesitas ser matemático para trabajar con IA, pero sí necesitas **intuición matemática**. Sin ella, cada concepto nuevo se siente como magia. Con ella, puedes leer papers, debuggear modelos y tomar decisiones informadas sobre arquitecturas y hyperparámetros.

Este módulo no busca que domines demostraciones formales. Busca que cuando leas "el modelo minimiza la cross-entropy loss usando Adam optimizer con learning rate 3e-4", entiendas **qué está pasando** y **por qué funciona**.

---

## Los 3 pilares

### 1. [Álgebra Lineal](./algebra-lineal.md) — El lenguaje de los datos

Todo en IA son vectores y matrices. Las imágenes son matrices de píxeles. Las palabras se representan como vectores (embeddings). Las capas de una red neuronal son multiplicaciones de matrices. Sin álgebra lineal, no puedes entender qué hace un modelo internamente.

**Conceptos clave:**
- Vectores, matrices y sus operaciones
- Producto punto e interpretación geométrica
- Transformaciones lineales
- Valores y vectores propios (eigenvalues/eigenvectors)
- Normas de vectores (L1, L2)

**Dónde aparece en IA:**
| Concepto | Aplicación en IA |
|---|---|
| Producto punto | Similitud entre embeddings, mecanismo de atención en Transformers |
| Multiplicación de matrices | Forward pass en redes neuronales, transformaciones de capas |
| Normas L1/L2 | Regularización para prevenir overfitting |
| Eigenvalues/PCA | Reducción de dimensionalidad, compresión de datos |
| Transposición | Backpropagation, cálculo de gradientes |

---

### 2. [Cálculo](./calculo.md) — El motor del aprendizaje

Los modelos de IA "aprenden" ajustando sus parámetros para minimizar una función de error. Ese proceso de minimización es cálculo puro: derivadas, gradientes y la regla de la cadena. Es literalmente cómo backpropagation funciona.

**Conceptos clave:**
- Derivadas e interpretación geométrica (pendiente)
- Derivadas parciales y gradientes
- La regla de la cadena (chain rule)
- Funciones de pérdida (loss functions)
- Gradient descent y sus variantes

**Dónde aparece en IA:**
| Concepto | Aplicación en IA |
|---|---|
| Gradiente | Dirección para actualizar pesos en el entrenamiento |
| Regla de la cadena | Backpropagation (propagación de gradientes capa por capa) |
| Funciones de pérdida | MSE, cross-entropy — lo que el modelo intenta minimizar |
| Derivadas parciales | Cada peso tiene su propio gradiente |
| Puntos de silla / mínimos locales | Desafíos del entrenamiento de redes profundas |

---

### 3. [Estadística y Probabilidad](./estadistica-y-probabilidad.md) — La lógica de la incertidumbre

Los modelos de IA trabajan con incertidumbre. Un clasificador no dice "esto ES un gato" — dice "la probabilidad de que sea un gato es 0.93". Entender distribuciones, Bayes y máxima verosimilitud te permite comprender cómo los modelos razonan y por qué toman las decisiones que toman.

**Conceptos clave:**
- Distribuciones de probabilidad (normal, Bernoulli, multinomial)
- Estadística descriptiva (media, varianza, covarianza)
- Probabilidad condicional y Teorema de Bayes
- Máxima verosimilitud (MLE)
- Información y entropía

**Dónde aparece en IA:**
| Concepto | Aplicación en IA |
|---|---|
| Distribución normal | Inicialización de pesos, batch normalization |
| Bayes | Clasificadores Naive Bayes, razonamiento probabilístico |
| MLE | Fundamento teórico de por qué minimizamos cross-entropy |
| Softmax + distribución categórica | Cómo un LLM elige el siguiente token |
| Entropía / cross-entropy | Loss functions para clasificación |
| Varianza | Bias-variance tradeoff, evaluación de modelos |

---

## Recursos generales del módulo

### Video (lo más recomendado para empezar)
- **3Blue1Brown — "Essence of Linear Algebra"** — 16 videos, ~3h total. La mejor visualización de álgebra lineal que existe. [YouTube playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
- **3Blue1Brown — "Essence of Calculus"** — 12 videos. Mismo nivel de calidad. [YouTube playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)
- **StatQuest with Josh Starmer** — Explicaciones cortas e intuitivas de estadística y probabilidad. [YouTube channel](https://www.youtube.com/@statquest)

### Libros (referencia)
- **"Mathematics for Machine Learning"** — Deisenroth, Faisal, Ong. PDF gratuito en [mml-book.github.io](https://mml-book.github.io/). Cubre exactamente lo que necesitas y nada más.
- **"Deep Learning"** — Goodfellow, Bengio, Courville. Capítulos 2–4 cubren los fundamentos matemáticos. Gratuito en [deeplearningbook.org](https://www.deeplearningbook.org/).

### Práctica interactiva
- **Khan Academy** — Álgebra lineal, cálculo y estadística. Gratuito, con ejercicios interactivos.
- **NumPy tutorials** — Practica operaciones de álgebra lineal en código. Puente perfecto entre la teoría y la implementación.

---

## Cómo abordar este módulo

**Orden recomendado:**
1. Álgebra Lineal (es la base de todo lo demás)
2. Cálculo (usa álgebra lineal para gradientes multidimensionales)
3. Estadística y Probabilidad (usa conceptos de ambos anteriores)

**Enfoque práctico:**
- Mira los videos de 3Blue1Brown primero para la intuición visual
- Lee las secciones correspondientes del libro MML para profundizar
- Implementa los conceptos en código (NumPy o Go) para solidificar
- No te quedes atascado en demostraciones formales — prioriza la intuición

**Señal de que puedes avanzar al Módulo 1:**
- Puedes explicar con palabras propias qué es un gradiente y para qué sirve
- Entiendes por qué multiplicamos matrices en una red neuronal
- Puedes aplicar el teorema de Bayes a un ejemplo simple
- Sabes qué es una función de pérdida y por qué la minimizamos

---

## Estructura de archivos

```
modulo-0-fundamentos-matematicos/
├── README.md                         ← este archivo
├── algebra-lineal.md                 ← detalle completo de álgebra lineal
├── calculo.md                        ← detalle completo de cálculo
└── estadistica-y-probabilidad.md     ← detalle completo de estadística y probabilidad
```
