# Álgebra Lineal para IA

**Duración estimada:** 4–5 días
**Importancia:** Esencial — es el lenguaje en el que se expresa toda la IA moderna

---

## 1. Escalares, Vectores y Matrices

### Escalar
Un solo número. En IA, ejemplos de escalares son: el learning rate (α = 0.001), un peso individual de una neurona, la pérdida total del modelo.

### Vector
Una lista ordenada de números. Se puede pensar como una flecha en el espacio con dirección y magnitud.

```
v = [3, 1, 4]    ← vector de 3 dimensiones (ℝ³)
```

**En IA, los vectores son fundamentales:**
- Un **embedding** de una palabra es un vector (ej: 768 dimensiones en BERT)
- Una fila de datos tabulares es un vector de features
- Los **pesos** de una neurona son un vector
- El **gradiente** es un vector que indica la dirección de máximo crecimiento de la función de pérdida

**Operaciones básicas:**
- **Suma:** `[1, 2] + [3, 4] = [4, 6]` — elemento a elemento
- **Multiplicación por escalar:** `3 * [1, 2] = [3, 6]` — escala la magnitud
- **Dimensionalidad:** la cantidad de elementos. Un vector en ℝ⁷⁶⁸ tiene 768 componentes

### Matriz
Una tabla rectangular de números. Tiene filas (m) y columnas (n) → dimensión m × n.

```
A = | 1  2  3 |
    | 4  5  6 |     ← matriz 2×3 (2 filas, 3 columnas)
```

**En IA, las matrices representan:**
- Los **pesos de una capa** de red neuronal (W de dimensión entradas × salidas)
- Un **batch de datos**: cada fila es un ejemplo, cada columna una feature
- La **matriz de atención** en Transformers
- Una **imagen en escala de grises** (cada celda es un píxel)

### Tensor
Generalización a más de 2 dimensiones. Una imagen RGB es un tensor 3D (alto × ancho × 3 canales). Un batch de imágenes es un tensor 4D (batch × alto × ancho × canales).

En frameworks como PyTorch y TensorFlow, **todo** se representa como tensores.

---

## 2. Operaciones con Matrices

### Suma de matrices
Elemento a elemento. Ambas matrices deben tener la misma dimensión.

```
| 1  2 |   | 5  6 |   | 6   8 |
| 3  4 | + | 7  8 | = | 10  12|
```

### Transposición (Aᵀ)
Intercambia filas por columnas. Si A es m×n, entonces Aᵀ es n×m.

```
A = | 1  2  3 |        Aᵀ = | 1  4 |
    | 4  5  6 |             | 2  5 |
                             | 3  6 |
```

**En IA:** La transposición aparece constantemente en backpropagation. Si el forward pass multiplica `X · W`, el backward pass involucra `Wᵀ`.

### Multiplicación de matrices (la operación más importante)
Para multiplicar A (m×n) por B (n×p), el número de **columnas de A** debe ser igual al número de **filas de B**. El resultado es una matriz m×p.

```
| 1  2 |   | 5  6 |   | 1·5+2·7  1·6+2·8 |   | 19  22 |
| 3  4 | × | 7  8 | = | 3·5+4·7  3·6+4·8 | = | 43  50 |
```

**Regla:** La celda (i, j) del resultado es el **producto punto** de la fila i de A con la columna j de B.

**En IA, la multiplicación de matrices ES la red neuronal:**
```
salida = activación(entrada × pesos + bias)
         ↑                  ↑
    función no-lineal   multiplicación de matrices
```

Un forward pass de una capa densa (fully connected) es literalmente:
```
y = σ(Wx + b)
```
Donde:
- x = vector de entrada (n × 1)
- W = matriz de pesos (m × n)
- b = vector de bias (m × 1)
- σ = función de activación
- y = vector de salida (m × 1)

### Multiplicación elemento a elemento (Hadamard product)
A diferencia de la multiplicación estándar, esta multiplica cada elemento con su correspondiente. Misma dimensión requerida.

```
| 1  2 |   | 5  6 |   | 5   12 |
| 3  4 | ⊙ | 7  8 | = | 21  32 |
```

**En IA:** Se usa en mecanismos de gating (LSTM, GRU) y en algunas variantes de atención.

---

## 3. Producto Punto (Dot Product)

El producto punto de dos vectores es un **escalar** que mide qué tan "alineados" están.

```
a · b = a₁b₁ + a₂b₂ + ... + aₙbₙ

[1, 2, 3] · [4, 5, 6] = 1·4 + 2·5 + 3·6 = 32
```

### Interpretación geométrica

```
a · b = ||a|| × ||b|| × cos(θ)
```

Donde θ es el ángulo entre los vectores:
- **cos(θ) = 1** → vectores apuntan en la misma dirección (máxima similitud)
- **cos(θ) = 0** → vectores son perpendiculares (ortogonales, sin relación)
- **cos(θ) = -1** → vectores apuntan en direcciones opuestas

### Similitud coseno (Cosine Similarity)

Normaliza el producto punto por las magnitudes para obtener un valor entre -1 y 1:

```
cos_sim(a, b) = (a · b) / (||a|| × ||b||)
```

**En IA, esto es crítico:**
- **Búsqueda semántica:** Comparas el embedding de tu query con los embeddings de los documentos usando similitud coseno. El más similar es el más relevante.
- **Mecanismo de atención en Transformers:** La atención se calcula como un producto punto entre queries y keys: `Attention(Q, K, V) = softmax(QKᵀ / √d) V`
- **Detección de duplicados:** Dos textos con embeddings similares (cosine similarity > 0.9) probablemente dicen lo mismo.

---

## 4. Transformaciones Lineales

Una matriz puede verse como una **función que transforma vectores**. Multiplicar un vector por una matriz lo rota, escala, refleja o proyecta en otro espacio.

```
Transformación T: ℝⁿ → ℝᵐ
T(x) = Ax     donde A es una matriz m×n
```

**Ejemplos intuitivos:**
- Una matriz 2×2 transforma vectores 2D en otros vectores 2D (rotación, escala)
- Una matriz 3×2 proyecta vectores 3D a un plano 2D (reducción de dimensionalidad)
- Una matriz 768×50257 transforma embeddings de 768 dimensiones en logits sobre un vocabulario de 50,257 tokens (la capa final de GPT-2)

**En IA:** Cada capa de una red neuronal es una transformación lineal (la matriz de pesos) seguida de una no-linealidad (la función de activación). La red completa es una composición de transformaciones que lleva los datos de entrada al espacio de salida.

### Composición de transformaciones

Si aplicas la transformación A y luego B, el resultado es:
```
B(A(x)) = (BA)x
```

Esto es exactamente lo que pasa en una red profunda: cada capa transforma la representación, y la composición de todas las capas es el "poder" de la red.

---

## 5. Sistemas de Ecuaciones Lineales

Un sistema de ecuaciones lineales se puede expresar como:
```
Ax = b
```

Donde buscamos el vector x que satisface la ecuación.

**En IA:** El entrenamiento de una regresión lineal es resolver (o aproximar la solución de) un sistema de ecuaciones lineales. La solución analítica es:
```
x = (AᵀA)⁻¹Aᵀb    ← "ecuación normal"
```

En la práctica, con millones de parámetros, no resolvemos el sistema directamente — usamos gradient descent para aproximar la solución iterativamente.

### Matriz inversa (A⁻¹)
Si A es cuadrada y no singular (det ≠ 0), existe A⁻¹ tal que `A · A⁻¹ = I` (matriz identidad).

**En IA:** La inversa rara vez se calcula explícitamente (es computacionalmente cara, O(n³)). Pero el concepto es importante para entender soluciones analíticas y la estabilidad numérica.

### Matriz identidad (I)
La "multiplicación por 1" de las matrices. No cambia ningún vector al que se aplique.

```
I = | 1  0  0 |
    | 0  1  0 |
    | 0  0  1 |

I · x = x    para cualquier x
```

**En IA:** Aparece en skip connections / residual connections (ResNet, Transformers):
```
salida = F(x) + x     ← la parte "+ x" es una transformación identidad
```
Esto permite que los gradientes fluyan directamente a capas anteriores, resolviendo el problema de vanishing gradients en redes profundas.

---

## 6. Normas de Vectores

Una norma mide la "magnitud" o "tamaño" de un vector. Hay varias, y cada una mide de forma diferente.

### Norma L1 (Manhattan distance)
Suma de los valores absolutos:
```
||v||₁ = |v₁| + |v₂| + ... + |vₙ|

||[3, -4, 1]||₁ = 3 + 4 + 1 = 8
```

### Norma L2 (Euclidean distance)
Raíz de la suma de cuadrados — la distancia "en línea recta":
```
||v||₂ = √(v₁² + v₂² + ... + vₙ²)

||[3, -4]||₂ = √(9 + 16) = √25 = 5
```

### En IA: Regularización

Las normas se usan para **penalizar pesos grandes** y prevenir overfitting:

- **Regularización L1 (Lasso):** Agrega `λ × ||w||₁` a la loss. Tiende a producir pesos exactamente 0 → **selección automática de features** (sparsity).
- **Regularización L2 (Ridge):** Agrega `λ × ||w||₂²` a la loss. Empuja pesos hacia valores pequeños pero no exactamente 0 → **pesos más estables**.

```
Loss total = Loss original + λ × ||pesos||₂²
                                ↑
                        penalización por pesos grandes
```

**Dato práctico:** La mayoría de los optimizadores modernos (AdamW) usan weight decay, que es equivalente a regularización L2.

---

## 7. Valores y Vectores Propios (Eigenvalues & Eigenvectors)

Un eigenvector de una matriz A es un vector que, al ser transformado por A, **solo cambia de escala** (no de dirección):

```
A · v = λ · v
```

Donde:
- v = eigenvector (la dirección que no cambia)
- λ = eigenvalue (el factor de escala)

### Intuición
Si A es una transformación que deforma el espacio, los eigenvectors son las **direcciones "naturales"** de esa transformación — los ejes a lo largo de los cuales la transformación solo estira o comprime.

### PCA (Principal Component Analysis)

PCA es la aplicación más directa de eigenvalues/eigenvectors en ML:

1. Calcula la **matriz de covarianza** de tus datos
2. Encuentra sus eigenvectors y eigenvalues
3. Los eigenvectors con eigenvalues más grandes son las **direcciones de máxima varianza** en los datos
4. Proyecta tus datos sobre estos eigenvectors para reducir dimensionalidad

**Resultado:** Pasas de un dataset con 1000 features a uno con 50 features que capturan el 95% de la información.

**Aplicaciones en IA:**
- Reducir dimensionalidad antes de entrenar un modelo (acelera y puede mejorar)
- Visualización de datos de alta dimensión (proyectar embeddings a 2D/3D)
- Compresión de imágenes

---

## 8. Espacios Vectoriales y Subespacios

### Espacio vectorial
Un conjunto de vectores donde la suma y multiplicación por escalar están definidas. ℝⁿ es el ejemplo clásico.

### Span (espacio generado)
El conjunto de todos los vectores que puedes crear combinando linealmente un grupo de vectores:
```
span(v₁, v₂) = {a·v₁ + b·v₂ | a, b ∈ ℝ}
```

### Independencia lineal
Un conjunto de vectores es linealmente independiente si ninguno puede expresarse como combinación de los demás. Es la base de conceptos como el **rango** de una matriz.

### Rango (rank)
El número de filas (o columnas) linealmente independientes de una matriz. Si una matriz m×n tiene rango r < min(m,n), hay "información redundante".

**En IA:**
- **LoRA (Low-Rank Adaptation):** Técnica de fine-tuning eficiente que asume que los cambios necesarios en los pesos de un LLM son de bajo rango. En lugar de modificar la matriz completa W (miles de millones de parámetros), se entrena la descomposición `W + BA` donde B y A son matrices de bajo rango (ej: rango 8 o 16). Esto reduce drásticamente la memoria necesaria para fine-tuning.

---

## 9. Broadcasting y Operaciones en Batches

En la práctica con frameworks como NumPy/PyTorch, las operaciones se hacen sobre **batches** (múltiples ejemplos a la vez) usando reglas de broadcasting.

### Broadcasting
Cuando las dimensiones no coinciden exactamente, el framework "expande" automáticamente:

```python
# Sumar un bias (vector) a cada ejemplo del batch (matriz)
batch = [[1, 2, 3],    # ejemplo 1
         [4, 5, 6]]    # ejemplo 2
bias  =  [0.1, 0.2, 0.3]

# Broadcasting: bias se "copia" para cada fila
resultado = [[1.1, 2.2, 3.3],
             [4.1, 5.2, 6.3]]
```

### Operaciones en batch
Todo el forward pass de una red neuronal se hace en batches para eficiencia:

```
Y = X · W + b
```
Donde X es (batch_size × features) y W es (features × salidas). La multiplicación produce (batch_size × salidas) — todos los ejemplos procesados simultáneamente.

**Por qué importa:** Las GPUs están optimizadas para multiplicaciones de matrices grandes. Procesar datos en batches aprovecha este paralelismo masivo.

---

## Ejercicios prácticos

### Nivel 1 — Con papel o mentalmente
1. Multiplica las matrices `[[1, 2], [3, 4]]` y `[[5, 6], [7, 8]]`
2. Calcula el producto punto de `[1, 0, -1]` y `[2, 5, 3]`
3. Transpone la matriz `[[1, 2, 3], [4, 5, 6]]`
4. Calcula la norma L2 del vector `[3, 4]`

### Nivel 2 — Con NumPy
```python
import numpy as np

# Crear vectores y matrices
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
M = np.array([[1, 2], [3, 4], [5, 6]])

# Producto punto
print(np.dot(v1, v2))

# Multiplicación de matrices
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A @ B)  # @ es el operador de multiplicación de matrices

# Normas
print(np.linalg.norm(v1, ord=1))  # L1
print(np.linalg.norm(v1, ord=2))  # L2

# Eigenvalues y eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"Eigenvalues: {eigenvalues}")
print(f"Eigenvectors:\n{eigenvectors}")

# Similitud coseno
cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
print(f"Cosine similarity: {cos_sim}")
```

### Nivel 3 — Implementación desde cero
Implementa en Go o Python (sin NumPy):
1. Multiplicación de matrices
2. Producto punto
3. Transposición
4. Norma L2
5. Similitud coseno

Esto te fuerza a entender cada operación a nivel de loops y elementos.

### Nivel 4 — Conexión con IA
1. Simula un forward pass de una capa: dado un input `x = [0.5, 0.3]`, pesos `W = [[0.1, 0.4], [0.2, 0.5]]` y bias `b = [0.1, 0.2]`, calcula `Wx + b`
2. Calcula la similitud coseno entre los vectores `[1, 0, 1, 0]` y `[0, 1, 0, 1]`. ¿Qué te dice el resultado sobre su relación?
3. Dado un embedding de "rey" = `[0.9, 0.1, 0.8]` y "reina" = `[0.85, 0.9, 0.75]`, ¿qué componente crees que codifica género?

---

## Recursos específicos de álgebra lineal

### Videos (orden recomendado)
1. **3Blue1Brown — "Esencia del Álgebra Lineal"** — Empieza aquí. 16 episodios que construyen la intuición visual desde cero. Cubre vectores, transformaciones lineales, determinantes, eigenvalues y más.
   - Cap. 1: [Vectores](https://www.youtube.com/watch?v=fNk_zzaMoSs) — punto de partida de la serie
   - Cap. 2: [Combinaciones lineales, espacio generado y vectores base](https://www.youtube.com/watch?v=k7RM-ot2NWY) — combinaciones lineales, span y bases
2. **Khan Academy — Linear Algebra** — Más ejercicios y práctica. Bueno como complemento para solidificar.
3. **Gilbert Strang — MIT 18.06** — El curso completo de álgebra lineal del MIT. Más profundo, para cuando quieras dominar el tema.

### Lectura
- **"Mathematics for Machine Learning"** Cap. 2 (Linear Algebra) — Deisenroth et al. Gratuito en mml-book.github.io.
- **"Deep Learning Book"** Cap. 2 (Linear Algebra) — Goodfellow et al. Gratuito en deeplearningbook.org.
- **"Introduction to Linear Algebra"** — Gilbert Strang. El libro de referencia clásico.

### Práctica
- **NumPy documentation** — Tutorial de array basics y linear algebra (`numpy.linalg`).
- **Kaggle — Intro to Linear Algebra** — Micro-curso práctico.

---

## Checklist de comprensión

Antes de pasar al siguiente tema, deberías poder responder:

- [ ] ¿Qué representa geométricamente el producto punto de dos vectores?
- [ ] ¿Por qué la multiplicación de matrices no es conmutativa (AB ≠ BA)?
- [ ] ¿Qué pasa dimensionalmente cuando multiplicas una matriz (m×n) por un vector (n×1)?
- [ ] ¿Qué diferencia hay entre regularización L1 y L2, y por qué L1 produce sparsity?
- [ ] ¿Qué son los eigenvalues y cómo se relacionan con PCA?
- [ ] ¿Por qué el mecanismo de atención en Transformers usa producto punto?
- [ ] ¿Qué es LoRA y por qué funciona con matrices de bajo rango?
