# Guía de Examen — Machine Learning
**Lectures 6, 7 y 8 · Dr. Ahmed Aljarah**

---

## Índice

1. [Random Forest](#1-random-forest)
2. [Neural Networks — Forward Propagation](#2-neural-networks--forward-propagation)
3. [Neural Networks — Backpropagation](#3-neural-networks--backpropagation)
4. [K-Means Clustering](#4-k-means-clustering)
5. [Apriori Algorithm — Reglas de Asociación](#5-apriori-algorithm--reglas-de-asociación)
6. [Hoja de Fórmulas Rápida](#6-hoja-de-fórmulas-rápida)
7. [Posibles Preguntas de Examen](#7-posibles-preguntas-de-examen)

---

## 1. Random Forest

### ¿Qué es?
Algoritmo de ML que usa **múltiples árboles de decisión** en lugar de uno solo. Cada árbol se entrena con muestras aleatorias y subconjuntos de features distintos.

- **Clasificación** → Majority voting (la clase más votada gana)
- **Regresión** → Promedio de las predicciones de todos los árboles
- Reduce overfitting comparado con un solo árbol de decisión

### Ventajas
- No overfitting (múltiples árboles lo reducen)
- Alta precisión en bases de datos grandes
- Mantiene precisión aunque falten datos (missing values)

### Algoritmo paso a paso
1. Construir múltiples árboles con datasets bootstrap distintos
2. En cada split, seleccionar un subconjunto aleatorio de features
3. Cada árbol genera su predicción independiente
4. Combinar resultados → voting (clasificación) o promedio (regresión)

### Bootstrap Sampling — clave del algoritmo

Método para crear datasets de entrenamiento distintos para cada árbol:
- Se seleccionan muestras **con reemplazo** (replacement)
- Después de tomar una muestra, se devuelve al pool antes de la siguiente
- Un dato puede aparecer varias veces; otro puede no aparecer
- Genera diversidad entre árboles → reduce correlación entre ellos

> **⚠️ Diferencia clave:** Bootstrap = muestreo con reemplazo. No es lo mismo que dividir el dataset en partes.

### Random Subset of Variables
En cada split del árbol **no se usan todos los features**, sino un subconjunto aleatorio. Esto genera aún más diversidad entre los árboles.

### Parámetros clave en sklearn

```python
# Clasificación
RF = RandomForestClassifier(n_estimators=100, random_state=2)
RF.fit(x_train, y_train)
y_predict = RF.predict(x_test)

# Regresión
RFR = RandomForestRegressor(n_estimators=100, random_state=42)
RFR.fit(x_train, y_train)
y_predict = RFR.predict(x_test)
```

| Parámetro | Descripción |
|-----------|-------------|
| `n_estimators` | Número de árboles en el bosque |
| `random_state` | Semilla para reproducibilidad |

**Evaluación:**
- Clasificación: `accuracy_score`, `classification_report`
- Regresión: `RMSE = √MSE`, `r2_score`

---

## 2. Neural Networks — Forward Propagation

### Conceptos base

| Componente | Descripción |
|-----------|-------------|
| **Neurona** | Recibe inputs, multiplica por pesos, suma bias, aplica activación |
| **Pesos (w)** | Controlan la importancia de cada input |
| **Bias (b)** | Desplaza el valor de salida |
| **Capas** | Input → Hidden(s) → Output |

### Fórmulas de Forward Propagation

```
z[l] = W[l] · a[l-1] + b[l]
a[l] = f(z[l])
```

| Variable | Significado |
|----------|-------------|
| `z[l]` | Net input de la capa l (suma ponderada + bias) |
| `W[l]` | Matriz de pesos de la capa l |
| `a[l-1]` | Activaciones de la capa anterior (o inputs si l=1) |
| `b[l]` | Bias de la capa l |
| `f(z)` | Función de activación |

### Funciones de Activación

#### Sigmoid
```
f(z) = 1 / (1 + e^(-z))        Salida: [0, 1]

Clasificación binaria:
  f(z) ≥ 0.5  →  Clase 1
  f(z) < 0.5  →  Clase 0

Derivada máxima = 0.25 (en z = 0)
```

#### ReLU (Rectified Linear Unit)
```
f(z) = max(0, z)                Salida: [0, ∞)

  Si z > 0  →  output = z
  Si z ≤ 0  →  output = 0

Derivada:
  Si z > 0  →  1
  Si z ≤ 0  →  0

✓ Recomendada para capas ocultas (evita vanishing gradient)
```

#### Softmax
```
p_k = e^(z_k) / Σ e^(z_j)

- Convierte scores en probabilidades
- La suma de todas las p_k = 1
- Usada en: capa de output para clasificación multi-clase
```

#### Tanh
```
f(z) = (e^z - e^(-z)) / (e^z + e^(-z))    Salida: [-1, 1]

- Centrada en 0 (mejor que sigmoid)
- También sufre vanishing gradient en valores extremos
```

### ¿Cuándo usar cada función de activación?

| Dónde | Tarea | Función |
|-------|-------|---------|
| Output layer | Clasificación binaria | Sigmoid |
| Output layer | Clasificación multi-clase | Softmax |
| Output layer | Regresión | Sin activación (lineal) |
| Hidden layers | Recomendado | **ReLU** |
| Hidden layers | Alternativas | Sigmoid / Tanh |

### Vanishing Gradient Problem
Ocurre cuando los gradientes se vuelven muy pequeños durante backprop, causando aprendizaje muy lento o nulo. Se da especialmente en redes profundas con Sigmoid o Tanh (derivada máxima = 0.25). **Solución: usar ReLU en capas ocultas.**

---

## 3. Neural Networks — Backpropagation

Calcula cuánto contribuyó cada peso al error y los ajusta para reducirlo. Va de la capa de output hacia la capa de input.

### Paso 1 — Calcular delta (δ) en la capa de output

```
δ_output = a_output · (1 - a_output) · (y - a_output)
```

| Variable | Significado |
|----------|-------------|
| `a_output` | Activación de la neurona de salida (y_pred) |
| `y` | Valor real (ground truth) |
| `(1 - a_output)` | Derivada de sigmoid en esa neurona |

### Paso 1b — Delta en capas ocultas (propagando hacia atrás)

```
δ_hidden = a_h · (1 - a_h) · Σ(δ_next · w_conexión)
```

| Variable | Significado |
|----------|-------------|
| `a_h` | Activación de la neurona oculta |
| `δ_next` | Delta de la capa siguiente (ya calculado) |
| `w_conexión` | Peso que conecta esta neurona con la capa siguiente |

### Paso 2 — Calcular gradiente (ΔW)

```
ΔW_ij = η · δ_j · a_i
```

| Variable | Significado |
|----------|-------------|
| `η (eta)` | Learning rate (tasa de aprendizaje) |
| `δ_j` | Delta de la neurona destino |
| `a_i` | Activación de la neurona origen (o el input si es la primera capa) |

### Paso 3 — Actualizar pesos y bias

```
w_new = w_old + ΔW
b_new = b_old + η · δ
```

> **Nota:** Se suma (no resta) porque el delta ya lleva el signo correcto. El bias se actualiza igual pero sin multiplicar por `a_i`.

### Ejemplo completo de backprop (del examen)

Red: x1=1, x2=0, x3=1 → H4, H5 → O6  
Pesos iniciales: W14=0.2, W15=-0.3, W24=0.4, W25=0.1, W34=-0.5, W35=0.2  
Biases: B4=-0.4, B5=0.2, B6=0.1  
Pesos de salida: W46=-0.3, W56=-0.2  
y_real=1, η=0.9

**Cálculo forward (resumido):**
- z4 = 0.2·1 + 0.4·0 + (-0.5)·1 + (-0.4) = -0.7 → H4 = sigmoid(-0.7) ≈ 0.332
- z5 = (-0.3)·1 + 0.1·0 + 0.2·1 + 0.2 = 0.1 → H5 = sigmoid(0.1) ≈ 0.525
- z6 = (-0.3)·0.332 + (-0.2)·0.525 + 0.1 = -0.105 → O6 ≈ 0.474

**Deltas:**
- δ6 = 0.474·(1-0.474)·(1-0.474) = 0.131
- δ4 = 0.332·(1-0.332)·(0.131·(-0.3)) = -0.0087
- δ5 = 0.525·(1-0.525)·(0.131·(-0.2)) = -0.0065

**Gradientes ΔW:**
- Δw46 = 0.9·0.131·0.332 = 0.039
- Δw56 = 0.9·0.131·0.525 = 0.062
- Δw14 = 0.9·(-0.0087)·1 = -0.0078
- Δw15 = 0.9·(-0.0065)·1 = -0.0059

**Pesos actualizados:**
- w46_new = -0.3 + 0.039 = **-0.261**
- w56_new = -0.2 + 0.062 = **-0.138**
- w14_new = 0.2 + (-0.0078) = **0.192**
- b6_new = 0.1 + 0.9·0.131 = **0.218**

---

## 4. K-Means Clustering

### ¿Qué es?
Algoritmo de clustering basado en distancia. Agrupa datos similares en K clusters sin necesitar etiquetas (unsupervised). Asigna cada punto al centroide más cercano.

### Algoritmo paso a paso
1. Elegir K (número de clusters)
2. Inicializar K centroides (aleatoriamente o con K-Means++)
3. Asignar cada punto al centroide más cercano
4. Recalcular centroides como la media de cada cluster
5. Repetir pasos 3 y 4 hasta que los centroides no cambien

### Fórmula del Centroide

```
μ_k = (1/n) · Σ x_i
```

| Variable | Significado |
|----------|-------------|
| `μ_k` | Nuevo centroide del cluster k |
| `n` | Número de puntos en el cluster |
| `x_i` | Cada punto de datos en ese cluster |

### WCSS — Within-Cluster Sum of Squares

```
WCSS = Σ(k=1 a K)  Σ(x_i ∈ C_k)  ||x_i - μ_k||²
```

| Variable | Significado |
|----------|-------------|
| `K` | Número de clusters |
| `C_k` | Conjunto de puntos en el cluster k |
| `x_i` | Punto de datos |
| `μ_k` | Centroide del cluster k |

Mide la distancia total entre puntos y sus centroides. **Cuanto menor el WCSS, mejor el clustering.**

> **Ejemplo del examen:**  
> Cluster 1: (1,1) y (2,2), centroide (1.5, 1.5)  
> WCSS₁ = [(1-1.5)²+(1-1.5)²] + [(2-1.5)²+(2-1.5)²] = 0.5 + 0.5 = **1**  
> Cluster 2: (8,8) y (9,9), centroide (8.5, 8.5)  
> WCSS₂ = 0.5 + 0.5 = **1**  
> **WCSS Total = 2**

### Cómo elegir K óptimo

#### Método del Codo (Elbow Method)
1. Aplicar K-Means con K = 1, 2, 3, … (ej. hasta 10)
2. Calcular WCSS para cada K
3. Graficar WCSS vs K
4. El "codo" (bend en la curva) = K óptimo

**Patrón:** descenso rápido → **codo** → descenso lento. Agregar más clusters ya no mejora significativamente.

#### Método Silhouette

```
S(i) = (b(i) - a(i)) / max{a(i), b(i)}
```

| Variable | Significado |
|----------|-------------|
| `a(i)` | Distancia promedio entre el punto i y los demás puntos de su mismo cluster |
| `b(i)` | Distancia promedio entre el punto i y todos los puntos del cluster vecino más cercano |

**Interpretación del score:**
| Score | Significado |
|-------|-------------|
| S ≈ 1 | Punto bien agrupado |
| S ≈ 0 | Punto está entre dos clusters |
| S ≈ -1 | Punto probablemente en el cluster equivocado |

El Silhouette Score global = Σ S(i) / N. El K con el **score más alto** es el óptimo.

### K-Means++ — Inicialización mejorada

Mejora la selección de centroides iniciales para mejores resultados:

```
P(x) = D(x)² / Σ D(x')²
```

| Variable | Significado |
|----------|-------------|
| `P(x)` | Probabilidad de seleccionar el punto x como siguiente centroide |
| `D(x)` | Distancia del punto x al centroide existente más cercano |
| `Σ D(x')²` | Suma de distancias al cuadrado de todos los puntos |

**Puntos más lejanos tienen mayor probabilidad** de ser elegidos como siguiente centroide → centroides bien distribuidos desde el inicio.

### Desventajas de K-Means
1. Hay que definir K de antemano
2. Resultados dependen de la inicialización de los centroides (K-Means++ lo mejora)

### Estandarización antes de K-Means

```
X_scaled = (Xi - μ) / σ
```

Se usa `StandardScaler` de sklearn para que todas las features tengan media=0 y std=1 antes de aplicar K-Means (importante porque es basado en distancias).

---

## 5. Apriori Algorithm — Reglas de Asociación

### ¿Qué es?
Técnica de data mining para encontrar items que frecuentemente aparecen juntos en transacciones. Base del market basket analysis.

**Formato de regla:** X → Y  
Si X aparece, Y probablemente también aparece. Ej: {Bread, Butter} → Milk

### Algoritmo paso a paso
1. **Contar frecuencia** de cada item → itemsets frecuentes (≥ min_support)
2. **Combinar** itemsets frecuentes en grupos más grandes (pares, triples…)
3. **Eliminar** grupos que no cumplen min_support (principio anti-monotónico)
4. **Generar reglas** y evaluar con support, confidence y lift

### Las 3 métricas clave

#### 1. Support
```
Support(X) = Transacciones que contienen X / Total de transacciones
```
¿Qué tan frecuente aparece el itemset? Valor entre 0 y 1.

#### 2. Confidence
```
Confidence(X→Y) = Support(X ∪ Y) / Support(X)
```
¿Qué tan probable es Y dado que ocurrió X? Si ≥ min_confidence → **regla fuerte**.

#### 3. Lift
```
Lift(X→Y) = Confidence(X→Y) / Support(Y)
```

| Lift | Significado |
|------|-------------|
| Lift = 1 | No hay relación entre los items |
| Lift > 1 | Asociación positiva (ocurren juntos más de lo esperado) |
| Lift < 1 | Asociación negativa |

### Ejemplo completo del examen

**Transacciones:**
| T | Items |
|---|-------|
| T1 | Bread, Butter, Milk |
| T2 | Bread, Butter |
| T3 | Beer, Cookies, Diapers |
| T4 | Milk, Diapers, Bread, Butter |
| T5 | Beer, Diapers |

**Parámetros:** min_support = 40% (0.40), min_confidence = 70% (0.70)

**min_support_count = 0.40 × 5 = 2**

**Itemsets frecuentes (support_count ≥ 2):**
- 1-itemsets: Bread(3), Butter(3), Milk(2), Beer(2), Diapers(3)
- 2-itemsets: {Bread,Butter}(3), {Bread,Milk}(2), {Butter,Milk}(2), {Beer,Diapers}(2)
- 3-itemsets: {Bread,Butter,Milk}(2)

**Cálculo de Confidence (ejemplos):**

```
Confidence(Bread→Butter) = 3/3 = 100% ✓ Fuerte
Confidence(Butter→Bread) = 3/3 = 100% ✓ Fuerte
Confidence(Bread→Milk)   = 2/3 = 67%  ✗ Débil
Confidence(Milk→Bread)   = 2/2 = 100% ✓ Fuerte
Confidence(Beer→Diapers) = 2/2 = 100% ✓ Fuerte
Confidence(Diapers→Beer) = 2/3 = 67%  ✗ Débil
Confidence(Milk→Bread,Butter) = 2/2 = 100% ✓ Fuerte
```

> **Truco:** `min_support_count = min_support × N_transacciones`. Filtrar por este número antes de calcular confidence.

---

## 6. Hoja de Fórmulas Rápida

### Funciones de Activación
```
Sigmoid:   f(z) = 1 / (1 + e^(-z))           Salida [0,1]
Tanh:      f(z) = (e^z - e^(-z))/(e^z+e^(-z)) Salida [-1,1]
ReLU:      f(z) = max(0, z)                    Salida [0,∞)
Softmax:   p_k = e^(z_k) / Σ e^(z_j)          Σp = 1
```

### Backpropagation
```
Forward:         z = Σ(w_i · x_i) + b,   a = sigmoid(z)

Delta output:    δ_out = a_out(1-a_out)(y - a_out)

Delta hidden:    δ_h = a_h(1-a_h) · Σ(δ_next · w_conexión)

Gradiente peso:  ΔW_ij = η · δ_j · a_i

Gradiente bias:  Δb = η · δ

Actualizar:      w_new = w_old + ΔW
                 b_new = b_old + Δb
```

### K-Means
```
Centroide:   μ_k = (1/n) · Σ x_i
WCSS:        Σ(k) Σ(x_i ∈ Ck) ||x_i - μ_k||²
Silhouette:  S(i) = (b(i)-a(i)) / max{a(i),b(i)}
K-Means++:   P(x) = D(x)² / Σ D(x')²
```

### Apriori
```
Support(X)      = count(X) / N_transacciones

Confidence(X→Y) = Support(X∪Y) / Support(X)

Lift(X→Y)       = Confidence(X→Y) / Support(Y)

min_support_count = min_support × N_transacciones

Regla fuerte: Confidence ≥ min_confidence
```

### Evaluación de Modelos
```
RF Regresión:      RMSE = sqrt(MSE),  R² score
NN Clasificación:  accuracy_score, classification_report
NN Regresión:      Loss=MSE, métrica=MAE, R² score
K-Means:           km.inertia_  → WCSS del modelo
```

---

## 7. Posibles Preguntas de Examen

### Random Forest

**P: ¿Cuál es la diferencia entre RF para clasificación y regresión?**  
R: Clasificación usa majority voting (la clase más votada). Regresión usa el promedio de las predicciones de todos los árboles.

**P: ¿Qué es Bootstrap Sampling?**  
R: Muestreo con reemplazo para crear datasets distintos para cada árbol. Después de tomar cada muestra, se devuelve al pool. Genera diversidad entre los árboles.

**P: ¿Por qué RF reduce el overfitting vs un solo árbol?**  
R: Combina predicciones de muchos árboles entrenados con datos y features diferentes. Los errores individuales se cancelan al votar/promediar.

---

### Neural Networks

**P: Dado z = 1.2, calcula la activación sigmoid y determina la clase.**  
R: f(1.2) = 1/(1+e^(-1.2)) ≈ 0.769. Como 0.769 ≥ 0.5 → **Clase 1**.

**P: ¿Cómo se calcula el delta de una neurona oculta?**  
R: δ_hidden = a_h · (1 - a_h) · Σ(δ_next · w_conexión)

**P: ¿Por qué se recomienda ReLU en capas ocultas en lugar de Sigmoid?**  
R: ReLU evita el vanishing gradient. Sigmoid tiene derivada máxima de 0.25, haciendo que en redes profundas los gradientes se vuelvan muy pequeños y el aprendizaje se detenga. ReLU tiene derivada 1 para valores positivos.

**P: ¿Cuándo se usa Softmax vs Sigmoid en la capa de salida?**  
R: Sigmoid para clasificación binaria. Softmax para clasificación multi-clase. Sin activación para regresión.

---

### K-Means

**P: Calcula el WCSS para Cluster A = {(2,2),(4,4)} y Cluster B = {(8,6),(10,8)}.**  
R:  
- Centroide A = (3,3). WCSS_A = (2-3)²+(2-3)² + (4-3)²+(4-3)² = 2+2 = 4  
- Centroide B = (9,7). WCSS_B = (8-9)²+(6-7)² + (10-9)²+(8-7)² = 2+2 = 4  
- **WCSS Total = 8**

**P: ¿Cuáles son las dos desventajas de K-Means?**  
R: 1) Hay que definir K de antemano. 2) Resultados dependen de la inicialización de centroides.

**P: ¿Qué significa S(i) ≈ -1 en Silhouette?**  
R: El punto fue asignado al cluster incorrecto: está más cerca del cluster vecino que de su propio cluster.

---

### Apriori

**P: Con 5 transacciones, Support(Bread)=3/5, Support(Milk)=2/5, Support({Bread,Milk})=2/5. Calcula Confidence(Bread→Milk) y Lift.**  
R:  
- Confidence = (2/5)/(3/5) = 2/3 ≈ **67%** → Con min_confidence=70%, regla débil  
- Lift = 0.667/0.4 = **1.67** → Lift > 1, asociación positiva

**P: ¿Qué es el principio anti-monótono de Apriori?**  
R: Si un itemset no es frecuente, ningún superconjunto suyo puede ser frecuente. Permite eliminar combinaciones sin calcularlas, mejorando la eficiencia.

---

*Guía elaborada con base en las lecturas del Dr. Ahmed Aljarah — Machine Learning*