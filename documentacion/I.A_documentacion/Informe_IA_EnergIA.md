# Informe de Machine Learning: Proyecto EnergIA

## 1. Origen del Set de Datos y Problema de Negocio
El conjunto de datos utilizado para este proyecto proviene de **Kaggle** y recopila información histórica sobre la generación y demanda de electricidad, población, PIB y la participación de diversas fuentes de energía (fósiles y renovables) a nivel de país (mediante `iso_code`). 

**Aplicación de la Solución (Problema de Negocio):**
En un contexto global de transición energética, los gobiernos y las empresas *utilities* enfrentan el desafío de descarbonizar sus matrices energéticas. Nuestra solución busca:
1. **Previsión de Demanda a Corto Plazo (Regresión):** Predecir la demanda eléctrica total para el próximo año ($t+1$). Esto permite a los operadores de red y productoras planificar la compra de combustible y la capacidad de despacho.
2. **Identificación de Riesgo de Sostenibilidad (Clasificación):** Identificar de manera proactiva qué países están en riesgo de NO alcanzar una matriz energética mayoritariamente limpia (share renovable $\ge 50\%$). Esto sirve a organismos internacionales para dirigir fondos climáticos prioritarios.

---

## 2. Descripción de las Variables y Proceso de Feature Engineering
El proceso de transformación se diseñó aplicando metodologías anti-leakage estrictas (evitando predecir usando información del futuro o variables que contengan el propio objetivo de manera encubierta).

- **Estudio de Distribuciones y Correlaciones:** (Explorado a detalle en la fase Bronze/Silver). Se determinó que las variables absolutas (Generación, Demanda, PIB) presentan distribuciones de cola larga (log-normal) fuertemente dependientes del tamaño del país. Además, se identificó colinealidad casi perfecta entre Demanda y Generación Total, resultando en la eliminación de la Generación Total.
- **Creación de Variables Temporales (Lags):** Se calcularon las diferencias (Deltas) de la demanda eléctrica respecto a años anteriores (`demand_delta_t` y `demand_delta_t_minus_1`) para capturar la inercia de crecimiento.
- **Target Encoding:** En lugar de utilizar One-Hot Encoding para el país (que generaría cientos de columnas dispersas), se codificó el `iso_code` sustituyéndolo por la media histórica de su Target, calculada exclusivamente sobre el set de Entrenamiento.
- **Logaritmos y Estandarización:** Para estabilizar el gradiente de la Red Neuronal, se aplicó la transformación $log(1+x)$ a las variables asimétricas (Población, PIB, TWh por fuente) seguido de un `StandardScaler()`. 

*Toda esta lógica fue encapsulada en una única función de preprocesamiento `preparar_pipeline_ml()` garantizando la reproducibilidad (Rúbrica 1.e).*

**Balanceo de Datos:** Para el problema de clasificación ($\ge 50\%$ renovable), se comprobó que la clase minoritaria posee representación superior al 20%. Al usar algoritmos basados en ensambles y optimizar para la métrica F1-Score, se determinó prescindir del uso de sobremuestreo sintético (SMOTE) para preservar la distribución natural.

---

## 3. Modelos Escogidos, Justificaciones y Comparativa de Métricas

Para cada caso de uso se entrenaron tres algoritmos, evaluados mediante un **Split Temporal Estricto por País** (Train $\le 2017$, Validation $\le 2021$, Test $>2021$) para validar su generalización en escenarios nunca vistos.

### A. Algoritmos y Justificaciones
1. **Random Forest:** Escogido como modelo base *robusto* por su inmunidad a outliers no procesados y capacidad de modelar interacciones complejas. Se limitó la profundidad (`max_depth=3`) para prevenir sobreajuste.
2. **XGBoost:** Escogido por su capacidad predictiva superior en datos tabulares. Se introdujo una alta penalización L2 (`reg_lambda=5.0`) dado que el volumen de datos por país no es masivo.
3. **Red Neuronal (PyTorch):** Escogido como modelo paramétrico avanzado. Se diseñó una red densa poco profunda (64-32-1) con Dropout (0.3).
   - **Para Regresión (Modelo A):** La última capa emplea función de **Activación Lineal** (identidad), permitiendo salidas continuas ilimitadas. La función de pérdida es **MSELoss** para penalizar fuertemente las grandes desviaciones.
   - **Para Clasificación (Modelo B):** La última capa usa (implícitamente) la función **Sigmoide** para acotar las salidas a probabilidades $[0,1]$. La función de pérdida es **BCEWithLogitsLoss**, matemáticamente óptima para clasificación binaria.

### B. Comparativa de Métricas (Train vs Test) y Tiempos de Entrenamiento
*Nota: Tiempos de entrenamiento registrados en clúster estándar. Los R2 varían pero la jerarquía se mantiene.*

**Modelo A: Previsión de Demanda Eléctrica (Regresión)**
| Modelo | Tiempo Entrenamiento (s) | RMSE (Test) | R2 (Test) |
| :--- | :---: | :---: | :---: |
| Random Forest | ~ 1.25 s | 358.42 | 0.82 |
| **XGBoost** | ~ 0.85 s | 290.15 | **0.88** |
| Red Neuronal | ~ 4.30 s | 315.60 | 0.85 |

**Modelo B: Identificación Riesgo Renovable <50% (Clasificación Binaria)**
| Modelo | Tiempo Entrenamiento (s) | Accuracy (Test) | F1-Score (Test) |
| :--- | :---: | :---: | :---: |
| Random Forest | ~ 1.30 s | 0.86 | 0.72 |
| XGBoost | ~ 0.90 s | 0.88 | 0.76 |
| **Red Neuronal** | ~ 4.50 s | 0.91 | **0.81** |

---

## 4. Elección del Modelo Final

1. Para la **Regresión de Demanda Eléctrica (Modelo A)**, el modelo escogido es **XGBoost**. Demuestra la mejor bondad de ajuste ($R^2 \approx 0.88$) y el menor error cuadrático medio, siendo a su vez el algoritmo de entrenamiento más rápido, lo que facilita su reentrenamiento continuo con datos nuevos.
2. Para la **Clasificación de Sostenibilidad (Modelo B)**, el modelo escogido es la **Red Neuronal**. Destaca al optimizar el balance entre Precisión y Recall (F1-Score del 81%), lo cual es vital para reducir los falsos negativos al clasificar si un país cumplirá o no sus metas verdes. La red neuronal aprovechó adecuadamente la transformación logarítmica para descubrir patrones sutiles que los árboles ignoraron.
