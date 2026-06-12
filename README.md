# EnergIA

Plataforma integral de análisis y predicción de energías renovables utilizando modelos de Machine Learning y arquitectura de datos escalable.

## Descripción

**EnergIA** es un proyecto de ciencia de datos que integra múltiples fuentes de información para analizar y predecir tendencias en energías renovables a nivel global. El proyecto implementa una arquitectura Medallion (Bronze-Silver-Gold) para la gestión de datos, con pipelines ETL y modelos de IA tanto en entorno local como en Databricks.

### Objetivos Principales
- Análisis exploratorio de datos sobre energías renovables
- Predicción de patrones de consumo y generación de energía renovable
- Modelado con redes neuronales y métodos de ensemble (XGBoost)
- Procesamiento de datos a escala con PySpark
- Visualización interactiva con Power BI

---
## Indice
* [Estructura del Proyecto](#estructura-del-proyecto)
* [Inicio Rápido](#inicio-rápido)
* [Pipeline de Datos](#pipeline-de-datos-medallion-architecture)
* [Modelos Machine Learning](#modelos-machine-learning)
* [Dependencias Principales](#dependencias-principales)
* [Análisis Exploratorio](#análisis-exploratorio-eda)
* [Ejecución del Pipeline](#ejecución-del-pipeline)
* [Power BI Dashboard](#power-bi-dashboard)
* [Documentación Técnica](#documentación-técnica)
* [Configuración de Credenciales](#configuración-de-credenciales)
* [Flujo de Datos](#flujo-de-datos)
* [Troubleshooting](#troubleshooting)
* [Autores](#autores)
* [Licencia](#licencia)
---
## Estructura del Proyecto

```
EnergIA/
├── data/                          # Almacenamiento de datos por capas
│   ├── 00_bronze/                # Datos crudos (Raw)
│   │   ├── 00_raw/              # Archivos CSV originales
│   │   │   ├── gdp_api.csv
│   │   │   ├── origen_continentes.csv
│   │   │   └── renewable_energy_share_2000_2025.csv
│   │   └── 01_eda/              # Análisis exploratorio
│   │       └── analisis_eda.ipynb
│   ├── 01_silver/               # Datos procesados (limpieza y transformación)
│   └── 02_gold/                 # Datos curados (listo para análisis)
│       ├── 00_models_predict/   # Modelos entrenados y métricas
│       └── data_gold_curated/   # Datos finales curados
├── src/                          # Código fuente local
│   ├── 00_ingest/               # Ingesta de datos en Bronze
│   │   └── ingest_to_bronze.ipynb
│   ├── 01_processed/            # Transformación a Silver
│   │   └── silver_etl.ipynb
│   └── 02_model/                # Modelos y predicciones
│       └── models_predict.ipynb
├── src_databricks/              # Implementación en Databricks
│   ├── 00_bronze/
│   │   ├── ingest_to_bronze_databricks.ipynb
│   │   └── 01_eda_databricks/
│   ├── 01_silver/
│   │   └── silver_etl_databricks.ipynb
│   └── 02_gold/
│       └── models_predict_databricks.ipynb
├── power_bi/                    # Dashboards Power BI
├── documentacion/               # Documentación del proyecto
│   ├── DATA_CONTRACT.pdf        # Esquema de datos
│   ├── INFORME_ETL_&_IA.pdf    # Detalle técnico ETL e IA
│   └── INFORME_BIGDATA.pdf     # Análisis Big Data
├── pyproject.toml              # Configuración de dependencias
└── README.md                   # Este archivo
```

---

## Inicio Rápido

### Requisitos Previos
- **Python:** 3.11 (ver [.python-version](.python-version))
- **Gestor de paquetes:** `uv` (recomendado) o `pip`
- **Credenciales Kaggle:** Para descargar datasets

### Instalación

1. **Clona el repositorio:**
```bash
git clone <url-repositorio>
cd EnergIA
```

2. **Configura las credenciales de Kaggle:**
```bash
cp .env.example .env
# Edita .env con tus credenciales
# KAGGLE_USERNAME=tu_usuario
# KAGGLE_API_TOKEN=tu_token
```

3. **Instala las dependencias:**
```bash
# Con uv (recomendado)
uv sync

# O con pip
pip install -e ".[dev]"
```

4. **Verifica la instalación:**
```bash
python -c "import torch, pandas, pyspark; print('✅ Dependencias OK')"
```

---

## Pipeline de Datos (Medallion Architecture)

### Bronze Layer (Raw Data)
**Ubicación:** `data/00_bronze/`

Almacena datos originales sin procesamiento:
- `gdp_api.csv` - PIB de países (fuente: API)
- `origen_continentes.csv` - Información geográfica de continentes
- `renewable_energy_share_2000_2025.csv` - Porcentaje de energía renovable por país

**Notebook:** `src/00_ingest/ingest_to_bronze.ipynb`

### Silver Layer (Cleaned & Transformed)
**Ubicación:** `data/01_silver/`

Datos limpiados, transformados y validados:
- Eliminación de valores nulos y duplicados
- Estandarización de formatos
- Enriquecimiento de datos (joins entre fuentes)
- Validación de calidad

**Notebook:** `src/01_processed/silver_etl.ipynb`

### Gold Layer (Curated Data)
**Ubicación:** `data/02_gold/`

Datos listos para análisis y modelado:
- Dataset final curado (`data_gold_curated/`)
- Modelos entrenados (`.pt` para PyTorch, `.json` para XGBoost)
- Métricas de evaluación

**Notebook:** `src/02_model/models_predict.ipynb`

---

## Modelos Machine Learning

### Modelos Disponibles

#### **Redes Neuronales (PyTorch)**
- `mejor_modelo_regresor_red_neuronal.pt` - Mejor modelo de regresión
- `modelo_share_nn.pt` - Predicción de porcentaje de energía renovable
- `modelo_umbral_nn.pt` - Clasificación de umbral energético

**Métrica:** MSE, MAE, R²

#### **XGBoost**
- `modelo_share_xgb.json` - Gradient Boosting para porcentaje
- `modelo_umbral_xgb.json` - Gradient Boosting para clasificación

**Métrica:** Comparativa en `resumen_modelos.csv`

### Evaluación
Las métricas de cada modelo se encuentran en:
- `metricas_modelo_share.csv`
- `metricas_modelo_umbral.csv`
- `metricas_regresion_evaluacion.csv`
- `resumen_modelos.csv`

---

## Dependencias Principales

```toml
pandas<3                      # Manipulación de datos
pyspark>=3.5.0               # Procesamiento distribuido
scikit-learn>=1.8.0          # Algoritmos ML
xgboost>=3.2.0               # Gradient Boosting
torch>=2.10.0                # Redes neuronales
matplotlib>=3.10.0           # Visualización
seaborn>=0.13.2              # Visualización estadística
ydata-profiling>=4.18.4      # Perfil automático de datos
kaggle>=1.7.4                # Descarga de datasets
wbgapi>=1.0.14               # APIs de datos mundiales
```

Ver [pyproject.toml](pyproject.toml) para la lista completa.

---

## Análisis Exploratorio (EDA)

Se incluye análisis exploratorio completo:
- **Local:** `data/00_bronze/01_eda/analisis_eda.ipynb`
- **Databricks:** `src_databricks/00_bronze/01_eda_databricks/analisis_eda_databricks.ipynb`

**Herramientas utilizadas:**
- Sweetviz
- YData Profiling
- Matplotlib & Seaborn

---

## Ejecución del Pipeline

### Opción 1: Ejecución Local
```bash
# 1. Ingesta de datos a Bronze
jupyter notebook src/00_ingest/ingest_to_bronze.ipynb

# 2. Transformación a Silver
jupyter notebook src/01_processed/silver_etl.ipynb

# 3. Modelado en Gold
jupyter notebook src/02_model/models_predict.ipynb
```

### Opción 2: Ejecución en Databricks
```bash
# Ejecutar notebooks en Databricks
src_databricks/00_bronze/ingest_to_bronze_databricks.ipynb
src_databricks/01_silver/silver_etl_databricks.ipynb
src_databricks/02_gold/models_predict_databricks.ipynb
```

---

## Power BI Dashboard

Visualizaciones interactivas disponibles en `power_bi/`

**Dashboards incluidos:**
- Análisis de tendencias de energía renovable
- Comparativa por continente y país
- Predicciones de modelos ML
- Métricas de desempeño

---

## Documentación Técnica

Consulta los siguientes documentos en `documentacion/`:

| Documento | Descripción |
|-----------|-------------|
| **DATA_CONTRACT.pdf** | Esquema de datos, tipos y relaciones |
| **INFORME_ETL_&_IA.pdf** | Detalles técnicos del ETL (págs 3-7) e IA (págs 8-13) |
| **INFORME_BIGDATA.pdf** | Análisis Big Data y escalabilidad |

---

## Configuración de Credenciales

### Variables de Entorno
Crear archivo `.env` basado en `.env.example`:

```bash
KAGGLE_USERNAME=tu_usuario_kaggle
KAGGLE_API_TOKEN=tu_token_kaggle
```

**Obtener credenciales de Kaggle:**
1. Accede a https://www.kaggle.com/settings/account
2. Descarga `kaggle.json`
3. Extrae el usuario y token

---

## Flujo de Datos

```
┌─────────────────┐
│  DATOS CRUDOS   │
│  (APIs, CSV)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────────┐
│   BRONZE LAYER  │─────▶│  EDA & Análisis  │
│   (Raw Data)    │      │  (Exploración)   │
└────────┬────────┘      └──────────────────┘
         │
         ▼
┌─────────────────┐
│   SILVER LAYER  │
│ (Limpio, válido)│
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────────┐
│    GOLD LAYER   │─────▶│  MODELOS ML      │
│ (Curado, listo) │      │ (NN, XGBoost)    │
└────────┬────────┘      └──────────────────┘
         │
         ▼
┌─────────────────┐
│   POWER BI      │
│  (Dashboards)   │
└─────────────────┘
```

---

## Troubleshooting

### Error: "ModuleNotFoundError"
```bash
# Reinstala las dependencias
uv sync --force
```

### Error: "Kaggle API Key not found"
```bash
# Verifica que .env está configurado correctamente
cat .env
# Asegúrate de tener variables KAGGLE_USERNAME y KAGGLE_API_TOKEN
```

### Jupyter Notebook no abre
```bash
# Instala ipykernel
pip install ipykernel
jupyter notebook
```

---

## Autores

*  Gabriel Tenreiro
*  Iván Alonso
*  Diego Coello
*  Adrián Sánchez
*  Mateo Fernández

---

## Licencia
Este proyecto está bajo la Licencia MIT. Consulta el archivo [LICENSE](LICENSE) para obtener más detalles.
