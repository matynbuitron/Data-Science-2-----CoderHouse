# Predicción de Precios de GPUs en la Nube e Impacto de la Demanda de Centros de Datos

Proyecto final desarrollado para el curso de **Data Science II**. El objetivo es construir un modelo de aprendizaje supervisado capaz de tasar el precio por hora de instancias GPU en la nube a partir de sus especificaciones técnicas, arquitectura y disponibilidad de mercado, aplicando técnicas de optimización de hiperparámetros y explicabilidad mediante **SHAP**.

---

## 1. Contexto y Problema de Negocio

La expansión de la Inteligencia Artificial generativa disparó la demanda de capacidad de cómputo en centros de datos, generando fuertes distorsiones en los precios de alquiler de GPUs tanto de segmento *datacenter* como *workstation* y *consumer*.

* **Tarea:** Aprendizaje supervisado — **Regresión**.
* **Variable objetivo (`target`):** Precio de lista por hora en dólares (`list_price_per_hour`).
* **Métricas de evaluación:**
  * **MAE (Mean Absolute Error):** Métrica principal de optimización, interpretable directamente en USD/hora y robusta frente a valores atípicos de aceleradores de servidor.
  * **RMSE (Root Mean Squared Error)** y **$R^2$:** Métricas complementarias para penalizar errores grandes en gamas altas y medir la capacidad explicativa global del modelo.

---

## 2. Fuente de Datos y Licencia

Los datos provienen del repositorio abierto [United-Compute/gpu-price-tracker](https://github.com/United-Compute/gpu-price-tracker) (publicado bajo **Licencia MIT**), que rastrea en tiempo real especificaciones de hardware y ofertas de proveedores cloud:

* `gpus.csv`: Catálogo de 78 modelos de GPUs con fabricante (`vendor`), memoria (`vram_gb`), segmento (`class`) y factor de forma (`form_factor`).
* `offers.csv`: Más de 3.600 ofertas reales en la nube con precios por hora, modalidad (`on_demand` vs. `spot`), tipo de nube (`datacenter` vs. `community`), cantidad de GPUs por nodo y disponibilidad regional.

> **Nota de reproducibilidad:** El notebook descarga los archivos directamente desde las URLs públicas (`raw.githubusercontent.com`) del repositorio oficial, por lo que no requiere descargas manuales ni configuración de rutas locales para ejecutarse.

---

## 3. Pipeline Metodológico

1. **Análisis Exploratorio de Datos (EDA):** Integración de tablas mediante `gpu_id`, diagnóstico de valores nulos según disponibilidad de stock (`in_stock`), análisis de asimetría de precios y dispersión por bandas de VRAM.
2. **Ingeniería de Atributos:** Prevención de fuga de datos (*data leakage*) y creación de variables con relevancia técnica y comercial:
   * `num_regions`: cantidad de regiones geográficas disponibles extraída del campo JSON `regions`.
   * `vram_total_cluster`: capacidad total de memoria del nodo (`vram_gb * gpu_count`).
   * `is_multi_gpu`: indicador de instancias multi-GPU.
   * `is_high_speed_interconnect`: identificación de arquitecturas de alta velocidad (`SXM`, `Superchip`, `OAM`) frente a `PCIe`.
   * `days_since_change`: días transcurridos desde la última actualización de precio.
   * `stock_level_ord`: codificación ordinal del nivel de inventario.
3. **Modelado y Optimización:** Preprocesamiento encapsulado mediante `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) y validación cruzada de 5 particiones (`KFold`) optimizando el MAE con `RandomizedSearchCV`.
4. **Explicabilidad con SHAP:** Análisis global (*Beeswarm Summary Plot*) y local (*Waterfall Plot*) mediante `shap.TreeExplainer`.

---

## 4. Resultados Obtenidos

Se comparó un modelo lineal base (**Ridge Regression**) frente a dos ensambles no lineales (**Random Forest** y **XGBoost**) sobre el conjunto de prueba (20%):

| Modelo | CV MAE (USD/h) | Test MAE (USD/h) | Test RMSE (USD/h) | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost (Tuned)** | 0.4881 | 0.4716 | **0.8180** | **0.8952** |
| **Random Forest (Tuned)** | **0.4834** | **0.4708** | 0.8731 | 0.8806 |
| **Ridge (Baseline)** | 0.9465 | 0.8406 | 1.1953 | 0.7762 |

### Conclusiones clave de SHAP
* **Modelo seleccionado:** Se elige **XGBoost** por alcanzar el mejor equilibrio entre error medio (`MAE = USD 0,47/h`), menor penalización en instancias de gama alta (`RMSE = USD 0,82/h`) y mayor capacidad explicativa ($R^2 = 0,895$).
* **Drivers principales:** La capacidad de memoria (`vram_gb`) es el principal determinante del precio, seguida por el proveedor cloud (`Google Cloud`), la interconexión de alta velocidad (`is_high_speed_interconnect`), la modalidad `on_demand` y la VRAM total del clúster (`vram_total_cluster`).

---

## 5. Estructura del Repositorio

```text
├── gpu_pricing_xgboost_shap.ipynb   # Notebook principal reproducible con todo el pipeline
├── requirements.txt                 # Dependencias del proyecto
└── README.md                        # Documentación general y resultados
```

---

## 6. Cómo Reproducir el Proyecto

### Opción A: Ejecución en Google Colab (Recomendada)
1. Abrir el archivo `.ipynb` directamente en Google Colab.
2. Ejecutar **Entorno de ejecución → Ejecutar todas** (la primera celda instala automáticamente las dependencias necesarias y descarga los datasets desde GitHub).

### Opción B: Ejecución Local
1. Clonar este repositorio desde GitHub y entrar a la carpeta del proyecto.
2. Instalar las dependencias ejecutando:
   ```bash
   pip install -r requirements.txt
   ```
3. Abrir Jupyter Notebook o VS Code y ejecutar `gpu_pricing_xgboost_shap.ipynb` de principio a fin.
