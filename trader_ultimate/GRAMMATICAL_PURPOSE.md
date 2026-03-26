He analizado la totalidad de los archivos proporcionados. A continuación, presento una documentación técnica detallada en formato Markdown que explica la arquitectura, los módulos y la lógica operativa de este sistema de trading avanzado.

***

# Documentación del Proyecto: Ultimate Trader v2

Este repositorio contiene un sistema de trading algorítmico de alta fidelidad que combina aprendizaje profundo (Deep Learning), modelos estadísticos y gestión de riesgo avanzada para la toma de decisiones financieras.

## 1. Resumen de la Arquitectura
El sistema opera bajo un flujo de **Ensemble-Meta-Learning**. No confía en un solo modelo, sino que integra tres arquitecturas distintas (TFT, TCN y XGBoost) cuyas predicciones son pesadas y calibradas por un Meta-Learner basado en el régimen de mercado (HMM).

### Componentes Clave:
* **Pipeline de Datos:** Multi-escala (Diario + Horario) con fuentes alternativas (Macro, Sentimiento, SEC 13F).
* **Modelos de Predicción:** Ensemble híbrido de Transformers, Redes Convolucionales Temporales y Gradient Boosting.
* **Detección de Régimen:** Modelos Ocultos de Markov (HMM) para adaptar la agresividad del sistema.
* **Gestión de Riesgo:** Paridad de Riesgo Jerárquica (HRP), Sizing de Kelly y Simulaciones Monte Carlo.
* **Ejecución Live:** Agente de Aprendizaje por Refuerzo (PPO) para el timing de entrada/salida.

---

## 2. Desglose de Módulos y Archivos

### A. Configuración y Control
* **`config.py`**: El cerebro paramétrico. Centraliza API Keys (FRED), hiperparámetros de modelos, umbrales de riesgo (Stop-loss ATR, Kelly Fraction) y parámetros de red.
* **`main.py`**: Orquestador principal. Gestiona el flujo desde la descarga de datos hasta la generación del dashboard final y la activación del modo *Live*.
* **`wandb_tracker.py`**: Integración con Weights & Biases para el seguimiento de experimentos, métricas de entrenamiento y visualización de portafolio.

### B. Gestión de Datos (`data/`)
* **`downloader.py`**: Maneja la ingesta desde múltiples fuentes:
    * `yfinance`: Precios históricos.
    * `FRED`: Datos macroeconómicos (tasas, CPI).
    * `FinBERT`: Análisis de sentimiento de noticias.
    * `SEC 13F`: Flujos institucionales de grandes fondos.
* **`features.py`**: Ingeniería de variables. Calcula indicadores técnicos (RSI, MACD, ATR), desequilibrios de volumen y alinea los datos macro temporales.
* **`dataset.py`**: Implementa el **Purged TimeSeriesSplit**. Esta es una pieza crítica que utiliza un "embargo gap" para evitar que el entrenamiento vea información del futuro (data leakage), un error común en el trading algorítmico.

### C. Modelos de Inteligencia Artificial (`models/`)
* **`tft.py` (Temporal Fusion Transformer)**: Captura dependencias temporales de largo plazo y prioriza qué variables son más importantes en cada momento.
* **`tcn.py` (Temporal Convolutional Network)**: Especialista en detectar patrones locales y micro-tendencias mediante convoluciones causales dilatadas.
* **`xgboost_model.py`**: Aporta robustez al manejar variables estáticas y macro. Incluye explicabilidad mediante valores **SHAP**.
* **`ensemble.py`**: Une los tres modelos anteriores. Utiliza **Platt Scaling** para calibrar las probabilidades (que un 70% de confianza signifique realmente un 70% de acierto histórico).
* **`hmm.py`**: Clasifica el mercado en tres estados: *Bull* (Alcista), *Bear* (Bajista) o *Lateral*. Ajusta los pesos de los modelos según este estado.

### D. Gestión de Riesgo y Portafolio (`risk/`)
* **`portfolio.py`**: Utiliza **Hierarchical Risk Parity (HRP)**. A diferencia de Markowitz, este método es mucho más estable y evita la concentración excesiva en activos correlacionados.
* **`sizing.py`**: 
    * **Kelly Fraction**: Optimiza el tamaño de la posición para maximizar el crecimiento logarítmico del capital.
    * **Monte Carlo**: Realiza 10,000 simulaciones para calcular el VaR (Value at Risk) y el CVaR.
    * **ATR Stop-Loss**: Stops adaptativos basados en la volatilidad real.

### E. Ejecución en Vivo (`live/`)
* **`ppo_agent.py`**: Un agente de Aprendizaje por Refuerzo (Proximal Policy Optimization). Su función no es predecir la dirección, sino optimizar el **cuándo** y el **cuánto** comprar/vender una vez que el Ensemble ha dado una señal.

---

## 3. Lógica de Operación (Paso a Paso)
1.  **Ingesta**: Se descargan datos de los tickers objetivo y variables macro.
2.  **Procesamiento**: Se crean features y se normalizan localmente por ventana para evitar sesgos.
3.  **Entrenamiento/Carga**: Se entrenan los modelos supervisados con validación cruzada purgada.
4.  **Inferencia**: El Ensemble genera una señal (BUY/HOLD/SELL) y una confianza calibrada.
5.  **Análisis de Riesgo**: Se filtran activos correlacionados y se asignan pesos mediante HRP.
6.  **Simulación**: Monte Carlo valida si el portafolio es resiliente a "cisnes negros".
7.  **Ejecución (Live)**: Si se activa el modo `--live`, el agente PPO gestiona la posición en tiempo real.

---

## 4. Detalles Técnicos de Implementación
* **Optimización de Hardware**: Uso de `torch.cuda.amp` (Mixed Precision) para acelerar el entrenamiento en GPUs y `torch.compile()` para optimizar kernels.
* **Robustez**: Todos los componentes de descarga tienen fallbacks (si falla una API, el sistema usa valores neutros para no detenerse).
* **Estadística Avanzada**: Uso de distribuciones t-Student en simulaciones para considerar colas pesadas (eventos extremos del mercado).

--
