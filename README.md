# Bike-Sharing Demand Forecasting — Washington D.C.

## Overview
The Washington D.C. bike-sharing system seeks to optimize fleet availability and improve operational efficiency. The goal is to forecast daily bike rental demand so that the system can better manage bike redistribution logistics and schedule preventive maintenance without disrupting service.

## Analytical Approach
This is a **time series forecasting problem** with exogenous variables (weather, day type). The methodology integrates classical statistical models, machine learning regressors wrapped with `skforecast`, and deep learning recurrent neural networks. Models are evaluated using **MAE** (Mean Absolute Error) and **MAPE** (Mean Absolute Percentage Error).

## Dataset
- **Source:** Bike Sharing Dataset from the UCI Machine Learning Repository, loaded via `skforecast.datasets.fetch_dataset(name='bike_sharing')`
- **Original granularity:** Hourly records
- **Resampled to:** Daily aggregates
- **Total records:** 731 daily observations (2011-01-02 to 2013-01-01)
- **Train/test split cutoff:** 2012-04-24
- **Target variable:** `users` — total daily bike rentals
- **Exogenous features:** holiday, workingday, weather, temp, atemp, hum, windspeed

## Methodology
1. **Business Understanding:** Predict daily demand to optimize redistribution and maintenance scheduling.
2. **Analytical Approach:** Time series forecasting with seasonal patterns and exogenous variables.
3. **Data Requirements:** System usage counts, temporal context (holidays/working days), weather conditions.
4. **Data Collection:** Load from `skforecast` UCI dataset; resample hourly data to daily (sum users, aggregate weather features).
5. **Data Understanding:**
   - Visual inspection of the time series
   - Seasonal decomposition (trend, seasonal, residual components)
   - Dickey-Fuller stationarity test: statistic = -1.872, p-value = 0.345 → **series is NOT stationary**
6. **Data Preparation:**
   - First-order differencing to achieve stationarity (p-value = 1.18e-21 after differencing)
   - Seasonal differencing (lag 7) also tested (p-value = 5.23e-18)
   - Train/test split at 2012-04-24
   - Separate train/validation/test splits for deep learning (LSTM/GRU): 16 months train / 4 months validation / remaining test
7. **Modeling:** 11 model configurations evaluated.
8. **Model Validation:** MAE and MAPE reported for all models on the held-out test set.

## Models Evaluated

| Model | MAE | MAPE |
|---|---|---|
| SARIMAX(6,1,2)(11,1,1,7) | 7,892.57 | 148.82% |
| Linear Regression (ForecasterRecursive) | 2,498.53 | 47.15% |
| K-Nearest Neighbors (ForecasterRecursive) | 2,588.76 | 48.18% |
| SVR (ForecasterRecursive) | 2,551.42 | 47.96% |
| Decision Tree (ForecasterRecursive) | 2,130.17 | 44.68% |
| Random Forest (ForecasterRecursive) | 3,163.14 | 54.07% |
| Extra Trees (ForecasterRecursive) | 2,652.09 | 48.19% |
| AdaBoost (ForecasterRecursive) | 4,372.37 | 69.92% |
| Gradient Boosting (ForecasterRecursive) | 3,671.36 | 60.30% |
| GRU (ForecasterRnn) | 868.42 | **32.92%** |
| **LSTM (ForecasterRnn)** | **851.26** | 35.04% |

All ML forecasters used `ForecasterRecursive` with lag grids of 7, 14, 21, 30 days.

## Best Model & Results
**LSTM** achieves the lowest MAE (851.26) and **GRU** achieves the lowest MAPE (32.92%). Both deep learning models dramatically outperform all classical and ML approaches.

- Deep learning (LSTM/GRU) reduces MAE by ~**60–70%** compared to the best ML model (Decision Tree: 2,130).
- All ML forecasters have MAPE > 44%, making them insufficient for precise demand planning.
- SARIMAX performs worst (MAPE 148.82%) despite being specifically designed for seasonal time series, likely due to the complexity of the series and the large number of seasonal parameters.
- The selected model for deployment is **LSTM** (`lags=7`, `MinMaxScaler` transformer).

## Project Structure
```
Trabajo4/
├── Solucion_Bikes.ipynb   # Main solution notebook
└── README.md              # This file
```

## Requirements
```
pandas
numpy
matplotlib
scikit-learn
statsmodels
skforecast
tensorflow / keras
dateutil
```

> Note: `skforecast` downloads the bike sharing dataset automatically on first run. A working internet connection is required.
