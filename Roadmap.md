# ðŸš€ Time Series Forecasting Project Roadmap: From Data to Production (Upgraded 5/5)

## Executive Summary

This comprehensive roadmap guides you through building a **production-ready time series forecasting project** across **3 datasets** in approximately **8-12 weeks** (or 3-4 weeks full-time). You'll progress from data exploration through multiple model implementations to deployment-ready solutions, with strong emphasis on business impact and real-world applicability.

| Detail | Description |
|---|---|
| **What you'll build** | A complete forecasting system comparing classical, modern, and deep learning approaches across 3 domains |
| **What you'll learn** | End-to-end ML project management, model comparison, production considerations, business impact quantification |
| **Expected outcome** | A portfolio project demonstrating both technical depth and business acumen |
| **Total estimated time** | 60-80 hours across 7 phases |
| **Platform** | Kaggle (data, training, GPU) â†’ Deploy from Kaggle |

---

## ðŸŽ¯ The Power Trio: 3-Dataset Strategy

### Why 3 Datasets?

- âœ… Shows versatility across industries (retail, grocery, web)
- âœ… Proves models generalize, not just overfit one dataset
- âœ… Maximizes GPU time (train deep learning on all 3)
- âœ… Creates portfolio content: *"Deployed forecasting across 3 domains"*
- âœ… Different challenges = broader skill demonstration

### GPU Time Estimate

| Dataset | GPU Hours | Difficulty |
|---|---|---|
| M5 Walmart Sales | 6-8 hours | â­â­â­ Intermediate |
| Favorita Grocery | 4-6 hours | â­â­â­ Intermediate |
| Wikipedia Traffic | 8-10 hours | â­â­â­â­ Advanced |
| **Total** | **20-25 hours** | Fits Kaggle's 30hr/week |

### Dataset Comparison Table

| Feature | M5 Walmart | Favorita Grocery | Wikipedia Traffic |
|---|---|---|---|
| **Domain** | Retail (USA) | Grocery (Ecuador) | Web Analytics (Global) |
| **Source** | [Kaggle](https://www.kaggle.com/c/m5-forecasting-accuracy) | [Kaggle](https://www.kaggle.com/c/favorita-grocery-sales-forecasting) | [Kaggle](https://www.kaggle.com/c/web-traffic-time-series-forecasting) |
| **Series Count** | 30,490 | 4,100 products | 145,063 pages |
| **Time Span** | 5 years (2011-2016) | 4.5 years (2013-2017) | 2.2 years (2015-2017) |
| **Frequency** | Daily | Daily | Daily |
| **Sparsity** | Moderate | Low | Very High (70% near-zero) |
| **External Features** | SNAP, Events, Prices | Oil prices, Holidays | Language, Platform |
| **Business Impact** | Inventory optimization | Perishables + Economy | Server capacity |
| **Primary Metric** | **WRMSSE** | **SMAPE** | **MASE** |
| **Portfolio Value** | â­â­â­â­â­ Essential | â­â­â­â­ Strong | â­â­â­â­â­ Impressive |

> [!IMPORTANT]
> **Metric selection matters.** MAPE is undefined when `y_true = 0`. M5 and Wikipedia have many zero-value days. Use dataset-specific metrics as shown above.

### Training Plan

```
Week 1-2: M5 Walmart (Foundation)
â”œâ”€â”€ Single store deep dive
â”œâ”€â”€ Full hierarchical model
â””â”€â”€ Goal: Master retail forecasting fundamentals

Week 3-4: Favorita Grocery (Expansion)
â”œâ”€â”€ Apply learnings to new domain
â”œâ”€â”€ Add macroeconomic features (oil prices)
â””â”€â”€ Goal: Prove models generalize internationally

Week 5-6: Wikipedia Traffic (Advanced)
â”œâ”€â”€ Massive scale + extreme sparsity
â”œâ”€â”€ Advanced architectures (TFT, N-BEATS)
â””â”€â”€ Goal: Handle cutting-edge challenges

Week 7: Cross-Dataset Analysis & Portfolio
â”œâ”€â”€ Compare performance across all 3
â”œâ”€â”€ Create unified presentation
â””â”€â”€ "I built a generalizable forecasting framework"
```

---

## Prerequisites

### Technical Skills Required
- Python programming fundamentals (pandas, numpy)
- Basic statistics (mean, variance, distributions)
- Familiarity with matplotlib/seaborn for visualization
- Comfort with Jupyter notebooks

### Tools to Install

```bash
# Core data science stack
pip install pandas numpy matplotlib seaborn scikit-learn

# Time series specific
pip install statsmodels prophet pmdarima

# Machine learning
pip install xgboost lightgbm

# Deep learning
pip install tensorflow keras torch

# Deployment & utilities
pip install fastapi uvicorn plotly ipywidgets tqdm
```

---

## PHASE 1: Dataset Selection & Acquisition

> **Duration**: 2-3 days
> **Goal**: Download and understand all 3 datasets

### Dataset #1: M5 Walmart Sales (MUST HAVE)

**Scale**: 30,490 time series (3,049 products Ã— 10 stores), 1,941 days, 42 features including SNAP benefits, events, prices

**Business Context**: Walmart needs accurate demand forecasts to reduce overstock costs, prevent stockout revenue loss, and optimize workforce scheduling.

**What You'll Learn**:
- Handling promotional periods (Black Friday, holidays)
- Multiple seasonality (weekly shopping + yearly holidays)
- Sparse data (many zero-sale days)
- Hierarchical forecasting (bottom-up vs top-down)
- Feature engineering with external variables

### Dataset #2: CorporaciÃ³n Favorita Grocery Sales

**Scale**: 4,100 products across 54 stores, 1,684 days, 125M+ rows, features include oil prices, holidays, promotions

**Business Context**: Grocery chain in emerging market with high perishable spoilage, economic volatility (oil price dependency), cultural holidays unfamiliar to US-trained models.

**What You'll Learn**:
- Forecasting in emerging markets
- Incorporating macroeconomic indicators (oil prices)
- Handling external shocks (2016 Ecuador earthquake)
- Perishable goods forecasting (asymmetric cost function)

### Dataset #3: Wikipedia Web Traffic

**Scale**: 145,063 time series, 803 days, daily page views across 7 languages

**Business Context**: Content platforms need to predict server load, allocate CDN resources, identify trending topics, and plan infrastructure scaling.

**What You'll Learn**:
- Handling extreme sparsity (70% pages with <5 views/day)
- Detecting and forecasting viral events
- Multi-series forecasting (can't train each series separately)
- Cold start problem (new articles with no history)

### Phase 1 Deliverables
- [ ] All 3 datasets downloaded and loaded into Python
- [ ] Basic data shape understood (rows, columns, date range)
- [ ] Data dictionary created for each dataset
- [ ] Initial questions documented (What am I forecasting? For whom? Why does it matter?)

---

## PHASE 2: Exploratory Data Analysis (EDA)

> **Duration**: 5-7 days
> **Goal**: Deeply understand each dataset's patterns, quirks, and characteristics

### Step 1: Initial Data Inspection (Day 1)

```python
# Load and inspect
df.info()
df.describe()
df.isnull().sum()

# Visualize target distribution
df['target'].hist(bins=50)
df['target'].plot(figsize=(15, 5))
```

### Step 2: Trend Analysis (Day 2)

```python
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

# Decomposition
result = seasonal_decompose(df['target'], model='additive', period=7)
result.plot()

# Stationarity test â€” ALWAYS run this before choosing models
adf_result = adfuller(df['target'])
print(f'ADF Statistic: {adf_result[0]}')
print(f'p-value: {adf_result[1]}')
# p < 0.05 â†’ stationary; p > 0.05 â†’ non-stationary (needs differencing)
```

### Step 3: Seasonality Detection (Days 3-4)

```python
# Weekly seasonality
df.groupby(df.index.dayofweek)['target'].mean().plot(kind='bar', title='Weekly Pattern')

# Monthly seasonality
df.groupby(df.index.month)['target'].mean().plot(kind='bar', title='Monthly Pattern')

# Heatmap for multi-dimensional seasonality
pivot = df.pivot_table(values='target', index=df.index.month, columns=df.index.dayofweek)
sns.heatmap(pivot, cmap='YlOrRd', annot=True)

# ACF/PACF plots â€” critical for ARIMA parameter selection
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
plot_acf(df['target'], lags=60)
plot_pacf(df['target'], lags=60)
```

### Step 4: Anomaly Detection (Day 5)

```python
# IQR method
Q1 = df['target'].quantile(0.25)
Q3 = df['target'].quantile(0.75)
IQR = Q3 - Q1
outliers = df[(df['target'] < Q1 - 1.5*IQR) | (df['target'] > Q3 + 1.5*IQR)]
print(f"Found {len(outliers)} outliers ({len(outliers)/len(df)*100:.1f}%)")

# Rolling Z-score for temporal anomalies
rolling_mean = df['target'].rolling(window=30).mean()
rolling_std  = df['target'].rolling(window=30).std()
z_scores = (df['target'] - rolling_mean) / rolling_std
anomalies = df[z_scores.abs() > 3]
```

**Investigation checklist per anomaly:**
- What caused it? (holiday, promotion, error, earthquake?)
- One-time or recurring?
- Remove, cap, or keep?

### Step 5: Feature Correlation (Day 6)

```python
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')

# Lag correlations
from pandas.plotting import lag_plot
lag_plot(df['target'])
```

### Step 6: Dataset-Specific EDA

| Dataset | Key Things to Investigate |
|---|---|
| **M5** | Zero-sale frequency per product, SNAP effect, holiday spikes, hierarchical patterns |
| **Favorita** | Oil price correlation, earthquake impact (April 2016), perishable vs non-perishable |
| **Wikipedia** | Language-specific patterns, sparsity distribution, viral event detection |

### Phase 2 Deliverables
- [ ] EDA notebook per dataset with clear visualizations
- [ ] Documented findings (trends, seasonality, anomalies)
- [ ] Data quality issues and remediation plan
- [ ] Hypotheses about predictive features
- [ ] Initial modeling approach based on patterns observed

> [!CAUTION]
> **Common Pitfalls**: Rushing EDA to get to modeling; not investigating anomalies; ignoring missing data patterns; failing to check for data leakage from the future.

---

## PHASE 3: Data Preprocessing & Feature Engineering

> **Duration**: 5-7 days
> **Goal**: Transform raw data into model-ready features while preserving temporal integrity

### Step 1: Missing Value Treatment (Days 1-2)

```python
# Decision framework by missing pattern
if missing_pct < 5:
    df['target'] = df['target'].interpolate(method='linear')
elif missing_pct < 20:
    # Seasonal imputation
    df['target'] = df.groupby([df.index.dayofweek])['target'].transform(
        lambda x: x.fillna(x.mean())
    )
else:
    # Consider excluding that time period or series
    print("WARNING: >20% missing â€” investigate before imputing")
```

### Step 2: Outlier Treatment (Day 2)

```python
from scipy import stats

# Z-score method
z_scores = np.abs(stats.zscore(df['target'].dropna()))
outlier_mask = z_scores > 3

# Winsorization â€” cap at 1st/99th percentile
lower_cap = df['target'].quantile(0.01)
upper_cap = df['target'].quantile(0.99)
df['target_capped'] = df['target'].clip(lower=lower_cap, upper=upper_cap)
```

> **Document every outlier handling decision** â€” interviewers will ask.

### Step 3: Time-Based Feature Engineering (Days 3-4)

```python
# === Lag Features ===
for lag in [1, 7, 14, 28, 365]:
    df[f'lag_{lag}'] = df['target'].shift(lag)
df['lag_1_diff'] = df['target'] - df['lag_1']

# === Rolling Window Statistics ===
for window in [7, 14, 28]:
    df[f'rolling_mean_{window}']  = df['target'].rolling(window=window).mean()
    df[f'rolling_std_{window}']   = df['target'].rolling(window=window).std()
    df[f'rolling_min_{window}']   = df['target'].rolling(window=window).min()
    df[f'rolling_max_{window}']   = df['target'].rolling(window=window).max()
df['expanding_mean'] = df['target'].expanding().mean()

# === Date/Time Features ===
df['year']       = df.index.year
df['month']      = df.index.month
df['day']        = df.index.day
df['dayofweek']  = df.index.dayofweek
df['quarter']    = df.index.quarter
df['dayofyear']  = df.index.dayofyear
df['weekofyear'] = df.index.isocalendar().week.astype(int)

# === Cyclical Encoding (critical for ML models) ===
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
df['dow_sin']   = np.sin(2 * np.pi * df['dayofweek'] / 7)
df['dow_cos']   = np.cos(2 * np.pi * df['dayofweek'] / 7)

# === Holiday Features ===
from pandas.tseries.holiday import USFederalHolidayCalendar
cal = USFederalHolidayCalendar()
holidays = cal.holidays(start=df.index.min(), end=df.index.max())
df['is_holiday'] = df.index.isin(holidays).astype(int)
df['days_to_holiday'] = df.index.to_series().apply(
    lambda x: min([abs((x - h).days) for h in holidays])
)
```

### Step 4: Train/Validation/Test Split (Day 5)

> [!CAUTION]
> **NEVER shuffle time series data.** Always split temporally.

```python
# 70 / 15 / 15 temporal split
train_size = int(len(df) * 0.70)
val_size   = int(len(df) * 0.15)

train = df.iloc[:train_size]
val   = df.iloc[train_size:train_size + val_size]
test  = df.iloc[train_size + val_size:]

print(f"Train: {train.index.min()} â†’ {train.index.max()} ({len(train)} rows)")
print(f"Val:   {val.index.min()}   â†’ {val.index.max()} ({len(val)} rows)")
print(f"Test:  {test.index.min()}  â†’ {test.index.max()} ({len(test)} rows)")
```

#### Walk-Forward Cross-Validation (MANDATORY)

```python
from sklearn.model_selection import TimeSeriesSplit
import numpy as np

def walk_forward_evaluate(model_fn, df, n_splits=5, horizon=28):
    """
    Proper time series cross-validation.
    Never shuffles. Never leaks future data.
    Always report mean Â± std across folds.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=horizon)
    scores = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(df)):
        train_fold = df.iloc[train_idx]
        val_fold   = df.iloc[val_idx]

        model = model_fn(train_fold)
        preds = model.predict(val_fold)

        score = np.mean(np.abs((val_fold['target'] - preds) / (val_fold['target'] + 1e-8))) * 100
        scores.append(score)
        print(f"  Fold {fold+1}: MAPE = {score:.2f}%")

    print(f"\n  Mean: {np.mean(scores):.2f}% Â± {np.std(scores):.2f}%")
    return scores
```

### Step 5: Scaling and Transformation (Day 6)

```python
from sklearn.preprocessing import StandardScaler
import pickle

# CRITICAL: Fit ONLY on training data
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train[['target']])  # fit + transform
val_scaled   = scaler.transform(val[['target']])         # transform ONLY
test_scaled  = scaler.transform(test[['target']])        # transform ONLY

# Save scaler â€” required for production inference
pickle.dump(scaler, open('scaler.pkl', 'wb'))

# Inverse transform predictions back to original scale
# predictions_original = scaler.inverse_transform(predictions_scaled)
```

### Phase 3 Deliverables
- [ ] Clean dataset with no missing values
- [ ] Feature engineering notebook with explanations
- [ ] Feature dictionary (what each feature represents)
- [ ] Train/val/test splits saved
- [ ] Scaler saved as `scaler.pkl`
- [ ] Walk-forward validation function ready
- [ ] Data preprocessing pipeline documented

---

## PHASE 4: Model Building & Comparison

> **Duration**: 10-14 days
> **Goal**: Build and compare multiple approaches â€” simple â†’ complex

### Model Building Order
```
1. Baseline models        (Days 1-2)   â† Reality check
2. Classical statistical  (Days 3-5)   â† ARIMA, Exponential Smoothing
3. Modern ML approaches   (Days 6-9)   â† Prophet, XGBoost
4. Deep learning models   (Days 10-14) â† LSTM, Transformer
```

### Step 1: Baseline Models (Days 1-2)

```python
# Naive: predict last observed value
naive_pred = train['target'].iloc[-1]

# Seasonal naive: same day last week
seasonal_naive = train['target'].iloc[-7]

# Moving average
ma_7  = train['target'].rolling(window=7).mean().iloc[-1]
ma_30 = train['target'].rolling(window=30).mean().iloc[-1]

# Day-of-week average
dayofweek_avg = train.groupby(train.index.dayofweek)['target'].mean()
```

### Step 2: ARIMA / SARIMA (Days 3-5)

```python
from pmdarima import auto_arima

model = auto_arima(
    train['target'],
    seasonal=True,
    m=7,  # weekly seasonality
    trace=True,
    error_action='ignore',
    suppress_warnings=True,
    stepwise=True
)
print(model.summary())
forecast = model.predict(n_periods=len(test))
```

**Also implement Exponential Smoothing:**
```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

hw_model = ExponentialSmoothing(
    train['target'],
    seasonal_periods=7,
    trend='add',
    seasonal='add'
)
hw_fitted  = hw_model.fit()
hw_forecast = hw_fitted.forecast(steps=len(test))
```

### Step 3: Prophet (Days 6-7)

```python
from prophet import Prophet

df_prophet = train.reset_index()
df_prophet.columns = ['ds', 'y']

model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    seasonality_mode='multiplicative'
)
model.add_country_holidays(country_name='US')
model.fit(df_prophet)

future   = model.make_future_dataframe(periods=len(test))
forecast = model.predict(future)
```

### Step 4: XGBoost with Uncertainty (Days 8-9)

```python
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor

features = ['lag_1', 'lag_7', 'lag_28', 'rolling_mean_7', 'rolling_std_7',
            'month', 'dayofweek', 'is_holiday', 'month_sin', 'month_cos']

# Main model
model = xgb.XGBRegressor(
    n_estimators=1000, learning_rate=0.01,
    max_depth=5, subsample=0.8, colsample_bytree=0.8,
    early_stopping_rounds=50
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
predictions = model.predict(X_test)

# Feature importance
xgb.plot_importance(model, max_num_features=10)
```

#### Quantile Regression for Uncertainty Bounds

```python
# Train three models: lower bound, median, upper bound
model_lower  = GradientBoostingRegressor(loss='quantile', alpha=0.10)
model_median = GradientBoostingRegressor(loss='quantile', alpha=0.50)
model_upper  = GradientBoostingRegressor(loss='quantile', alpha=0.90)

model_lower.fit(X_train, y_train)
model_median.fit(X_train, y_train)
model_upper.fit(X_train, y_train)

lower  = model_lower.predict(X_test)
median = model_median.predict(X_test)
upper  = model_upper.predict(X_test)

# Coverage check â€” should be ~80%
coverage = np.mean((y_test >= lower) & (y_test <= upper))
print(f"80% Prediction interval coverage: {coverage*100:.1f}%")
```

### Step 5: LSTM (Days 10-12)

```python
import tensorflow as tf
from tensorflow.keras import layers

def create_sequences(data, lookback=30, horizon=7):
    """Multi-step forecasting â€” explicit horizon prevents off-by-one bugs."""
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback : i + lookback + horizon])
    return np.array(X), np.array(y)

X_train, y_train = create_sequences(train_scaled, lookback=30, horizon=7)
X_val, y_val     = create_sequences(val_scaled, lookback=30, horizon=7)

model = tf.keras.Sequential([
    layers.LSTM(50, activation='relu', return_sequences=True, input_shape=(30, 1)),
    layers.Dropout(0.2),
    layers.LSTM(50, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(25, activation='relu'),
    layers.Dense(7)  # multi-step output matches horizon
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10)

history = model.fit(
    X_train, y_train, epochs=100, batch_size=32,
    validation_data=(X_val, y_val), callbacks=[early_stop]
)
```

### Step 6: Hierarchical Forecasting (M5 Specific)

```python
# Bottom-Up Reconciliation
# Step 1: Forecast at the lowest level (product Ã— store)
product_store_forecasts = {}
for product in products:
    for store in stores:
        series = df[(df['item_id'] == product) & (df['store_id'] == store)]['sales']
        product_store_forecasts[(product, store)] = train_and_forecast(series)

# Step 2: Aggregate up the hierarchy
store_forecasts = {}
for store in stores:
    store_forecasts[store] = sum(
        product_store_forecasts[(p, store)] for p in products
    )

state_forecasts = {}
for state in states:
    state_stores = [s for s in stores if s.startswith(state)]
    state_forecasts[state] = sum(store_forecasts[s] for s in state_stores)

# Step 3: Evaluate at each level
for level_name, forecasts in [('ProductÃ—Store', product_store_forecasts),
                               ('Store', store_forecasts),
                               ('State', state_forecasts)]:
    print(f"{level_name} level WRMSSE: {compute_wrmsse(forecasts):.4f}")
```

### Model Selection Decision Tree

```
Start Here â†’ Do you have external features?
  â”œâ”€ No â†’ Use ARIMA/Prophet
  â”‚   â”œâ”€ Multiple strong seasonality? â†’ Prophet
  â”‚   â””â”€ Single seasonality, need statistics â†’ ARIMA
  â””â”€ Yes â†’ How many features?
      â”œâ”€ Few (2-5) â†’ SARIMAX or Prophet with regressors
      â””â”€ Many (10+) â†’ XGBoost
          â””â”€ Very complex patterns + lots of data â†’ Consider LSTM
```

### Phase 4 Deliverables
- [ ] At least 4 different model types implemented per dataset
- [ ] Walk-forward validation scores for each model
- [ ] Uncertainty quantification (confidence intervals) for production models
- [ ] Hierarchical forecasting for M5
- [ ] Saved model artifacts (.pkl or .h5 files)
- [ ] Hyperparameter tuning documented


---

## PHASE 5: Evaluation & Interpretation

> **Duration**: 4-5 days
> **Goal**: Rigorously evaluate models, understand why they succeed or fail

### Dataset-Specific Metrics

> [!IMPORTANT]
> Do NOT use MAPE blindly. Use the right metric for each dataset.

```python
import numpy as np

def smape(y_true, y_pred):
    """Symmetric MAPE â€” handles zeros gracefully."""
    return 100 * np.mean(
        2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)
    )

def mase(y_true, y_pred, y_train, seasonality=7):
    """Mean Absolute Scaled Error â€” best for sparse data."""
    naive_errors = np.abs(np.diff(y_train, n=seasonality))
    scale = np.mean(naive_errors)
    return np.mean(np.abs(y_true - y_pred)) / (scale + 1e-8)

def wrmsse(y_true, y_pred, weights):
    """Weighted RMSSE â€” official M5 competition metric."""
    rmsse = np.sqrt(np.mean((y_true - y_pred)**2, axis=1))
    return np.sum(weights * rmsse)
```

| Dataset | Primary Metric | Why |
|---|---|---|
| M5 Walmart | **WRMSSE** | Official metric; handles zeros |
| Favorita Grocery | **SMAPE** | Perishables have zero-sale days |
| Wikipedia Traffic | **MASE** | 70% near-zero pages; MAPE undefined |

### Also Track Standard Metrics

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae  = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
```

### Comprehensive Model Comparison

```python
results = {
    'Model': [], 'MAE': [], 'RMSE': [],
    'SMAPE': [], 'MASE': [],
    'Training_Time_sec': [], 'Inference_Time_ms': []
}

for model_name, predictions in all_predictions.items():
    results['Model'].append(model_name)
    results['MAE'].append(mean_absolute_error(y_test, predictions))
    results['RMSE'].append(np.sqrt(mean_squared_error(y_test, predictions)))
    results['SMAPE'].append(smape(y_test, predictions))
    results['MASE'].append(mase(y_test, predictions, y_train))

comparison_df = pd.DataFrame(results).sort_values('SMAPE')
print(comparison_df.to_markdown(index=False))
```

### Residual Analysis

```python
residuals = y_test - predictions

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0,0].plot(residuals); axes[0,0].axhline(y=0, color='r', linestyle='--')
axes[0,0].set_title('Residuals Over Time')

axes[0,1].hist(residuals, bins=50)
axes[0,1].set_title('Residual Distribution')

# Error by day of week
error_by_dow = pd.DataFrame({'dow': test.index.dayofweek, 'error': np.abs(residuals)})
error_by_dow.groupby('dow').mean().plot(kind='bar', ax=axes[1,0], title='MAE by Day of Week')

# Error by month
error_by_month = pd.DataFrame({'month': test.index.month, 'error': np.abs(residuals)})
error_by_month.groupby('month').mean().plot(kind='bar', ax=axes[1,1], title='MAE by Month')
plt.tight_layout()
```

### Failure Mode Analysis

```python
worst = pd.DataFrame({
    'date': test.index, 'actual': y_test, 'predicted': predictions,
    'abs_error': np.abs(y_test - predictions),
    'pct_error': np.abs(y_test - predictions) / (y_test + 1e-8) * 100
}).nlargest(20, 'abs_error')

print("Top 20 worst predictions:")
print(worst.to_markdown(index=False))
```

**For each model, document:**
1. Why did it perform well/poorly?
2. Where does it systematically fail? (holidays? weekends? spikes?)
3. Trade-offs between interpretability and accuracy?

### Final Model Selection Matrix

| Model | SMAPE | Training | Inference | Interpretability | Maintenance | Best For |
|---|---|---|---|---|---|---|
| Naive Baseline | 25% | 0 sec | 0 sec | High | None | Benchmark |
| SARIMA | 12% | 5 min | 1 sec | High | Low | Stable patterns |
| Prophet | 10% | 30 sec | <1 sec | High | Low | Multiple seasonality |
| XGBoost | 7% | 2 min | <1 sec | Medium | Medium | External features |
| LSTM | 8% | 45 min | 2 sec | Low | High | Long sequences |

### Phase 5 Deliverables
- [ ] Comprehensive evaluation with dataset-specific metrics
- [ ] Model comparison table and visualizations
- [ ] Residual analysis for top models
- [ ] Failure mode documentation per dataset
- [ ] Final model selection with justification
- [ ] Walk-forward validation results (mean Â± std)

---

## PHASE 6: Business Impact Translation

> **Duration**: 3-4 days
> **Goal**: Convert technical metrics into defensible business value

> [!IMPORTANT]
> **Rule**: Never claim a dollar figure you can't derive from first principles in 60 seconds. Show your math.

### Transparent ROI Calculation

```python
# === M5 Walmart: Show Your Assumptions ===
assumptions = {
    'annual_inventory_value':    10_000_000,   # $10M inventory per store
    'holding_cost_rate':              0.25,    # 25% of inventory value/year (industry std)
    'baseline_mape':                  0.15,    # 15% current error
    'improved_mape':                  0.08,    # 8% your model
    'overstock_reduction':            0.12,    # 12% reduction (conservative)
    'stockout_revenue_at_risk':  1_000_000,    # $1M revenue at risk
    'stockout_margin':                0.30,    # 30% gross margin
    'stockout_reduction':             0.20,    # 20% fewer stockouts
}

holding_savings = (assumptions['annual_inventory_value'] *
                   assumptions['holding_cost_rate'] *
                   assumptions['overstock_reduction'])
# = $10M Ã— 0.25 Ã— 0.12 = $300,000

stockout_recovery = (assumptions['stockout_revenue_at_risk'] *
                     assumptions['stockout_margin'] *
                     assumptions['stockout_reduction'])
# = $1M Ã— 0.30 Ã— 0.20 = $60,000

total_benefit = holding_savings + stockout_recovery  # = $360,000
development_cost = 15_000
payback_months = development_cost / (total_benefit / 12)

print(f"Holding cost savings:  ${holding_savings:>10,.0f}")
print(f"Stockout recovery:     ${stockout_recovery:>10,.0f}")
print(f"Total annual benefit:  ${total_benefit:>10,.0f}")
print(f"Payback period:        {payback_months:.1f} months")
```

### Business Impact Per Dataset

| Dataset | Key Metric | Conservative | Derivation |
|---|---|---|---|
| **M5 Walmart** | Inventory cost reduction | $360K/year | Overstock + stockout savings |
| **Favorita** | Perishable waste reduction | $180K/year | Better demand matching |
| **Wikipedia** | Cloud cost savings | $200K/year | 25% less over-provisioning |

### Scenario Analysis

| Scenario | MAPE Improvement | Annual Benefit | Confidence |
|---|---|---|---|
| **Conservative** | 30% | $180K | 90% |
| **Expected** | 47% | $360K | 60% |
| **Optimistic** | 60% | $520K | 30% |

### Stakeholder Visualization

```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.bar(['Current\nProcess', 'Your\nModel'], [15, 8],
        color=['#d62728', '#2ca02c'], width=0.5)
ax1.set_ylabel('MAPE (%)'); ax1.set_title('Forecast Accuracy Improvement')

ax2.bar(['Holding\nSavings', 'Stockout\nRecovery'], [300, 60],
        color='#2ca02c', width=0.5)
ax2.set_ylabel('Annual Savings ($K)'); ax2.set_title('Business Impact')
plt.tight_layout()
```

### Phase 6 Deliverables
- [ ] ROI calculation with transparent assumptions
- [ ] Business impact summary per dataset
- [ ] Scenario analysis (conservative / expected / optimistic)
- [ ] Stakeholder-ready visualizations

---

## PHASE 7: Production Deployment Considerations

> **Duration**: 5-7 days
> **Goal**: Design a production-ready system that maintains performance

### Step 1: Retraining Strategy

| Frequency | When to Use | Cost |
|---|---|---|
| Daily | E-commerce, fast-moving goods | High |
| Weekly | Most retail, standard forecasting | Medium |
| Monthly | Slow-changing patterns | Low |
| On-demand | When drift detected | Efficient |

```python
def retrain_model():
    """Weekly retraining pipeline."""
    new_data = fetch_latest_data(days_back=730)  # 2-year rolling window

    if not validate_data_quality(new_data):
        send_alert("Data quality issues"); return

    model = train_model(new_data)
    val_score = validate_model(model, window=30)
    current = load_current_model_performance()

    if val_score < current * 1.10:  # Allow 10% degradation
        save_model(model, version=datetime.now().strftime("%Y%m%d"))
        update_production_model(model)
    else:
        send_alert(f"New model worse: {val_score} vs {current}")
```

### Step 2: Drift Detection & Monitoring

```python
from scipy.stats import ks_2samp

def detect_data_drift(new_data, reference_data, feature):
    """Kolmogorov-Smirnov test for distribution change."""
    stat, p_value = ks_2samp(reference_data[feature], new_data[feature])
    return p_value < 0.05, stat  # True = drift detected

def monitor_accuracy():
    """Track rolling forecast accuracy."""
    recent = load_predictions(days=7)
    actuals = load_actuals(days=7)
    rolling_score = smape(actuals, recent)

    if rolling_score > baseline * 1.25:
        send_alert(f"CRITICAL: SMAPE at {rolling_score:.1f}%")
```

### Step 3: Alert Thresholds

| Level | Threshold | Action |
|---|---|---|
| ðŸ”´ Critical | MAPE > 20% for 3 days | Immediate investigation, consider rollback |
| ðŸŸ¡ Warning | MAPE > 15% for 5 days | Review model performance |
| ðŸ”µ Info | MAPE > 12% for 7 days | Monitor trend |

### Step 4: API Deployment

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle

app = FastAPI(title="Demand Forecasting API")

@app.on_event("startup")
async def load():
    global model, scaler
    model  = pickle.load(open('production_model.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))

class ForecastRequest(BaseModel):
    product_id: str
    store_id: str
    forecast_horizon: int = 7
    include_confidence: bool = True

@app.post("/forecast")
async def forecast(req: ForecastRequest):
    if req.forecast_horizon > 30:
        raise HTTPException(400, "Max 30 days")
    features = prepare_features(req.product_id, req.store_id)
    preds = model.predict(features)
    return {"forecasts": preds.tolist(), "version": get_model_version()}

@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None,
            "current_mape": get_current_mape()}
```

### Step 5: Model Versioning & Rollback

```python
class ModelRegistry:
    def __init__(self, path='./model_registry'):
        self.path = Path(path); self.path.mkdir(exist_ok=True)

    def save(self, model, version, metadata):
        v = self.path / version; v.mkdir(exist_ok=True)
        pickle.dump(model, open(v / 'model.pkl', 'wb'))
        json.dump(metadata, open(v / 'metadata.json', 'w'), indent=2)

    def rollback(self, version):
        model = pickle.load(open(self.path / version / 'model.pkl', 'rb'))
        prod = self.path / 'production'
        if prod.exists(): prod.unlink()
        prod.symlink_to(self.path / version)
        return model
```

### Phase 7 Deliverables
- [ ] Retraining automation script
- [ ] Drift detection and monitoring
- [ ] Alert thresholds defined
- [ ] API deployed with health checks
- [ ] Model versioning with rollback
- [ ] Production documentation

---

## Timeline Overview

| Phase | Duration | Cumulative |
|---|---|---|
| 1. Dataset Selection | 2-3 days | 3 days |
| 2. EDA | 5-7 days | 10 days |
| 3. Preprocessing | 5-7 days | 17 days |
| 4. Model Building | 10-14 days | 31 days |
| 5. Evaluation | 4-5 days | 36 days |
| 6. Business Impact | 3-4 days | 40 days |
| 7. Production | 5-7 days | 47 days |
| **Total** | **6-7 weeks part-time** | **3-4 weeks full-time** |

---

## Common Pitfalls & Solutions

### Data Pitfalls
| Pitfall | Solution |
|---|---|
| Data leakage (using future info) | Strict temporal splits; walk-forward validation |
| Using MAPE on sparse data | SMAPE (Favorita), MASE (Wikipedia), WRMSSE (M5) |
| Fitting scaler on full dataset | `fit_transform` on train ONLY; save `scaler.pkl` |
| Shuffling time series data | NEVER shuffle; always split temporally |

### Modeling Pitfalls
| Pitfall | Solution |
|---|---|
| Jumping to deep learning first | Start with baselines and classical methods |
| Single train/test evaluation | Walk-forward CV; report mean Â± std |
| No uncertainty quantification | Quantile regression for XGBoost; Prophet built-in |
| LSTM sequence off-by-one | Use explicit `horizon` parameter in `create_sequences()` |

### Business Pitfalls
| Pitfall | Solution |
|---|---|
| Undefended dollar claims | Show assumptions and math transparently |
| Technical jargon for stakeholders | Translate to cost savings, efficiency gains |

### Production Pitfalls
| Pitfall | Solution |
|---|---|
| No monitoring | Implement from day 1; track drift |
| No rollback plan | Version all models with metadata |
| Scaler not saved | Save `scaler.pkl` alongside `model.pkl` |

---

## Success Checklist

### Technical Competence
- [ ] Load and clean 3 different time series datasets
- [ ] Identify trends, seasonality, and anomalies through EDA
- [ ] Engineer informative time-based features
- [ ] Implement 4+ model types with walk-forward validation
- [ ] Use dataset-appropriate metrics (WRMSSE, SMAPE, MASE)
- [ ] Provide uncertainty quantification (confidence intervals)
- [ ] Implement hierarchical forecasting for M5

### Business Acumen
- [ ] Translate metrics to defensible dollar values
- [ ] Calculate ROI with transparent assumptions
- [ ] Create stakeholder-ready presentations
- [ ] Provide scenario analysis

### Production Readiness
- [ ] Design retraining strategy with drift detection
- [ ] Deploy model via API with health checks
- [ ] Version models with rollback capability
- [ ] Save and manage preprocessing artifacts

### Portfolio Quality
- [ ] GitHub repo with clean, documented code
- [ ] README that tells a compelling story
- [ ] Kaggle notebooks with clear narrative per dataset
- [ ] Cross-dataset comparison showing generalization
- [ ] Business impact section with defensible numbers

---

## Resources

### Essential Libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
pip install statsmodels prophet pmdarima
pip install xgboost lightgbm
pip install tensorflow torch
pip install fastapi uvicorn plotly
```

### Key References
- [Forecasting: Principles and Practice](https://otexts.com/fpp3/) â€” Free online textbook
- [Prophet Documentation](https://facebook.github.io/prophet/)
- [Kaggle Time Series Course](https://www.kaggle.com/learn/time-series) â€” Free
- [M5 Competition](https://www.kaggle.com/c/m5-forecasting-accuracy)
- [Favorita Competition](https://www.kaggle.com/c/favorita-grocery-sales-forecasting)
- [Web Traffic Competition](https://www.kaggle.com/c/web-traffic-time-series-forecasting)

---

> **Now go build something amazing. The best way to learn forecasting is to forecast.** ðŸš€
