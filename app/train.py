import pandas as pd
import numpy as np
import holidays
import joblib

from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet

print("Loading dataset...")

# =====================================
# LOAD DATASET
# =====================================

df = pd.read_excel("data/sales_data.xlsx")

print(df.head())

# =====================================
# CONVERT DATE
# =====================================

df['Date'] = pd.to_datetime(df['Date'])

# =====================================
# HANDLE MISSING VALUES
# =====================================

df['Total'] = df['Total'].ffill()

# =====================================
# SORT DATA
# =====================================

df = df.sort_values(by='Date')

# =====================================
# HANDLE MISSING DATES
# =====================================

all_states = []

for state in df['State'].unique():

    temp = df[df['State'] == state]

    temp = temp.set_index('Date')

    temp = temp.asfreq('W')

    temp['State'] = state

    temp['Total'] = temp['Total'].ffill()

    temp['Category'] = temp['Category'].ffill()

    all_states.append(temp)

df = pd.concat(all_states).reset_index()

print("Missing dates handled")

# =====================================
# FEATURE ENGINEERING
# =====================================

print("Creating features...")

# Lag features
df['lag_1'] = df['Total'].shift(1)
df['lag_7'] = df['Total'].shift(7)
df['lag_30'] = df['Total'].shift(30)

# Rolling features
df['rolling_mean_7'] = df['Total'].rolling(7).mean()
df['rolling_std_7'] = df['Total'].rolling(7).std()

# Date features
df['month'] = df['Date'].dt.month
df['dayofweek'] = df['Date'].dt.dayofweek

# Holiday feature
india_holidays = holidays.India()

df['holiday'] = df['Date'].isin(india_holidays).astype(int)

# Remove empty rows
df = df.dropna()

print("Features created")

# =====================================
# SAVE PROCESSED DATA
# =====================================

df.to_csv("results/processed_data.csv", index=False)

print("Processed data saved")

# =====================================
# TRAIN TEST SPLIT
# =====================================

train_size = int(len(df) * 0.8)

train = df[:train_size]
valid = df[train_size:]

print("Train test split completed")

# =====================================
# MODEL 1 — ARIMA
# =====================================

print("Training ARIMA...")

arima_model = ARIMA(train['Total'], order=(1,1,1))

arima_fit = arima_model.fit()

arima_preds = arima_fit.forecast(steps=len(valid))

arima_mae = mean_absolute_error(valid['Total'], arima_preds)

print("ARIMA MAE:", arima_mae)

# =====================================
# MODEL 2 — PROPHET
# =====================================

print("Training Prophet...")

prophet_train = train[['Date', 'Total']]

prophet_train.columns = ['ds', 'y']

prophet_model = Prophet()

prophet_model.fit(prophet_train)

future = prophet_model.make_future_dataframe(
    periods=len(valid),
    freq='W'
)

forecast = prophet_model.predict(future)

prophet_preds = forecast['yhat'][-len(valid):].values

prophet_mae = mean_absolute_error(
    valid['Total'],
    prophet_preds
)

print("Prophet MAE:", prophet_mae)

# =====================================
# MODEL 3 — XGBOOST
# =====================================

print("Training XGBoost...")

features = [
    'lag_1',
    'lag_7',
    'lag_30',
    'rolling_mean_7',
    'rolling_std_7',
    'month',
    'dayofweek',
    'holiday'
]

X_train = train[features]
y_train = train['Total']

X_valid = valid[features]
y_valid = valid['Total']

xgb_model = XGBRegressor()

xgb_model.fit(X_train, y_train)

xgb_preds = xgb_model.predict(X_valid)

xgb_mae = mean_absolute_error(
    y_valid,
    xgb_preds
)

print("XGBoost MAE:", xgb_mae)

# =====================================
# MODEL COMPARISON
# =====================================

results = {
    'ARIMA': arima_mae,
    'Prophet': prophet_mae,
    'XGBoost': xgb_mae
}

results_df = pd.DataFrame(
    list(results.items()),
    columns=['Model', 'MAE']
)

print(results_df)

# Save comparison
results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

# =====================================
# BEST MODEL
# =====================================

best_model = min(results, key=results.get)

print("Best Model:", best_model)

# =====================================
# SAVE BEST MODEL
# =====================================

if best_model == 'ARIMA':
    joblib.dump(arima_fit, 'models/best_model.pkl')

elif best_model == 'Prophet':
    joblib.dump(prophet_model, 'models/best_model.pkl')

else:
    joblib.dump(xgb_model, 'models/best_model.pkl')

print("Best model saved")

print("PROJECT COMPLETED SUCCESSFULLY")