import pandas as pd
import numpy as np

# Simulate Prophet future dates (which is a pd.Series with index e.g. 36..41)
future_dates = pd.Series(pd.date_range(start='2025-01-31', periods=6, freq='ME'), index=[36, 37, 38, 39, 40, 41])

# Simulate Prophet forecasts, which might be a pandas Series or list.
# Wait, let's see what happens if yhat is a pd.Series:
# fcst['yhat'].iloc[-periods:] is a pd.Series with index 36..41.
# BUT wait! If it's converted to list, it is a list. What if it is NOT converted to list?
# Or what if it's a pd.Series with index 36..41? Let's check what happens in both cases.

# Case A: dates has index 36..41, forecast is a pd.Series with index 36..41 (aligned)
# Case B: dates has index 36..41, forecast is a pd.Series with index 0..5 (misaligned)
# Case C: dates is a pd.DatetimeIndex (index 0..5), forecast is a pd.Series with index 36..41 (misaligned)
# Let's check Case C! If we fit a model on ts_data (which has 36 rows, index 0..35),
# then ts_data['date'] has index 0..35.
# For Exponential Smoothing or SARIMA, values is ts_data['value'].values (numpy array, no index).
# But wait! For Prophet, is ts_data index preserved?
# Let's check Prophet's forecast Series indices.

print("--- Testing Case C: DatetimeIndex (0..5) vs Series with index (36..41) ---")
dates = pd.date_range(start='2025-01-31', periods=6, freq='ME') # DatetimeIndex, index is 0..5 (implicit)
forecast_series = pd.Series([200000.0]*6, index=[36, 37, 38, 39, 40, 41])
lower_series = pd.Series([140000.0]*6, index=[36, 37, 38, 39, 40, 41])
upper_series = pd.Series([260000.0]*6, index=[36, 37, 38, 39, 40, 41])

df = pd.DataFrame({
    'Date': dates,
    'Forecast': forecast_series,
    'Lower_CI': lower_series,
    'Upper_CI': upper_series
})
print("Resulting DataFrame:")
print(df)

# Let's see what happens when we plot with Plotly:
# If Date column has some NaNs or Forecast column has NaNs.
