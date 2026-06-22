import pandas as pd
import numpy as np
import plotly.graph_objects as go

# Simulating Prophet model result keys:
# dates is a pd.Series with index 36..41
future_dates = pd.Series(pd.date_range(start='2025-01-31', periods=6, freq='ME'), index=[36, 37, 38, 39, 40, 41])
avg_forecast = [200000.0, 210000.0, 205000.0, 215000.0, 220000.0, 225000.0]
lower = [140000.0, 150000.0, 145000.0, 155000.0, 160000.0, 165000.0]
upper = [260000.0, 270000.0, 265000.0, 275000.0, 280000.0, 285000.0]

# Construct forecast_df:
forecast_df = pd.DataFrame({
    'Date': future_dates,
    'Forecast': avg_forecast,
    'Lower_CI': lower,
    'Upper_CI': upper
})

print("forecast_df index:", forecast_df.index.tolist())
print(forecast_df)

# Let's see if the values in forecast_df['Forecast'] are correct
print("\nForecast values in df:", forecast_df['Forecast'].tolist())
