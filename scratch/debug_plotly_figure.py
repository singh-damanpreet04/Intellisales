import sys
import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.forecasting.time_series_forecaster import TimeSeriesForecaster

def debug_plot():
    filepath = 'indian_ecommerce_pricing_revenue_growth_36_months.csv'
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
        
    df = pd.read_csv(filepath)
    date_col = 'order_date'
    target_col = 'revenue'
    
    forecaster = TimeSeriesForecaster()
    compare_res = forecaster.compare_forecast_models(df, date_col, target_col, periods=6)
    
    if 'error' in compare_res:
        print("Error:", compare_res['error'])
        return
        
    best_model_name = compare_res['best_model']
    print(f"Best model: {best_model_name}")
    active_forecast = compare_res['model_results'][best_model_name]
    
    forecast_df = pd.DataFrame({
        'Date': active_forecast.get('dates', []),
        'Forecast': active_forecast.get('avg_forecast', []),
        'Lower_CI': active_forecast.get('confidence_intervals', ([], []))[1],
        'Upper_CI': active_forecast.get('confidence_intervals', ([], []))[0]
    })
    
    print("\n--- forecast_df contents ---")
    print(forecast_df)
    
    fig = go.Figure()
    
    # 1. Historical trace
    hist_dates = active_forecast.get('historical_dates', [])
    hist_values = active_forecast.get('historical_values', [])
    hist_dates_clean = [pd.to_datetime(d) for d in hist_dates]
    fig.add_trace(go.Scatter(
         x=hist_dates_clean,
         y=hist_values,
         name='Historical'
    ))
    
    # 2. Forecast trace
    fig.add_trace(go.Scatter(
        x=forecast_df['Date'],
        y=forecast_df['Forecast'],
        name='Forecast'
    ))
    
    # 3. Confidence Interval trace
    fig.add_trace(go.Scatter(
        x=forecast_df['Date'].tolist() + forecast_df['Date'].tolist()[::-1],
        y=forecast_df['Upper_CI'].tolist() + forecast_df['Lower_CI'].tolist()[::-1],
        name='CI'
    ))
    
    print("\n--- Figure Traces ---")
    for i, trace in enumerate(fig.data):
        print(f"Trace {i} ({trace.name}):")
        print("  x length:", len(trace.x))
        print("  y length:", len(trace.y))
        print("  x (first 3):", list(trace.x)[:3])
        print("  y (first 3):", list(trace.y)[:3])

if __name__ == "__main__":
    debug_plot()
