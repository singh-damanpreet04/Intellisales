import sys
import os
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.forecasting.time_series_forecaster import TimeSeriesForecaster

def inspect():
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
        
    for model_name, active_forecast in compare_res['model_results'].items():
        print(f"\n--- Checking Model: {model_name} ---")
        
        dates_raw = active_forecast.get('dates', [])
        forecast_raw = active_forecast.get('avg_forecast', [])
        lower_raw = active_forecast.get('confidence_intervals', ([], []))[1]
        upper_raw = active_forecast.get('confidence_intervals', ([], []))[0]
        
        print("Types - Date:", type(dates_raw), "Forecast:", type(forecast_raw), "Lower:", type(lower_raw), "Upper:", type(upper_raw))
        if hasattr(dates_raw, 'index') and not isinstance(dates_raw, list):
            print("Date index:", dates_raw.index.tolist())
            
        forecast_df = pd.DataFrame({
            'Date': dates_raw,
            'Forecast': forecast_raw,
            'Lower_CI': lower_raw,
            'Upper_CI': upper_raw
        })
        
        print("forecast_df types:\n", forecast_df.dtypes)
        print("forecast_df:\n", forecast_df)

if __name__ == "__main__":
    inspect()
