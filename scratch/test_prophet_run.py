import sys
import os
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.forecasting.time_series_forecaster import TimeSeriesForecaster
import src.forecasting.time_series_forecaster as tsf

def run():
    # Enable Prophet explicitly for testing
    tsf.ENABLE_PROPHET = True
    
    filepath = 'indian_ecommerce_pricing_revenue_growth_36_months.csv'
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
        
    df = pd.read_csv(filepath)
    
    date_col = 'order_date'
    target_col = 'revenue'
    
    forecaster = TimeSeriesForecaster()
    ts_data = forecaster.prepare_time_series(df, date_col, target_col, freq='M')
    print("Preparing Prophet forecast...")
    
    # Run Prophet forecast
    prophet_res = forecaster._forecast_prophet(ts_data, periods=6, freq='M')
    
    print("\n--- Prophet Results ---")
    print("Dates type:", type(prophet_res.get('dates')))
    print("Dates index:", prophet_res.get('dates').index.tolist())
    print("Dates values:", prophet_res.get('dates').tolist())
    print("Forecast type:", type(prophet_res.get('avg_forecast')))
    print("Forecast values:", prophet_res.get('avg_forecast'))
    print("Lower CI:", prophet_res.get('confidence_intervals')[1])
    print("Upper CI:", prophet_res.get('confidence_intervals')[0])
    
    # Construct DataFrame like in app.py
    forecast_df = pd.DataFrame({
        'Date': prophet_res.get('dates', []),
        'Forecast': prophet_res.get('avg_forecast', []),
        'Lower_CI': prophet_res.get('confidence_intervals', ([], []))[1],
        'Upper_CI': prophet_res.get('confidence_intervals', ([], []))[0]
    })
    
    print("\nforecast_df:")
    print(forecast_df)

if __name__ == "__main__":
    run()
