import pandas as pd
import numpy as np
import sys
sys.path.insert(0, '.')
from src.forecasting.time_series_forecaster import TimeSeriesForecaster

df = pd.read_csv('indian_ecommerce_pricing_revenue_growth_36_months.csv')
f = TimeSeriesForecaster()
res = f.compare_forecast_models(df, 'order_date', 'revenue', periods=6)
if 'error' in res:
    print('Error:', res['error'])
else:
    print("Best model:", res['best_model'])
    for model, fc in res['model_results'].items():
        avg = fc.get('avg_forecast', [])
        ci = fc.get('confidence_intervals', ([], []))
        dates = fc.get('dates', [])
        
        # Simulate forecast_df construction (exactly as in app.py)
        fdf = pd.DataFrame({
            'Date': dates,
            'Forecast': avg,
            'Lower_CI': ci[1],
            'Upper_CI': ci[0],
        })
        
        print(f"\nModel: {model}")
        print(f"  avg_forecast type={type(avg).__name__}, len={len(avg)}")
        print(f"  dates type={type(dates).__name__}")
        print(f"  CI type={type(ci).__name__}")
        
        # Key check: what are the actual Forecast column values?
        fc_vals = fdf['Forecast'].tolist()
        ci_vals = fdf['Upper_CI'].tolist()
        lci_vals = fdf['Lower_CI'].tolist()
        
        print(f"  forecast_df['Forecast']: {[round(v, 2) if not pd.isna(v) else 'NaN' for v in fc_vals]}")
        print(f"  forecast_df['Upper_CI']: {[round(v, 2) if not pd.isna(v) else 'NaN' for v in ci_vals]}")
        print(f"  forecast_df['Lower_CI']: {[round(v, 2) if not pd.isna(v) else 'NaN' for v in lci_vals]}")
        
        # Check sanity condition
        ci_mid = fdf['Upper_CI'] + fdf['Lower_CI']
        fc_abs_mean = fdf['Forecast'].abs().mean()
        ci_abs_mean = (ci_mid / 2).abs().mean()
        print(f"  fc_abs_mean={fc_abs_mean:.2f}, ci_abs_mean={ci_abs_mean:.2f}, sanity triggered={ci_abs_mean > 0 and fc_abs_mean < 0.001 * ci_abs_mean}")
        
        print(f"  NaN in Forecast: {fdf['Forecast'].isna().any()}")
        print(f"  fdf shape: {fdf.shape}")
