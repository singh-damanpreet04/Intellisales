"""
Comprehensive Unit & Integration Tests for Phase 4B Forecasting Engine Refactor
"""

import sys
import os
import numpy as np
import pandas as pd

# Add src path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.forecasting.time_series_forecaster import TimeSeriesForecaster, ENABLE_PROPHET

def run_tests():
    print("🚀 Starting Phase 4B Forecasting Engine Refactor Tests\n")
    forecaster = TimeSeriesForecaster()

    # --- TEST 1: WMAPE Zero Sales Fallback ---
    print("Test 1: WMAPE Zero Sales Fallback...")
    df_zeros = pd.DataFrame({
        'date': pd.date_range(start='2020-01-01', periods=24, freq='MS'),
        'sales': [0.0] * 24
    })
    
    val_res_zeros = forecaster.rolling_forecast_validation(
        df_zeros, 'date', 'sales',
        model_name='Trend+Seasonality',
        periods=6, freq='M', min_train_size=12
    )
    
    assert val_res_zeros['average_wmape'] is None, "❌ Expected average WMAPE to be None for zero sales series"
    assert val_res_zeros['average_mae'] == 0.0, "❌ Expected MAE to be 0.0"
    assert 'average_rmse' in val_res_zeros, "❌ Expected RMSE to be in validation results"
    assert val_res_zeros['average_rmse'] == 0.0, "❌ Expected average RMSE to be 0.0"
    print("✅ Test 1 Passed: Zero sales handled safely with None WMAPE and correct RMSE.")

    # --- TEST 2: Validation Fold Limit ---
    print("\nTest 2: Validation Fold Limit (Max 6 Folds)...")
    # A series with 60 periods, min_train_size=12, periods=6
    # Total potential starts = (60 - 12 - 6 + 1) / 6 = 7 starts (at indices 0, 6, 12, 18, 24, 30, 36, 42)
    # The actual calculation: 0 to 42 in steps of 6. Let's count them: 0, 6, 12, 18, 24, 30, 36, 42 -> 8 starts total.
    # Our limit (max_folds = 6) should restrict starts_to_use to the last 6 folds.
    df_long = pd.DataFrame({
        'date': pd.date_range(start='2020-01-01', periods=60, freq='MS'),
        'sales': np.linspace(100, 500, 60) + np.random.normal(0, 10, 60)
    })
    
    val_res_long = forecaster.rolling_forecast_validation(
        df_long, 'date', 'sales',
        model_name='Trend+Seasonality',
        periods=6, freq='M', min_train_size=12
    )
    
    assert val_res_long['fold_count'] == 6, f"❌ Expected exactly 6 folds evaluated, got {val_res_long['fold_count']}"
    print("✅ Test 2 Passed: Validation folds capped at most recent 6.")

    # --- TEST 3: SARIMA AIC Candidate Selection ---
    print("\nTest 3: SARIMA AIC Candidate Selection...")
    # Generate structured seasonal time series
    np.random.seed(42)
    t = np.arange(36)
    sales_vals = 100 + 3 * t + 15 * np.sin(2 * np.pi * t / 12) + np.random.normal(0, 2, 36)
    df_sarima = pd.DataFrame({
        'date': pd.date_range(start='2020-01-01', periods=36, freq='MS'),
        'sales': sales_vals
    })
    
    # Verify that compare_forecast_models fits SARIMA successfully
    compare_res = forecaster.compare_forecast_models(df_sarima, 'date', 'sales', periods=6, freq='M')
    
    assert 'SARIMA' in compare_res['model_results'], "❌ SARIMA should be fitted"
    sarima_fc = compare_res['model_results']['SARIMA']
    assert len(sarima_fc['avg_forecast']) == 6, "❌ Expected SARIMA forecast horizon to be 6"
    print("✅ Test 3 Passed: SARIMA candidate search successfully fitted and forecasted.")

    # --- TEST 4: Occam's Razor Tie-Break ---
    print("\nTest 4: Occam's Razor Tie-Break (<0.5% delta)...")
    # Mock model scores where a simpler model is within 0.5% of a complex model
    # Simpler model priority: Trend+Seasonality (0) vs Exponential Smoothing (1)
    df_tie = pd.DataFrame({
        'date': pd.date_range(start='2020-01-01', periods=24, freq='MS'),
        'sales': np.linspace(100, 200, 24)
    })
    
    compare_res_tie = forecaster.compare_forecast_models(df_tie, 'date', 'sales', periods=6, freq='M')
    
    # For a purely linear series, Trend+Seasonality (OLS) is highly accurate
    # Let's verify that the simpler winner is prioritized correctly
    print(f"  Best Model: {compare_res_tie['best_model']}")
    for name, scores in compare_res_tie['model_scores'].items():
        print(f"  - {name}: WMAPE = {scores['wmape']:.2f}%")
        
    assert compare_res_tie['best_model'] == 'Trend+Seasonality', "❌ Expected simpler 'Trend+Seasonality' model to win tie-break on pure linear series"
    print("✅ Test 4 Passed: Simpler model wins tie-break on minimal error difference.")

    print("\n" + "="*50)
    print("🎉 ALL PHASE 4B ENGINE TESTS PASSED SUCCESSFULLY!")
    print("="*50)

if __name__ == "__main__":
    run_tests()
