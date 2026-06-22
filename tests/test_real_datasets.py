"""
End-to-end test on REAL datasets in Test Dataset folder
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from src.data_processing.data_detector import DataTypeDetector
from src.data_processing.data_preprocessor import DataPreprocessor
from src.eda.automated_eda import AutomatedEDA
from src.models.ensemble_trainer import EnsembleModelTrainer
from src.forecasting.time_series_forecaster import TimeSeriesForecaster
from src.nlg.report_generator import NLGReportGenerator

def test_dataset(filepath, name):
    """Test a single dataset"""
    print(f"\n{'='*70}")
    print(f"📁 Testing: {name}")
    print(f"{'='*70}")

    df = pd.read_csv(filepath)
    print(f"✓ Loaded {len(df):,} rows x {len(df.columns)} columns")
    print(f"  Columns: {list(df.columns)}")

    # Detect
    detector = DataTypeDetector()
    dtype = detector.detect_dataset_type(df)
    schema = detector.analyze_schema(df)
    print(f"✓ Dataset type: {dtype}")
    print(f"  Date columns detected: {schema['column_mappings'].get('datetime_columns', [])}")
    print(f"  Sales columns detected: {schema['column_mappings'].get('sales_columns', [])}")

    # Preprocess
    preprocessor = DataPreprocessor()
    processed_df, metadata = preprocessor.preprocess_dataset(df, dtype)
    target_col = metadata.get('target_column', None)
    print(f"✓ Target column: {target_col}")
    print(f"  Processed shape: {processed_df.shape}")
    if target_col and target_col in processed_df.columns:
        print(f"  Target stats: min={processed_df[target_col].min():.2f}, max={processed_df[target_col].max():.2f}, mean={processed_df[target_col].mean():.2f}")

    # EDA
    eda = AutomatedEDA()
    eda_results = eda.perform_complete_eda(processed_df, target_col)
    ts = eda_results.get('time_series_analysis', {})
    if ts:
        print(f"✓ Time Series Analysis:")
        print(f"  Trend direction: {ts.get('trend_direction', 'N/A')}")
        print(f"  Recent growth: {ts.get('recent_growth_percent', 0):.1f}%")
        print(f"  Peak month: {ts.get('peak_month', 'N/A')}")
        print(f"  Low month: {ts.get('low_month', 'N/A')}")
        print(f"  Peak quarter: {ts.get('peak_quarter', 'N/A')}")
        print(f"  Low quarter: {ts.get('low_quarter', 'N/A')}")
    else:
        print(f"⚠ No time series analysis (no date column or no sales column)")

    # Models
    model_results = {}
    feature_importance = {}
    if target_col and target_col in processed_df.columns:
        trainer = EnsembleModelTrainer()
        model_results = trainer.train_all_models(processed_df, target_col)
        if model_results:
            best_name, _ = trainer.get_best_model()
            print(f"✓ Best model: {best_name} (R2={model_results[best_name]['test_r2']:.4f})")
            model_summary = ', '.join([f"{k}({v['test_r2']:.3f})" for k,v in model_results.items()])
            print(f"  All models: {model_summary}")
            feature_importance = trainer.get_feature_importance()

    # Forecasting
    forecast_results = {}
    trend_data = {}
    date_cols = [c for c in processed_df.columns if processed_df[c].dtype == 'datetime64[ns]' or 'date' in c.lower()]
    if date_cols and target_col and target_col in processed_df.columns:
        forecaster = TimeSeriesForecaster()
        trend_data = forecaster.analyze_trends(processed_df, date_cols[0], target_col)
        forecast_results = forecaster.simple_forecast(processed_df, date_cols[0], target_col, periods=6)
        print(f"✓ Forecast direction: {forecast_results.get('trend_direction', 'N/A')}")
        print(f"  Recent trend: {trend_data.get('trend_direction', 'N/A')}")
    else:
        print(f"⚠ No forecasting (no date column)")

    # NLG Report
    nlg = NLGReportGenerator()
    report = nlg.generate_full_report(processed_df, eda_results, model_results, forecast_results, feature_importance, trend_data=trend_data or None)

    # Show first few recommendation lines
    rec_start = report.find('💡 Recommendations:')
    if rec_start > 0:
        rec_section = report[rec_start:rec_start+800]
        print(f"✓ Recommendations snippet:")
        for line in rec_section.split('\n')[:6]:
            print(f"    {line}")

    print(f"\n✅ {name} PASSED")
    return True

if __name__ == "__main__":
    datasets = [
        ("Test Dataset/apple_global_sales_dataset.csv", "Apple Global Sales"),
        ("Test Dataset/DMart_sample_data.csv", "DMart Sales"),
        ("Test Dataset/store_sales.csv", "Store Sales (Seasonal)"),
    ]

    for filepath, name in datasets:
        try:
            test_dataset(filepath, name)
        except Exception as e:
            print(f"\n❌ {name} FAILED: {str(e)}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*70}")
    print("ALL REAL DATASET TESTS COMPLETE")
    print(f"{'='*70}")
