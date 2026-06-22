"""
End-to-end test script for IntelliSales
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

def test_with_sample_data():
    """Test complete pipeline with sample data"""
    print("🚀 Starting IntelliSales End-to-End Test\n")

    # Load sample data
    print("1. Loading sample dataset...")
    df = pd.read_csv('data/sample_type1.csv')
    print(f"   ✓ Loaded {len(df)} rows, {len(df.columns)} columns")

    # Detect dataset type
    print("\n2. Detecting dataset type...")
    detector = DataTypeDetector()
    dataset_type = detector.detect_dataset_type(df)
    schema = detector.analyze_schema(df)
    print(f"   ✓ Dataset type: {dataset_type}")
    print(f"   ✓ Schema: {schema['total_columns']} columns, {schema['duplicate_rows']} duplicates")

    # Preprocess data
    print("\n3. Preprocessing data...")
    preprocessor = DataPreprocessor()
    processed_df, metadata = preprocessor.preprocess_dataset(df, dataset_type)
    print(f"   ✓ Preprocessing complete")
    print(f"   ✓ Target column: {metadata.get('target_column', 'N/A')}")

    # EDA
    print("\n4. Running EDA...")
    target_col = metadata.get('target_column', 'sales')
    eda = AutomatedEDA()
    eda_results = eda.perform_complete_eda(processed_df, target_col)
    print(f"   ✓ EDA complete - {len(eda_results['key_insights'])} insights found")

    # Model Training
    print("\n5. Training ML models...")
    trainer = EnsembleModelTrainer()
    model_results = trainer.train_all_models(processed_df, target_col)
    if model_results:
        best_name, _ = trainer.get_best_model()
        best_r2 = model_results[best_name]['test_r2']
        print(f"   ✓ Best model: {best_name} (R2 = {best_r2:.4f})")

    # Forecasting
    print("\n6. Generating forecasts...")
    forecaster = TimeSeriesForecaster()
    date_cols = [col for col in processed_df.columns if 'date' in col.lower()]
    if date_cols and target_col:
        trend_data = forecaster.analyze_trends(processed_df, date_cols[0], target_col)
        forecast_results = forecaster.simple_forecast(processed_df, date_cols[0], target_col, periods=3)
        print(f"   ✓ Forecast generated for {len(forecast_results.get('dates', []))} periods")

    # NLG Report
    print("\n7. Generating AI report...")
    nlg = NLGReportGenerator()
    feature_importance = trainer.get_feature_importance() if model_results else {}
    report = nlg.generate_full_report(processed_df, eda_results, model_results, forecast_results, feature_importance, target_col=target_col)
    print(f"   ✓ Report generated ({len(report)} characters)")

    print("\n" + "="*60)
    print("✅ ALL TESTS PASSED - IntelliSales is ready!")
    print("="*60)

    return True

if __name__ == "__main__":
    try:
        test_with_sample_data()
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
