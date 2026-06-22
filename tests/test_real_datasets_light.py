"""
Lightweight end-to-end test on REAL datasets (samples large ones)
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Set up dual logging: stdout + file
log_path = os.path.join(os.path.dirname(__file__), 'test_results.log')
log_file = open(log_path, 'w', encoding='utf-8')
original_stdout = sys.stdout

class DualWriter:
    def write(self, message):
        try:
            original_stdout.write(message)
        except UnicodeEncodeError:
            original_stdout.write(message.encode('ascii', errors='replace').decode('ascii'))
        log_file.write(message)
        log_file.flush()
    def flush(self):
        try:
            original_stdout.flush()
        except Exception:
            pass
        log_file.flush()

sys.stdout = DualWriter()

import pandas as pd
import numpy as np
from src.data_processing.data_detector import DataTypeDetector
from src.data_processing.data_preprocessor import DataPreprocessor
from src.eda.automated_eda import AutomatedEDA
from src.models.ensemble_trainer import EnsembleModelTrainer
from src.forecasting.time_series_forecaster import TimeSeriesForecaster
from src.nlg.report_generator import NLGReportGenerator

def test_dataset(filepath, name, max_rows=5000):
    """Test a single dataset with row limit for large files"""
    print(f"\n{'='*70}")
    print(f"[DATASET] Testing: {name}")
    print(f"{'='*70}")

    df = pd.read_csv(filepath, nrows=max_rows)
    print(f"[OK] Loaded {len(df):,} rows x {len(df.columns)} columns")
    print(f"  Columns: {list(df.columns)}")

    detector = DataTypeDetector()
    dtype = detector.detect_dataset_type(df)
    schema = detector.analyze_schema(df)
    print(f"[OK] Dataset type: {dtype}")
    print(f"  Date columns: {schema['column_mappings'].get('datetime_columns', [])}")
    print(f"  Sales columns: {schema['column_mappings'].get('sales_columns', [])}")

    preprocessor = DataPreprocessor()
    processed_df, metadata = preprocessor.preprocess_dataset(df, dtype)
    target_col = metadata.get('target_column', None)
    print(f"[OK] Target: {target_col}")
    if target_col and target_col in processed_df.columns:
        print(f"  Target stats: min={processed_df[target_col].min():.2f}, max={processed_df[target_col].max():.2f}")

    eda = AutomatedEDA()
    eda_results = eda.perform_complete_eda(processed_df, target_col)
    ts = eda_results.get('time_series_analysis', {})
    if ts:
        print(f"[OK] Trend: {ts.get('trend_direction', 'N/A')}, Recent growth: {ts.get('recent_growth_percent', 0):+.1f}%")
        print(f"  Peak month: {ts.get('peak_month', 'N/A')}, Low month: {ts.get('low_month', 'N/A')}")
        print(f"  Peak quarter: {ts.get('peak_quarter', 'N/A')}, Low quarter: {ts.get('low_quarter', 'N/A')}")
    else:
        print(f"[WARN] No time series analysis")

    model_results = {}
    feature_importance = {}
    if target_col and target_col in processed_df.columns:
        trainer = EnsembleModelTrainer()
        model_results = trainer.train_all_models(processed_df, target_col)
        if model_results:
            best_name, _ = trainer.get_best_model()
            r2s = [v['test_r2'] for v in model_results.values()]
            overfits = [abs(v['train_r2'] - v['test_r2']) for v in model_results.values()]
            print(f"[OK] Best: {best_name} (R2={model_results[best_name]['test_r2']:.4f}), Models: {len(model_results)}")
            print(f"  R2 range: [{min(r2s):.3f}, {max(r2s):.3f}] | Overfit range: [{min(overfits):.3f}, {max(overfits):.3f}]")
            feature_importance = trainer.get_feature_importance()
            imp_df = trainer.get_feature_importance_df(top_n=5)
            if not imp_df.empty:
                print(f"[OK] Top feature: {imp_df.iloc[0]['Feature']} ({imp_df.iloc[0]['Importance (%)']:.1f}%)")

    forecast_results = {}
    trend_data = {}
    date_cols = [c for c in processed_df.columns if pd.api.types.is_datetime64_any_dtype(processed_df[c]) or 'date' in c.lower()]
    if date_cols and target_col and target_col in processed_df.columns:
        forecaster = TimeSeriesForecaster()
        trend_data = forecaster.analyze_trends(processed_df, date_cols[0], target_col)
        forecast_results = forecaster.simple_forecast(processed_df, date_cols[0], target_col, periods=6)
        print(f"[OK] Forecast direction: {forecast_results.get('trend_direction', 'N/A')}")
        fq = NLGReportGenerator._generate_forecast_quality(forecast_results)
        if fq:
            print(f"[OK] Forecast quality — Confidence: {fq['confidence_label']} ({fq['confidence_score']}/100) | Change: {fq['forecast_change_percent']:+.1f}%")

    nlg = NLGReportGenerator()
    report = nlg.generate_full_report(processed_df, eda_results, model_results, forecast_results, feature_importance, trend_data=trend_data or None, target_col=target_col)

    # Check structured recommendations sections
    has_risk = '🚨 RISK ALERTS:' in report
    has_opp = '💡 OPPORTUNITIES:' in report
    has_ops = '⚙️ OPERATIONAL ACTIONS:' in report
    has_strat = '🎯 STRATEGIC ACTIONS:' in report
    print(f"[OK] Report sections — Risk:{has_risk} Opp:{has_opp} Ops:{has_ops} Strat:{has_strat}")

    # Check business KPIs present
    has_kpi = 'Business KPIs' in report
    print(f"[OK] Business KPIs in report: {has_kpi}")

    # Check clean feature names (no raw num__/cat__ in top factors)
    raw_prefix_in_report = 'num__' in report or 'cat__' in report
    print(f"[OK] Clean feature names: {not raw_prefix_in_report}")

    # Check leakage warning if R² suspiciously high
    if model_results:
        best_r2 = max(m['test_r2'] for m in model_results.values())
        if best_r2 > 0.95:
            has_leak_warn = 'leakage' in report.lower() or 'suspiciously high' in report.lower()
            print(f"[OK] Leakage warning for high R²: {has_leak_warn}")

    # Check time columns excluded from outlier analysis
    outlier_data = eda_results.get('outlier_analysis', {})
    time_in_outlier = any(c in outlier_data for c in ['year', 'month', 'day', 'weekday', 'quarter'])
    print(f"[OK] Time columns excluded from outliers: {not time_in_outlier}")

    # Check no _encoded columns in features (encoding bug fix)
    has_encoded_features = any('_encoded' in c for c in processed_df.columns)
    print(f"[OK] No manual _encoded columns created: {not has_encoded_features}")

    recommendations = []
    for line in report.split('\n'):
        if line.strip().startswith('•') and len(recommendations) < 5:
            recommendations.append(line.strip())
    if recommendations:
        print(f"[OK] Top recommendations:")
        for r in recommendations:
            print(f"    {r}")

    print(f"\n[PASS] {name}")
    return True

if __name__ == "__main__":
    datasets = [
        ("Test Dataset/apple_global_sales_dataset.csv", "Apple Global Sales", 5000),
        ("Test Dataset/DMart_sample_data.csv", "DMart Sales", 5000),
        ("Test Dataset/store_sales.csv", "Store Sales (Seasonal)", None),
    ]

    for filepath, name, limit in datasets:
        try:
            kwargs = {"max_rows": limit} if limit else {}
            test_dataset(filepath, name, **kwargs)
        except Exception as e:
            print(f"\n[FAIL] {name}: {str(e)}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*70}")
    print("ALL REAL DATASET TESTS COMPLETE")
    print(f"{'='*70}")
    sys.stdout = original_stdout
    log_file.close()
    print(f"Full log saved to: {log_path}")
