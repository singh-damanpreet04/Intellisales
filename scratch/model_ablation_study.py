import sys
import os
import time

# Configure stdout to use UTF-8 on Windows if possible, else fall back gracefully
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import pandas as pd
import numpy as np

# Setup path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing.data_detector import DataTypeDetector
from src.data_processing.data_preprocessor import DataPreprocessor
from src.models.ensemble_trainer import EnsembleModelTrainer

def main():
    filepath = "indian_ecommerce_pricing_revenue_growth_36_months.csv"
    if not os.path.exists(filepath):
        print(f"Error: Dataset {filepath} not found.")
        return

    df = pd.read_csv(filepath)
    detector = DataTypeDetector()
    dtype = detector.detect_dataset_type(df)
    
    preprocessor = DataPreprocessor()
    processed_df, metadata = preprocessor.preprocess_dataset(df, dtype)
    target_col = metadata.get('target_column', 'revenue')

    print("=" * 80)
    print("RUNNING SCENARIO A: WITH GRADIENT BOOSTING")
    print("=" * 80)
    
    trainer_a = EnsembleModelTrainer()
    start_time_a = time.perf_counter()
    results_a = trainer_a.train_all_models(processed_df, target_col)
    runtime_a = time.perf_counter() - start_time_a
    best_name_a, best_model_a = trainer_a.get_best_model()
    metrics_a = results_a[best_name_a]
    feat_imp_a = trainer_a.get_feature_importance(best_name_a)

    print("\n" + "=" * 80)
    print("RUNNING SCENARIO B: WITHOUT GRADIENT BOOSTING")
    print("=" * 80)

    trainer_b = EnsembleModelTrainer()
    # Remove Gradient Boosting from estimators list
    if 'Gradient Boosting' in trainer_b._estimators:
        trainer_b._estimators.pop('Gradient Boosting')
        
    start_time_b = time.perf_counter()
    results_b = trainer_b.train_all_models(processed_df, target_col)
    runtime_b = time.perf_counter() - start_time_b
    best_name_b, best_model_b = trainer_b.get_best_model()
    metrics_b = results_b[best_name_b]
    feat_imp_b = trainer_b.get_feature_importance(best_name_b)

    print("\n" + "=" * 80)
    print("ABLATION ANALYSIS RESULTS SUMMARY")
    print("=" * 80)
    print(f"SCENARIO A (Current Ensemble - With GB):")
    print(f"  * Best Model Selected: {best_name_a}")
    print(f"  * Test R2:            {metrics_a['test_r2']:.6f}")
    print(f"  * CV R2:              {metrics_a['cv_r2']:.6f}")
    print(f"  * RMSE:               {metrics_a['test_rmse']:,.2f}")
    print(f"  * MAE:                {metrics_a['test_mae']:,.2f}")
    print(f"  * Total training time:{runtime_a:.2f} seconds")
    print(f"  * Top Features Driving Sales:")
    for k, v in list(feat_imp_a.items())[:3]:
        print(f"      - {k}: {v:.2f}%")

    print(f"\nSCENARIO B (Without Gradient Boosting):")
    print(f"  * Best Model Selected: {best_name_b}")
    print(f"  * Test R2:            {metrics_b['test_r2']:.6f}")
    print(f"  * CV R2:              {metrics_b['cv_r2']:.6f}")
    print(f"  * RMSE:               {metrics_b['test_rmse']:,.2f}")
    print(f"  * MAE:                {metrics_b['test_mae']:,.2f}")
    print(f"  * Total training time:{runtime_b:.2f} seconds")
    print(f"  * Top Features Driving Sales:")
    for k, v in list(feat_imp_b.items())[:3]:
        print(f"      - {k}: {v:.2f}%")

    print("\nDIFFERENCES (SCENARIO A vs SCENARIO B):")
    r2_diff = metrics_a['test_r2'] - metrics_b['test_r2']
    rmse_diff = metrics_b['test_rmse'] - metrics_a['test_rmse']
    mae_diff = metrics_b['test_mae'] - metrics_a['test_mae']
    runtime_saved = runtime_a - runtime_b
    pct_runtime_saved = (runtime_saved / runtime_a) * 100.0 if runtime_a > 0 else 0.0
    
    print(f"  * R2 Difference (A - B):      {r2_diff:+.6f} ({r2_diff*100:+.3f} percentage points)")
    print(f"  * RMSE Difference (B - A):    {rmse_diff:+,.2f} ({rmse_diff/metrics_a['test_rmse']*100:+.3f}% increase in error in B)")
    print(f"  * MAE Difference (B - A):     {mae_diff:+,.2f} ({mae_diff/metrics_a['test_mae']*100:+.3f}% increase in error in B)")
    print(f"  * Runtime Savings:            {runtime_saved:.2f} seconds ({pct_runtime_saved:.1f}% speedup)")
    
    acc_loss_per_sec = (r2_diff * 100) / runtime_saved if runtime_saved > 0 else 0.0
    print(f"  * Accuracy Loss per Second Saved: {acc_loss_per_sec:.5f} R2 percentage points / sec")

if __name__ == "__main__":
    main()
