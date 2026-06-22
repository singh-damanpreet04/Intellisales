import sys
import os
import time
import pandas as pd
import numpy as np

# Configure stdout to use UTF-8 on Windows
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

# Setup path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing.data_detector import DataTypeDetector
from src.data_processing.data_preprocessor import DataPreprocessor
from src.models.ensemble_trainer import EnsembleModelTrainer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def get_memory_usage():
    # Return placeholder as psutil is not available
    return 0.0

def run_individual_model_benchmark(processed_df, target_col, trainer, name, estimator, needs_scale=False):
    # Set up pipeline
    preprocessor = trainer._build_preprocessor(trainer._numeric_cols, trainer._cat_cols, needs_scale)
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('estimator', estimator)
    ])
    
    # Chronological split
    X_train, X_test, y_train, y_test, features = trainer.prepare_data(processed_df, target_col, chronological=True)
    
    # Benchmark Training
    start_train = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_time = time.perf_counter() - start_train
    
    # Benchmark Inference
    start_infer = time.perf_counter()
    test_pred = pipe.predict(X_test)
    infer_time = time.perf_counter() - start_infer
    
    # Calculate Metrics
    train_pred = pipe.predict(X_train)
    test_r2 = r2_score(y_test, test_pred)
    train_r2 = r2_score(y_train, train_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
    test_mae = mean_absolute_error(y_test, test_pred)
    
    # CV
    cv_r2 = trainer._compute_cv_score(pipe, pd.concat([X_train, X_test]), pd.concat([y_train, y_test]), model_name=name)
    
    return {
        'name': name,
        'test_r2': test_r2,
        'train_r2': train_r2,
        'rmse': test_rmse,
        'mae': test_mae,
        'cv_r2': cv_r2,
        'train_time': train_time,
        'infer_time': infer_time,
        'mem_used_mb': 0.0,
        'features_count': len(features)
    }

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
    
    trainer = EnsembleModelTrainer()
    X_train, X_test, y_train, y_test, features = trainer.prepare_data(processed_df, target_col, chronological=True)
    trainer.feature_cols = features
    trainer.dataset_size_tier = trainer._classify_dataset_size(len(df))

    # --- PART 1: CORE INDIVIDUAL BENCHMARK ---
    print("=" * 80)
    print("PART 1: CORE MODEL BENCHMARKS (CURRENT SETTINGS)")
    print("=" * 80)
    
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from xgboost import XGBRegressor
    from catboost import CatBoostRegressor
    
    current_models = {
        'Linear Regression': (LinearRegression(), False),
        'Ridge': (Ridge(random_state=42), True),
        'Gradient Boosting': (GradientBoostingRegressor(random_state=42, n_estimators=150, max_depth=3, subsample=0.8), False),
        'Random Forest': (RandomForestRegressor(random_state=42, n_estimators=150, max_depth=10, n_jobs=-1), False),
        'XGBoost': (XGBRegressor(random_state=42, n_estimators=200, max_depth=6, learning_rate=0.1), False),
        'CatBoost': (CatBoostRegressor(random_state=42, iterations=200, depth=6, verbose=False), False)
    }
    
    individual_results = []
    for name, (est, scale) in current_models.items():
        print(f"Benchmarking {name}...")
        res = run_individual_model_benchmark(processed_df, target_col, trainer, name, est, needs_scale=scale)
        individual_results.append(res)
        print(f"  * R2: {res['test_r2']:.5f} | CV: {res['cv_r2']:.5f} | Train Time: {res['train_time']:.2f}s | Infer Time: {res['infer_time']:.4f}s")
    
    # --- PART 2: SCENARIO EXPERIMENTS ---
    print("\n" + "=" * 80)
    print("PART 2: RUNNING SCENARIO EXPERIMENTS")
    print("=" * 80)

    # 1. Scenario A: Current Configuration (Standard Top-6)
    print("\nRunning Scenario A: Current Configuration...")
    trainer_a = EnsembleModelTrainer()
    start = time.perf_counter()
    results_a = trainer_a.train_all_models(processed_df, target_col)
    runtime_a = time.perf_counter() - start
    best_a = trainer_a.best_model_name
    metrics_a = results_a[best_a]

    # 2. Scenario B: Faster Random Forest
    # We replace RF with a lighter RF (n_estimators=80, max_depth=8)
    print("\nRunning Scenario B: Faster Random Forest...")
    trainer_b = EnsembleModelTrainer()
    trainer_b._estimators['Random Forest'] = RandomForestRegressor(random_state=42, n_estimators=80, max_depth=8, n_jobs=-1)
    start = time.perf_counter()
    results_b = trainer_b.train_all_models(processed_df, target_col)
    runtime_b = time.perf_counter() - start
    best_b = trainer_b.best_model_name
    metrics_b = results_b[best_b]

    # 3. Scenario C: Tuned XGBoost
    # We use a better regularized XGBoost (n_estimators=250, learning_rate=0.08, max_depth=5, subsample=0.8, colsample_bytree=0.8)
    print("\nRunning Scenario C: Tuned XGBoost...")
    trainer_c = EnsembleModelTrainer()
    trainer_c._estimators['XGBoost'] = XGBRegressor(random_state=42, n_estimators=250, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8)
    start = time.perf_counter()
    results_c = trainer_c.train_all_models(processed_df, target_col)
    runtime_c = time.perf_counter() - start
    best_c = trainer_c.best_model_name
    metrics_c = results_c[best_c]

    # 4. Scenario D: Tuned CatBoost
    # We tune CatBoost: iterations=350, depth=5, learning_rate=0.07, l2_leaf_reg=3
    print("\nRunning Scenario D: Tuned CatBoost...")
    trainer_d = EnsembleModelTrainer()
    trainer_d._estimators['CatBoost'] = CatBoostRegressor(random_state=42, iterations=350, depth=5, learning_rate=0.07, l2_leaf_reg=3, verbose=False)
    start = time.perf_counter()
    results_d = trainer_d.train_all_models(processed_df, target_col)
    runtime_d = time.perf_counter() - start
    best_d = trainer_d.best_model_name
    metrics_d = results_d[best_d]

    # 5. Scenario E: Tuned XGBoost + Tuned CatBoost (Without Gradient Boosting)
    print("\nRunning Scenario E: Tuned XGBoost + CatBoost (Without Gradient Boosting)...")
    trainer_e = EnsembleModelTrainer()
    if 'Gradient Boosting' in trainer_e._estimators:
        trainer_e._estimators.pop('Gradient Boosting')
    trainer_e._estimators['XGBoost'] = XGBRegressor(random_state=42, n_estimators=250, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8)
    trainer_e._estimators['CatBoost'] = CatBoostRegressor(random_state=42, iterations=350, depth=5, learning_rate=0.07, l2_leaf_reg=3, verbose=False)
    trainer_e._estimators['Random Forest'] = RandomForestRegressor(random_state=42, n_estimators=80, max_depth=8, n_jobs=-1)
    
    start = time.perf_counter()
    results_e = trainer_e.train_all_models(processed_df, target_col)
    runtime_e = time.perf_counter() - start
    best_e = trainer_e.best_model_name
    metrics_e = results_e[best_e]

    # --- PART 3: COMPARISON ---
    print("\n" + "=" * 80)
    print("PART 3: ABLATION & COMPARISON TABLE")
    print("=" * 80)
    
    comparison_data = [
        {
            'Scenario': 'A. Current Config',
            'Best Model': best_a,
            'Test R2': metrics_a['test_r2'],
            'RMSE': metrics_a['test_rmse'],
            'MAE': metrics_a['test_mae'],
            'CV Score': metrics_a['cv_r2'],
            'Trainer Runtime (s)': runtime_a
        },
        {
            'Scenario': 'B. Faster RF (n_est=80)',
            'Best Model': best_b,
            'Test R2': metrics_b['test_r2'],
            'RMSE': metrics_b['test_rmse'],
            'MAE': metrics_b['test_mae'],
            'CV Score': metrics_b['cv_r2'],
            'Trainer Runtime (s)': runtime_b
        },
        {
            'Scenario': 'C. Tuned XGBoost',
            'Best Model': best_c,
            'Test R2': metrics_c['test_r2'],
            'RMSE': metrics_c['test_rmse'],
            'MAE': metrics_c['test_mae'],
            'CV Score': metrics_c['cv_r2'],
            'Trainer Runtime (s)': runtime_c
        },
        {
            'Scenario': 'D. Tuned CatBoost',
            'Best Model': best_d,
            'Test R2': metrics_d['test_r2'],
            'RMSE': metrics_d['test_rmse'],
            'MAE': metrics_d['test_mae'],
            'CV Score': metrics_d['cv_r2'],
            'Trainer Runtime (s)': runtime_d
        },
        {
            'Scenario': 'E. Tuned XGB+Cat (No GB)',
            'Best Model': best_e,
            'Test R2': metrics_e['test_r2'],
            'RMSE': metrics_e['test_rmse'],
            'MAE': metrics_e['test_mae'],
            'CV Score': metrics_e['cv_r2'],
            'Trainer Runtime (s)': runtime_e
        }
    ]
    
    comp_df = pd.DataFrame(comparison_data)
    print(comp_df.to_string(index=False))

if __name__ == "__main__":
    main()
