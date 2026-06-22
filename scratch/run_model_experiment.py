import sys
import os
import time
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Add workspace to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing.data_detector import DataTypeDetector
from src.data_processing.data_preprocessor import DataPreprocessor
from src.models.ensemble_trainer import EnsembleModelTrainer

def run_experiment():
    print("==============================================================")
    print("INTELLISALES CONTROLLED ML MODEL EXPERIMENT")
    print("==============================================================")
    
    # 1. Load data
    df = pd.read_csv('indian_ecommerce_pricing_revenue_growth_36_months.csv')
    detector = DataTypeDetector()
    dataset_type = detector.detect_dataset_type(df)
    
    preprocessor = DataPreprocessor()
    processed_df, metadata = preprocessor.preprocess_dataset(df, dataset_type)
    target_col = metadata.get('target_column', 'revenue')
    
    # 2. Get splits using EnsembleModelTrainer
    trainer = EnsembleModelTrainer()
    X_train, X_test, y_train, y_test, features = trainer.prepare_data(
        processed_df, target_col, chronological=True
    )
    
    print(f"Dataset Size: {len(df):,} rows")
    print(f"Train Size: {len(X_train):,} rows | Test Size: {len(X_test):,} rows")
    print(f"Target Column: {target_col}")
    print(f"Features count: {len(features)}")
    print("--------------------------------------------------------------")
    
    # 3. Models to evaluate
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from xgboost import XGBRegressor
    from catboost import CatBoostRegressor
    
    eval_models = {
        'Gradient Boosting (150)': GradientBoostingRegressor(
            random_state=42, n_estimators=150, max_depth=3, subsample=0.8
        ),
        'Random Forest (150)': RandomForestRegressor(
            random_state=42, n_estimators=150, max_depth=10, n_jobs=-1
        ),
        'XGBoost (200)': XGBRegressor(
            random_state=42, n_estimators=200, max_depth=6, learning_rate=0.1
        ),
        'XGBoost (500)': XGBRegressor(
            random_state=42, n_estimators=500, max_depth=6, learning_rate=0.1
        ),
        'XGBoost (1000)': XGBRegressor(
            random_state=42, n_estimators=1000, max_depth=6, learning_rate=0.1
        ),
        'CatBoost (200)': CatBoostRegressor(
            random_state=42, iterations=200, depth=6, verbose=False
        ),
        'CatBoost (500)': CatBoostRegressor(
            random_state=42, iterations=500, depth=6, verbose=False
        ),
        'CatBoost (1000)': CatBoostRegressor(
            random_state=42, iterations=1000, depth=6, verbose=False
        )
    }
    
    results = []
    
    for name, estimator in eval_models.items():
        print(f"Running {name}...")
        
        # Build leakage-safe pipeline
        needs_scale = False 
        preproc = trainer._build_preprocessor(trainer._numeric_cols, trainer._cat_cols, needs_scale)
        
        pipe = Pipeline([
            ('preprocessor', preproc),
            ('estimator', estimator)
        ])
        
        # Time training
        start_time = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time = time.perf_counter() - start_time
        
        # Predictions
        test_pred = pipe.predict(X_test)
        
        # Metrics
        test_rmse = float(np.sqrt(mean_squared_error(y_test, test_pred)))
        test_mae = float(mean_absolute_error(y_test, test_pred))
        test_r2 = float(r2_score(y_test, test_pred))
        
        print(f"   * Finished in {fit_time:.2f}s | R2: {test_r2:.4f} | RMSE: {test_rmse:,.2f}")
        
        results.append({
            'Model Configuration': name,
            'Test R2': test_r2,
            'Test RMSE': test_rmse,
            'Test MAE': test_mae,
            'Training Time (s)': fit_time
        })
        
    # Create DataFrame and print report
    res_df = pd.DataFrame(results)
    print("\n" + "="*80)
    print("BENCHMARK EXPERIMENT RESULTS SUMMARY")
    print("="*80)
    print(res_df.to_string(index=False))
    print("="*80)
    
    # Save results to a CSV log
    res_df.to_csv("scratch/model_benchmark_results.csv", index=False)
    print("Results saved to scratch/model_benchmark_results.csv")

if __name__ == "__main__":
    run_experiment()
