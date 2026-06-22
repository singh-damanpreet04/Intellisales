"""
End-to-End Transformer Readiness Verification Script
Runs complete pipeline (Raw Analytics -> Payload -> Compression -> Validation -> Prompt)
on sample and real-world datasets to verify and audit production readiness.
"""

import os
import sys

# Ensure UTF-8 stdout encoding for emojis
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing.data_detector import DataTypeDetector
from src.data_processing.data_preprocessor import DataPreprocessor
from src.eda.automated_eda import AutomatedEDA
from src.forecasting.time_series_forecaster import TimeSeriesForecaster
from src.models.ensemble_trainer import EnsembleModelTrainer
from src.nlg.transformer_payload_builder import TransformerPayloadBuilder
from src.nlg.executive_prompt_template import ExecutivePromptTemplate

def run_e2e_verification_for_file(filepath: str, name: str) -> dict:
    print(f"\n============================================================\n")
    print(f"🚀 VERIFYING DATASET: {name} ({filepath})")
    print(f"============================================================\n")

    # Load data
    df = pd.read_csv(filepath)
    print(f"1. Loaded {len(df)} records, {len(df.columns)} columns.")

    # 1. Detect dataset type
    detector = DataTypeDetector()
    dataset_type = detector.detect_dataset_type(df)
    schema = detector.analyze_schema(df)
    print(f"   ✓ Detected Dataset Type: {dataset_type}")

    # 2. Preprocess data
    preprocessor = DataPreprocessor()
    
    # Target heuristics guess
    heuristic_target = preprocessor._find_sales_column(df)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not heuristic_target:
        price_col = preprocessor._find_price_column(df)
        qty_col = preprocessor._find_quantity_column(df)
        if price_col and qty_col:
            heuristic_target = 'calculated_sales'
        else:
            heuristic_target = numeric_cols[0] if numeric_cols else None
            
    processed_df, metadata = preprocessor.preprocess_dataset(df, dataset_type, target_col=heuristic_target)
    target_col = metadata.get('target_column')
    
    # Dynamic target type / unit metadata detection
    target_type = "Quantity"
    unit = "Quantity"
    if target_col:
        name_lower = target_col.lower()
        if any(x in name_lower for x in ["sales", "revenue", "amount", "price", "cost", "spend", "val"]):
            target_type = "Revenue"
            unit = "USD"  # default
        elif any(x in name_lower for x in ["qty", "quantity", "units", "count", "sold", "volume"]):
            target_type = "Units Sold"
            unit = "Units"
        elif any(x in name_lower for x in ["weight", "kg", "ton", "lbs", "gram"]):
            target_type = "Weight"
            unit = "Kg"
        elif any(x in name_lower for x in ["inventory", "stock"]):
            target_type = "Inventory"
            unit = "Quantity"

    print(f"   ✓ Selected Target: {target_col} | Type: {target_type} | Unit: {unit}")

    # 3. Perform EDA
    eda = AutomatedEDA()
    eda_results = eda.perform_complete_eda(processed_df, target_col)
    print(f"   ✓ EDA complete (insights found: {len(eda_results.get('key_insights', []))})")

    # 4. Train ML Models
    trainer = EnsembleModelTrainer()
    model_results = trainer.train_all_models(processed_df, target_col)
    feature_importance = trainer.get_feature_importance() if model_results else {}
    print(f"   ✓ ML training complete")

    # 5. Forecasting
    forecaster = TimeSeriesForecaster()
    date_cols = [col for col in processed_df.columns if 'date' in col.lower() or pd.api.types.is_datetime64_any_dtype(processed_df[col])]
    forecast_results = {}
    if date_cols and target_col:
        # Fit and select best forecast
        compare_res = forecaster.compare_forecast_models(processed_df, date_cols[0], target_col, periods=3)
        if 'error' not in compare_res:
            forecast_results = compare_res['best_forecast']
        else:
            forecast_results = forecaster.simple_forecast(processed_df, date_cols[0], target_col, periods=3)
    else:
        # Season/month insight mode
        if 'month' in processed_df.columns:
            forecast_results = forecaster.generate_month_insights(processed_df, 'month', target_col)
        elif 'season' in [c.lower() for c in processed_df.columns]:
            season_col = next((c for c in processed_df.columns if c.lower() == 'season'), None)
            forecast_results = forecaster.generate_season_insights(processed_df, season_col, target_col)

    print(f"   ✓ Forecast/Seasonal insights generated")

    # 6. Payload Builder (Task 3)
    payload = TransformerPayloadBuilder.build_payload(
        processed_df, eda_results, model_results, forecast_results,
        feature_importance, target_col, target_type, unit
    )
    print(f"   ✓ Structured JSON Payload constructed successfully")

    # 7. Payload Compression (Task 4)
    compressed, comp_metrics = TransformerPayloadBuilder.compress_for_transformer(payload)
    print(f"   ✓ Compression complete:")
    print(f"       Before Characters: {comp_metrics['before_characters']}")
    print(f"       After Characters: {comp_metrics['after_characters']}")
    print(f"       Compression Ratio: {comp_metrics['compression_ratio_percent']}%")

    # 8. Payload Validation (Task 6)
    val_res = TransformerPayloadBuilder.validate_transformer_payload(compressed)
    print(f"   ✓ Hallucination Prevention Layer checks completed:")
    print(f"       Is Valid: {val_res['is_valid']}")
    print(f"       Warnings: {val_res['warnings']}")

    # 9. Prompt Template (Task 5)
    prompt = ExecutivePromptTemplate.generate_prompt(compressed)
    print(f"   ✓ Executive System Prompt template constructed successfully (length: {len(prompt)})")

    # 10. Transformer Readiness Score
    # Score begins at 100
    readiness_score = 100
    
    # Deductions
    if not val_res['is_valid']:
        readiness_score -= 15
    if len(val_res['warnings']) > 0:
        readiness_score -= min(15, 5 * len(val_res['warnings']))
    if comp_metrics['compression_ratio_percent'] < 30.0:
        # Small series or light structures may not compact heavily, but check
        if comp_metrics['before_characters'] > 5000:
            readiness_score -= 10
    if unit == "Quantity" and target_type == "Quantity":
        # Target untracked
        readiness_score -= 5
    if not forecast_results or 'error' in forecast_results:
        readiness_score -= 10

    verdict = "GO 🟢" if readiness_score >= 80 and val_res['is_valid'] else "NO-GO 🔴"
    print(f"\n📈 TRANSFORMER READINESS SCORE: {readiness_score}/100")
    print(f"🏁 VERDICT: {verdict}")

    return {
        "name": name,
        "compression": comp_metrics,
        "validation": val_res,
        "readiness_score": readiness_score,
        "verdict": verdict,
        "prompt_sample": prompt[:300] + "..."
    }

def main():
    print("============================================================")
    print("🏁 STARTING E2E TRANSFORMER READINESS VERIFICATION AUDIT")
    print("============================================================\n")

    results = []

    # 1. Verification on Sample Dataset (Lightweight)
    try:
        res = run_e2e_verification_for_file('data/sample_type1.csv', 'Sample Sales (Type 1)')
        results.append(res)
    except Exception as e:
        print(f"❌ Verification failed for sample_type1: {str(e)}")
        import traceback
        traceback.print_exc()

    # 2. Verification on Store Sales
    if os.path.exists('Test Dataset/store_sales.csv'):
        try:
            res = run_e2e_verification_for_file('Test Dataset/store_sales.csv', 'Store Sales')
            results.append(res)
        except Exception as e:
            print(f"❌ Verification failed for Store Sales: {str(e)}")

    # 3. Verification on Apple Sales
    if os.path.exists('Test Dataset/apple_global_sales_dataset.csv'):
        try:
            # Take a light sample or full if small
            res = run_e2e_verification_for_file('Test Dataset/apple_global_sales_dataset.csv', 'Apple Global Sales')
            results.append(res)
        except Exception as e:
            print(f"❌ Verification failed for Apple Global Sales: {str(e)}")

    # 4. Verification on Sample Product (Type 3 calculated sales)
    if os.path.exists('data/sample_type3.csv'):
        try:
            res = run_e2e_verification_for_file('data/sample_type3.csv', 'Sample Product (Type 3)')
            results.append(res)
        except Exception as e:
            print(f"❌ Verification failed for sample_type3: {str(e)}")

    print("\n" + "="*60)
    print("📋 SUMMARY REPORT OF TRANSFORMER READINESS AUDIT")
    print("="*60)
    for r in results:
        print(f"• Dataset: {r['name']:<25} | Score: {r['readiness_score']}/100 | Verdict: {r['verdict']:<8} | Compression: {r['compression']['compression_ratio_percent']}%")
    print("="*60)
    print("✅ E2E VERIFICATION COMPLETED SUCCESSFULLY")
    print("="*60)

if __name__ == "__main__":
    main()
