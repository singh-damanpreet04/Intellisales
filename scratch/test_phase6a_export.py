"""
End-to-End E2E Verification Test for Phase 6A Exporters & Grounding
Safe ASCII encoding for Windows cp1252 consoles.
"""
import sys
import os
import json
import traceback

# Setup path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Configure stdout to use UTF-8 on Windows if possible, else fall back gracefully
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import pandas as pd
import numpy as np
from src.data_processing.data_detector import DataTypeDetector
from src.data_processing.data_preprocessor import DataPreprocessor
from src.eda.automated_eda import AutomatedEDA
from src.models.ensemble_trainer import EnsembleModelTrainer
from src.forecasting.time_series_forecaster import TimeSeriesForecaster
from src.nlg.report_generator import NLGReportGenerator
from src.nlg.transformer_payload_builder import TransformerPayloadBuilder
from src.nlg.transformer_report_generator import TransformerReportGenerator
from src.export.pdf_report_generator import PDFReportGenerator
from src.export.docx_report_generator import DOCXReportGenerator

def run_e2e_export_test():
    print("=" * 80)
    print("[START] STARTING E2E VERIFICATION TEST FOR PHASE 6A REFINEMENTS")
    print("=" * 80)

    # 1. Load sample dataset
    filepath = "indian_ecommerce_pricing_revenue_growth_36_months.csv"
    if not os.path.exists(filepath):
        print(f"[ERROR] Dataset {filepath} not found in workspace.")
        return False

    print(f"[FILE] Loading dataset: {filepath}")
    df = pd.read_csv(filepath)
    print(f"[OK] Loaded {len(df)} rows.")

    # 2. Run Analytics Pipeline
    print("\n[ANALYTICS] Running standard analytical pipeline...")
    detector = DataTypeDetector()
    dtype = detector.detect_dataset_type(df)
    schema = detector.analyze_schema(df)
    print(f"  * Detected type: {dtype}")

    preprocessor = DataPreprocessor()
    processed_df, metadata = preprocessor.preprocess_dataset(df, dtype)
    target_col = metadata.get('target_column', None)
    print(f"  * Identified Target Column: {target_col}")

    eda = AutomatedEDA()
    eda_results = eda.perform_complete_eda(processed_df, target_col)
    
    # ML Trainer
    trainer = EnsembleModelTrainer()
    model_results = trainer.train_all_models(processed_df, target_col)
    feature_importance = trainer.get_feature_importance()
    print("  * ML Model training complete.")

    # Forecaster & Multi-Horizon Trend Framework
    date_cols = [c for c in processed_df.columns if pd.api.types.is_datetime64_any_dtype(processed_df[c]) or 'date' in c.lower()]
    forecaster = TimeSeriesForecaster()
    trend_data = forecaster.analyze_trends(processed_df, date_cols[0], target_col)
    forecast_results = forecaster.simple_forecast(processed_df, date_cols[0], target_col, periods=6)
    print("  * Forecasting & Multi-Horizon Trend Framework complete.")
    
    print(f"DEBUG: forecast_results keys: {list(forecast_results.keys()) if isinstance(forecast_results, dict) else type(forecast_results)}")
    if isinstance(forecast_results, dict):
        if 'error' in forecast_results:
            print(f"DEBUG: forecast_results has error: {forecast_results['error']}")
        if 'insight_mode' in forecast_results:
            print(f"DEBUG: forecast_results has insight_mode: {forecast_results['insight_mode']}")

    # 3. Payload Builder
    print("\n[PAYLOAD] Generating structured Transformer Payload...")
    unit = "INR"
    target_type = "Revenue"
    raw_payload = TransformerPayloadBuilder.build_payload(
        processed_df, eda_results, model_results, forecast_results, feature_importance,
        target_col, target_type, unit
    )
    print(f"DEBUG: raw_payload['forecast'] keys: {list(raw_payload['forecast'].keys())}")
    compressed, compression_metrics = TransformerPayloadBuilder.compress_for_transformer(raw_payload)
    print(f"  * Compressed Payload (Before: {compression_metrics['before_characters']} chars -> After: {compression_metrics['after_characters']} chars)")
    print(f"  * Compression Ratio: {compression_metrics['compression_ratio_percent']}%")

    validation = TransformerPayloadBuilder.validate_transformer_payload(compressed)
    print(f"  * Payload Validation Status: {validation['is_valid']}")
    for w in validation.get('warnings', []):
        print(f"    - Warning: {w}")

    # Check key additions (Phase 6B & 6C additions)
    assert "multi_horizon_trends" in compressed, "Error: 'multi_horizon_trends' missing from payload"
    assert "historical_dates" in compressed["forecast"], "Error: 'historical_dates' missing from forecast payload"
    assert "executive_kpis" in compressed, "Error: 'executive_kpis' missing from payload"
    assert "benchmark_analysis" in compressed, "Error: 'benchmark_analysis' missing from payload"
    assert "gating_flags" in compressed["metadata"], "Error: 'gating_flags' missing from metadata in payload"
    
    # Assert Phase 6C strategic elements
    assert "regional_opportunity_engine" in compressed, "Error: 'regional_opportunity_engine' missing from payload"
    assert "opportunity_sizing" in compressed["regional_opportunity_engine"], "Error: 'opportunity_sizing' missing from regional opportunity engine"
    assert "regional_category_matrix" in compressed, "Error: 'regional_category_matrix' missing from payload"
    assert "customer_persona_intelligence" in compressed, "Error: 'customer_persona_intelligence' missing from payload"
    assert "executive_priorities" in compressed, "Error: 'executive_priorities' missing from payload"
    assert "executive_health_scorecard" in compressed, "Error: 'executive_health_scorecard' missing from payload"
    assert "forecast_business_impact" in compressed, "Error: 'forecast_business_impact' missing from payload"
    assert "top_executive_findings" in compressed, "Error: 'top_executive_findings' missing from payload"
    assert "executive_dashboard" in compressed, "Error: 'executive_dashboard' missing from payload"

    # Assert driver interpretations exist
    if compressed.get("drivers"):
        first_driver = compressed["drivers"][0]
        assert "business_explanation" in first_driver, "Error: 'business_explanation' missing from drivers"
        assert "business_action" in first_driver, "Error: 'business_action' missing from drivers"

    print("[OK] Phase 6B & 6C Enriched Payload fields verified (KPIs, Benchmarking, Gating, Opportunity sizing, Scorecard, Priorities, Findings present).")

    # 4. Generate Narrative & Grounding Audit
    print("\n[NARRATIVE] Invoking narrative LLM generator (Mock mode)...")
    gen = TransformerReportGenerator()
    narrative, audit = gen.generate_narrative(compressed, provider="Mock")
    
    print("\n[AUDIT] Grounding Validation Audit Report:")
    print(f"  * Grounding Score: {audit['validation_score']}%")
    print(f"  * Extracted Numbers: {audit['extracted_numbers_count']}")
    print(f"  * Unmatched Numbers: {audit['unmatched_numbers_count']}")
    for f in audit['audit_findings']:
        print(f"    - {f}")

    assert audit["validation_score"] == 100.0, "Error: Mock generator numeric grounding score is not 100%!"
    print("[OK] Numerical Grounding Validator successfully scored narrative.")

    # 5. Export Engines
    print("\n[EXPORT] Executing PDF Board Report Exporter...")
    pdf_path = os.path.abspath("reports/executive_report_test.pdf")
    pdf_gen = PDFReportGenerator()
    pdf_gen.generate_report(compressed, narrative, pdf_path)
    
    assert os.path.exists(pdf_path), "Error: PDF report was not created!"
    assert os.path.getsize(pdf_path) > 0, "Error: PDF report is empty!"
    print(f"[OK] PDF successfully written: {pdf_path} ({os.path.getsize(pdf_path)} bytes)")

    print("\n[EXPORT] Executing DOCX Board Report Exporter...")
    docx_path = os.path.abspath("reports/executive_report_test.docx")
    docx_gen = DOCXReportGenerator()
    docx_gen.generate_report(compressed, narrative, docx_path)
    
    assert os.path.exists(docx_path), "Error: DOCX report was not created!"
    assert os.path.getsize(docx_path) > 0, "Error: DOCX report is empty!"
    print(f"[OK] DOCX successfully written: {docx_path} ({os.path.getsize(docx_path)} bytes)")

    print("\n" + "=" * 80)
    print("[SUCCESS] ALL PHASE 6A VERIFICATIONS AND E2E EXPORT TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)
    return True

if __name__ == "__main__":
    try:
        success = run_e2e_export_test()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"[CRASH] Verification test crashed: {e}")
        traceback.print_exc()
        sys.exit(1)
