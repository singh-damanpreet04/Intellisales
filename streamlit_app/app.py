"""
IntelliSales - Streamlit Dashboard Application
Complete sales analysis and forecasting interface
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
import traceback
from datetime import datetime
from io import StringIO
import plotly.express as px
import plotly.graph_objects as go

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing.data_detector import DataTypeDetector
from src.data_processing.data_preprocessor import DataPreprocessor
from src.eda.automated_eda import AutomatedEDA
from src.models.ensemble_trainer import EnsembleModelTrainer
from src.forecasting.time_series_forecaster import TimeSeriesForecaster
from src.nlg.report_generator import NLGReportGenerator
from src.utils.helpers import load_data, format_number

def format_number_compact(value, unit=None):
    """Format large numbers compactly: 1,500,000 → 1.5M, 2,300,000,000 → 2.3B with dynamic units"""
    if value is None or np.isnan(value):
        return "N/A"
    
    if unit is None:
        unit = st.session_state.get('target_unit', 'USD')
        
    prefix = ""
    suffix = ""
    if unit == "USD":
        prefix = "$"
    elif unit == "INR":
        prefix = "₹"
    elif unit == "EUR":
        prefix = "€"
    elif unit in ("Units", "Quantity", "Kg", "Tons", "Lbs"):
        suffix = f" {unit}"
    else:
        suffix = f" {unit}" if unit else ""

    abs_val = abs(value)
    if abs_val >= 1e9:
        return f"{prefix}{value/1e9:.2f}B{suffix}"
    if abs_val >= 1e6:
        return f"{prefix}{value/1e6:.2f}M{suffix}"
    if abs_val >= 1e3:
        return f"{prefix}{value/1e3:.1f}K{suffix}"
    return f"{prefix}{value:,.2f}{suffix}" if prefix else f"{value:,.2f}{suffix}"

# Page configuration
st.set_page_config(
    page_title="IntelliSales - AI Sales Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .insight-box {
        background-color: #e8f4f8;
        border-left: 5px solid #1f77b4;
        padding: 15px;
        margin: 10px 0;
        border-radius: 5px;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">📊 IntelliSales</h1>', unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center; color: #666;'>AI-Powered Sales Analysis & Forecasting</h3>", unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/150x150.png?text=IntelliSales", use_column_width=True)
        st.markdown("---")
        st.header("📁 Data Upload")

        uploaded_file = st.file_uploader(
            "Upload your sales dataset (CSV/Excel)",
            type=['csv', 'xlsx', 'xls']
        )

        st.markdown("---")
        st.header("⚙️ Analysis Options")

        run_eda = st.checkbox("📊 Exploratory Data Analysis", value=True)
        run_models = st.checkbox("🤖 ML Model Training", value=True)
        run_forecast = st.checkbox("📈 Sales Forecasting", value=True)
        enable_validation = True
        if run_forecast:
            enable_validation = st.checkbox("🔮 Competitive Model Backtesting", value=True,
                                            help="Fits and evaluates Trend+Seasonality, Holt-Winters ES, SARIMA, and Prophet models chronologically using WMAPE.")
        run_nlg = st.checkbox("📝 AI Report Generation", value=True)
        audit_mode = st.checkbox("🔍 Enable Audit/Debug Mode", value=False,
                                 help="Displays statistical triggers, metrics, and confidence level tags on generated insights.")
        st.session_state['audit_mode'] = audit_mode

        st.markdown("---")
        if st.button("🚀 Run Complete Analysis", type="primary", use_container_width=True):
            st.session_state.run_analysis = True

    # Main content
    if uploaded_file is not None:
        try:
            # Load data
            with st.spinner("📂 Loading dataset... (this may take a moment for large files)"):
                df = load_data(uploaded_file)
            st.success(f"✅ Loaded {len(df):,} rows and {len(df.columns)} columns")

            # Detect dataset type
            detector = DataTypeDetector()
            dataset_type = detector.detect_dataset_type(df)
            schema_info = detector.analyze_schema(df)

            # Show dataset info
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Records", f"{len(df):,}")
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                st.metric("Dataset Type", dataset_type.upper())
            with col4:
                st.metric("Duplicates", schema_info['duplicate_rows'])

            # Data preview
            with st.expander("📋 Data Preview"):
                st.dataframe(df.head(20), use_container_width=True)

            # Preprocessing
            preprocessor = DataPreprocessor()

            # Smart heuristic target guess
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            heuristic_target = preprocessor._find_sales_column(df)
            if not heuristic_target:
                price_col = preprocessor._find_price_column(df)
                qty_col = preprocessor._find_quantity_column(df)
                if price_col and qty_col:
                    heuristic_target = 'calculated_sales'
                else:
                    heuristic_target = numeric_cols[0] if numeric_cols else None

            # Allow calculated_sales in selectbox options if Type 3 calculated_sales columns exist
            selectbox_options = list(numeric_cols)
            if 'calculated_sales' not in selectbox_options and preprocessor._find_price_column(df) and preprocessor._find_quantity_column(df):
                selectbox_options.append('calculated_sales')

            # Streamlit Sidebar Manual Target Override Dropdown (AUD-3.1)
            with st.sidebar:
                st.markdown("---")
                st.header("🎯 Target Selection")
                if selectbox_options:
                    default_idx = selectbox_options.index(heuristic_target) if heuristic_target in selectbox_options else 0
                    selected_target_col = st.selectbox(
                        "Select Target Column to Forecast",
                        options=selectbox_options,
                        index=default_idx
                    )
                else:
                    selected_target_col = None

                # Task 2: Target Unit & Currency Metadata widgets
                st.markdown("---")
                st.header("🏷️ Unit & Currency Metadata")
                
                # Automatic Unit & Currency detection (Task 2)
                detected_type = "Quantity"
                detected_unit = "Quantity"
                if selected_target_col:
                    name_lower = selected_target_col.lower()
                    if any(x in name_lower for x in ["sales", "revenue", "amount", "price", "cost", "spend", "val"]):
                        detected_type = "Revenue"
                        detected_unit = "USD"
                    elif any(x in name_lower for x in ["qty", "quantity", "units", "count", "sold", "volume"]):
                        detected_type = "Units Sold"
                        detected_unit = "Units"
                    elif any(x in name_lower for x in ["weight", "kg", "ton", "lbs", "gram"]):
                        detected_type = "Weight"
                        detected_unit = "Kg"
                    elif any(x in name_lower for x in ["inventory", "stock"]):
                        detected_type = "Inventory"
                        detected_unit = "Quantity"

                target_type = st.selectbox(
                    "Target Metric Type",
                    options=["Revenue", "Units Sold", "Inventory", "Weight", "Quantity"],
                    index=["Revenue", "Units Sold", "Inventory", "Weight", "Quantity"].index(detected_type)
                )

                unit_options = {
                    "Revenue": ["INR", "USD", "EUR", "GBP"],
                    "Units Sold": ["Units"],
                    "Inventory": ["Quantity"],
                    "Weight": ["Kg", "Tons", "Lbs"],
                    "Quantity": ["Quantity"]
                }
                available_units = unit_options.get(target_type, ["Quantity"])
                default_unit_idx = available_units.index(detected_unit) if detected_unit in available_units else 0

                target_unit = st.selectbox(
                    "Unit / Currency",
                    options=available_units,
                    index=default_unit_idx
                )
                
                # Save unit to session state so custom formatting functions can read it
                st.session_state['target_unit'] = target_unit
                st.session_state['target_type'] = target_type

            # Now run preprocessor passing the manually selected target (respects manual override + shields from IQR)
            with st.spinner(f"⚙️ Preprocessing {len(df):,} rows..."):
                processed_df, metadata = preprocessor.preprocess_dataset(df, dataset_type, target_col=selected_target_col)
            
            # Inject detected/manually overriden metadata into preprocessor metadata layer (Task 2)
            metadata["target_type"] = target_type
            metadata["unit"] = target_unit

            # Determine target column — explicit validation, no silent fallback
            # (Phase 1 — Change 3)
            target_col = metadata.get('target_column', None)
            if not target_col or target_col not in processed_df.columns:
                st.error(
                    "❌ **Could not identify a valid target column for analysis.**\n\n"
                    "IntelliSales requires a numeric sales, revenue, or price column "
                    "in your dataset. Please ensure your file contains a column named "
                    "(or containing) one of: `sales`, `revenue`, `amount`, `total`, "
                    "`final_price`.\n\n"
                    "Upload a corrected file to proceed."
                )
                st.stop()

            # --- Streamlit State-Gating & Cache Persistence Refactor ---
            # 1. Dataset fingerprinting & Cache invalidation setup
            import hashlib
            computed_hash = None
            try:
                # Fast fingerprint: name + size + first 64KB + last 64KB
                # Avoids loading the entire file into RAM (critical for 1M+ row datasets)
                uploaded_file.seek(0)
                head_bytes = uploaded_file.read(65536)   # first 64 KB
                file_size = uploaded_file.seek(0, 2)     # seek to end → get size
                tail_start = max(0, file_size - 65536)
                uploaded_file.seek(tail_start)
                tail_bytes = uploaded_file.read(65536)   # last 64 KB
                uploaded_file.seek(0)
                fingerprint_data = (
                    uploaded_file.name.encode()
                    + str(file_size).encode()
                    + head_bytes
                    + tail_bytes
                )
                computed_hash = hashlib.md5(fingerprint_data).hexdigest()
            except Exception:
                computed_hash = f"{uploaded_file.name}_{len(df)}"


            # Create current configuration fingerprint
            current_config = {
                "dataset_hash": computed_hash,
                "target_col": selected_target_col,
                "target_type": target_type,
                "target_unit": target_unit,
                "run_eda": run_eda,
                "run_models": run_models,
                "run_forecast": run_forecast,
                "enable_validation": enable_validation if 'enable_validation' in locals() else True,
                "run_nlg": run_nlg,
                "audit_mode": audit_mode
            }

            # Initialize cached properties if not present in session state
            cache_keys = [
                'eda_results', 'model_results', 'forecast_results', 'feature_importance',
                'report', 'processed_df', 'metadata', 'compressed_payload', 'raw_payload',
                'validation_res', 'compression_metrics', 'trend_data', 'compare_res', 'trainer'
            ]
            for k in cache_keys:
                if k not in st.session_state:
                    st.session_state[k] = None

            if 'analysis_completed' not in st.session_state:
                st.session_state.analysis_completed = False

            # Automatically clear/invalidate cache only if the configuration has changed!
            if st.session_state.get("config_fingerprint") != current_config:
                st.session_state.config_fingerprint = current_config
                st.session_state.analysis_completed = False
                st.session_state.run_analysis = False
                
                # Clear all cached variables
                for k in cache_keys:
                    st.session_state[k] = None
                    
                # Reset downstream narrative & export paths
                if "exec_narrative" in st.session_state:
                    del st.session_state["exec_narrative"]
                if "exec_audit" in st.session_state:
                    del st.session_state["exec_audit"]
                if "pdf_path" in st.session_state:
                    del st.session_state["pdf_path"]
                if "docx_path" in st.session_state:
                    del st.session_state["docx_path"]

            # Load cached variables if analysis is completed
            if st.session_state.analysis_completed:
                eda_results = st.session_state.eda_results
                model_results = st.session_state.model_results
                forecast_results = st.session_state.forecast_results
                feature_importance = st.session_state.feature_importance
                report = st.session_state.report
                processed_df = st.session_state.processed_df
                metadata = st.session_state.metadata
                compressed_payload = st.session_state.compressed_payload
                raw_payload = st.session_state.raw_payload
                validation_res = st.session_state.validation_res
                compression_metrics = st.session_state.compression_metrics
                trend_data = st.session_state.trend_data
                compare_res = st.session_state.compare_res
                trainer = st.session_state.trainer
                
                # Safety checks
                target_col = metadata.get('target_column', None) if metadata else selected_target_col

            # Run pipeline synchronously ONLY if triggered and not completed
            if st.session_state.get('run_analysis', False) and not st.session_state.analysis_completed:
                progress_bar = st.progress(0)
                status_text = st.empty()

                # 1. EDA
                if run_eda:
                    status_text.text("🔍 Running Exploratory Data Analysis...")
                    eda = AutomatedEDA()
                    eda_results = eda.perform_complete_eda(processed_df, target_col)
                    progress_bar.progress(25)
                else:
                    eda_results = {}

                # 2. Model Training
                model_results = {}
                feature_importance = {}
                trainer = EnsembleModelTrainer()
                if run_models and target_col:
                    status_text.text("🤖 Training Machine Learning Models...")
                    leakage_sources = metadata.get('leakage_source_columns', [])
                    if leakage_sources:
                        trainer.LEAKAGE_COLUMNS = list(leakage_sources)
                    model_results = trainer.train_all_models(processed_df, target_col)
                    progress_bar.progress(60)

                    if model_results:
                        best_model_name, best_model = trainer.get_best_model()
                        feature_importance = trainer.get_feature_importance()

                # 3. Forecasting
                forecast_results = {}
                trend_data = {}
                compare_res = None
                if run_forecast:
                    status_text.text("📈 Generating Sales Forecast...")
                    forecaster = TimeSeriesForecaster()
                    date_cols = [
                        col for col in processed_df.columns
                        if 'date' in col.lower() or pd.api.types.is_datetime64_any_dtype(processed_df[col])
                    ]

                    # 1) Datetime column exists -> unchanged
                    if date_cols and target_col:
                        trend_data = forecaster.analyze_trends(processed_df, date_cols[0], target_col)
                        if 'enable_validation' in locals() and enable_validation:
                            status_text.text("📈 Fitting and validating multi-model forecast leaderboard...")
                            compare_res = forecaster.compare_forecast_models(processed_df, date_cols[0], target_col, periods=6)
                            if 'error' not in compare_res:
                                forecast_results = compare_res['best_forecast']
                                progress_bar.progress(85)
                            else:
                                forecast_results = forecaster.simple_forecast(processed_df, date_cols[0], target_col, periods=6)
                                progress_bar.progress(85)
                        else:
                            forecast_results = forecaster.simple_forecast(processed_df, date_cols[0], target_col, periods=6)
                            progress_bar.progress(85)

                    # 2) Year + Month exists -> safely construct a time index and reuse pipeline
                    elif target_col and ('year' in processed_df.columns) and ('month' in processed_df.columns):
                        constructed = forecaster.construct_time_index_from_year_month(processed_df, 'year', 'month')
                        if len(constructed) > 0:
                            trend_data = forecaster.analyze_trends(constructed, '_constructed_date', target_col)
                            if 'enable_validation' in locals() and enable_validation:
                                status_text.text("📈 Fitting and validating multi-model forecast leaderboard...")
                                compare_res = forecaster.compare_forecast_models(constructed, '_constructed_date', target_col, periods=6)
                                if 'error' not in compare_res:
                                    forecast_results = compare_res['best_forecast']
                                    progress_bar.progress(85)
                                else:
                                    forecast_results = forecaster.simple_forecast(constructed, '_constructed_date', target_col, periods=6)
                                    progress_bar.progress(85)
                            else:
                                forecast_results = forecaster.simple_forecast(constructed, '_constructed_date', target_col, periods=6)
                                progress_bar.progress(85)
                        else:
                            forecast_results = {'error': 'Unable to construct a valid time index from year/month'}
                            progress_bar.progress(85)

                    # 3) Month-only without year -> insight mode (no future forecasts)
                    elif target_col and ('month' in processed_df.columns) and ('year' not in processed_df.columns):
                        forecast_results = forecaster.generate_month_insights(processed_df, 'month', target_col)
                        progress_bar.progress(85)

                    # 4) Season-only -> insight mode (no future forecasts)
                    elif target_col and ('season' in [c.lower() for c in processed_df.columns]):
                        season_col = next((c for c in processed_df.columns if c.lower() == 'season'), None)
                        year_col = next((c for c in processed_df.columns if c.lower() == 'year'), None)
                        forecast_results = forecaster.generate_season_insights(processed_df, season_col, target_col, year_col=year_col)
                        progress_bar.progress(85)

                    else:
                        forecast_results = {'error': 'No valid time/season columns found for forecasting or seasonal insights'}

                # 4. NLG Report
                if run_nlg:
                    status_text.text("📝 Generating AI Insights Report...")
                    nlg = NLGReportGenerator(audit_mode=st.session_state.get('audit_mode', False))
                    report = nlg.generate_full_report(
                        processed_df, eda_results, model_results, forecast_results, feature_importance,
                        trend_data=trend_data if 'trend_data' in locals() else None,
                        target_col=target_col
                    )
                    progress_bar.progress(100)
                    status_text.text("✅ Analysis Complete!")
                else:
                    report = ""

                # 5. Build Payload
                import json
                from src.nlg.transformer_payload_builder import TransformerPayloadBuilder
                
                raw_payload = TransformerPayloadBuilder.build_payload(
                    processed_df, eda_results, model_results, forecast_results, feature_importance,
                    target_col, target_type, target_unit
                )
                compressed_payload, compression_metrics = TransformerPayloadBuilder.compress_for_transformer(raw_payload)
                validation_res = TransformerPayloadBuilder.validate_transformer_payload(compressed_payload)

                # Persist variables into session state
                st.session_state.eda_results = eda_results
                st.session_state.model_results = model_results
                st.session_state.forecast_results = forecast_results
                st.session_state.feature_importance = feature_importance
                st.session_state.report = report
                st.session_state.processed_df = processed_df
                st.session_state.metadata = metadata
                st.session_state.raw_payload = raw_payload
                st.session_state.compressed_payload = compressed_payload
                st.session_state.validation_res = validation_res
                st.session_state.compression_metrics = compression_metrics
                st.session_state.trend_data = trend_data
                st.session_state.compare_res = compare_res
                st.session_state.trainer = trainer
                
                st.session_state.analysis_completed = True
                st.session_state.run_analysis = False
                
                st.rerun()

            # Render display outputs and dashboard if completed
            if st.session_state.get("analysis_completed", False):
                # 1. EDA
                if run_eda and eda_results:
                    eda = AutomatedEDA()
                    display_eda_results(eda_results, eda, processed_df, target_col)

                # 2. Model Training
                if run_models and model_results and trainer:
                    display_model_results(model_results, trainer)

                # 3. Forecasting
                if run_forecast and forecast_results:
                    forecaster = TimeSeriesForecaster()
                    display_forecast_results(trend_data, forecast_results, forecaster, target_col=target_col, compare_results=compare_res)

                # 4. NLG Report
                if run_nlg and report:
                    display_nlg_report(report)

                # Download report
                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    st.download_button(
                        label="📥 Download Full Report",
                        data=report,
                        file_name=f"IntelliSales_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                        mime="text/plain"
                    )

                # --- EXECUTIVE REPORT CENTER ---
                st.markdown("---")
                st.header("🏢 Executive Report Center")
                st.info("Compile grounded downstream narrative reports and generate print-ready board PDFs or formatted Word DOCX files.")
                
                import json
                from src.nlg.transformer_report_generator import TransformerReportGenerator
                from src.export.pdf_report_generator import PDFReportGenerator
                from src.export.docx_report_generator import DOCXReportGenerator
                
                # Renders validation alerts
                if not validation_res.get("is_valid"):
                    st.warning("⚠️ Payload Validation Warnings:")
                    for w in validation_res.get("warnings", []):
                        st.write(f"   • {w}")
                        
                # Streamlit Executive KPI Dashboard Dashboard (Phase 6B)
                st.markdown("### 📊 Executive KPI Scorecard Dashboard")
                kpi_block = compressed_payload.get("executive_kpis", {})
                col_k1, col_k2, col_k3, col_k4 = st.columns(4)
                
                unit = target_unit
                
                with col_k1:
                    st.metric("Total Revenue", format_number_compact(kpi_block.get('total_revenue', 0.0), unit=unit))
                    st.metric("Top Region", kpi_block.get('top_region', 'N/A'))
                with col_k2:
                    st.metric("Average Basket (AOV)", format_number_compact(kpi_block.get('average_order_value', 0.0), unit=unit))
                    st.metric("Top Category", kpi_block.get('top_category', 'N/A'))
                with col_k3:
                    st.metric("Forecasted Growth", f"{kpi_block.get('forecast_growth_pct', 0.0):+.2f}%")
                    st.metric("Largest Age Cohort", kpi_block.get('largest_customer_segment', 'N/A'))
                with col_k4:
                    st.metric("Revenue Volatility", f"{kpi_block.get('volatility', 0.0):.2f}%")
                    st.metric("Forecast Confidence", f"{kpi_block.get('forecast_confidence', 0.0):.1f}%")
                st.markdown("---")

                # Layout UI
                col_p1, col_p2 = st.columns(2)
                with col_p1:
                    provider_opt = st.selectbox("Select Narrative LLM Provider", options=["Auto", "OpenAI", "Claude", "Gemini", "DeepSeek", "Mock"])
                with col_p2:
                    st.write("") # spacing
                    pass  # compression ratio hidden from UI

                    
                if st.button("🚀 Generate Downstream Executive Narrative"):
                    with st.spinner("Generating grounded board narrative text..."):
                        gen = TransformerReportGenerator()
                        narrative_text, audit_log = gen.generate_narrative(compressed_payload, provider=provider_opt)
                        st.session_state["exec_narrative"] = narrative_text
                        st.session_state["exec_audit"] = audit_log
                        st.success("Executive Narrative generated successfully!")
                        st.rerun()
                        
                if "exec_narrative" in st.session_state:
                    st.subheader("📝 Preview Executive Narrative")
                    st.markdown(st.session_state["exec_narrative"])
                    
                    # Grounding audit log hidden from UI
                    audit = st.session_state.get("exec_audit", {})
                    if audit:
                        pass  # Grounding Audit Report expander hidden from UI

                                
                    # Exporters
                    st.markdown("### 📥 Export & Download Board Briefs")
                    col_ex1, col_ex2 = st.columns(2)
                    with col_ex1:
                        if st.button("📄 Compile PDF"):
                            with st.spinner("Compiling print-ready PDF..."):
                                pdf_gen = PDFReportGenerator()
                                pdf_path = os.path.abspath("reports/executive_report.pdf")
                                pdf_gen.generate_report(compressed_payload, st.session_state["exec_narrative"], pdf_path)
                                st.session_state["pdf_path"] = pdf_path
                                st.success(f"PDF successfully compiled: {pdf_path}")
                                st.rerun()
                                
                        if "pdf_path" in st.session_state and os.path.exists(st.session_state["pdf_path"]):
                            with open(st.session_state["pdf_path"], "rb") as f:
                                st.download_button(
                                    label="📥 Download Executive PDF Report",
                                    data=f.read(),
                                    file_name="executive_report.pdf",
                                    mime="application/pdf"
                                )
                                
                    with col_ex2:
                        if st.button("🖹 Compile DOCX"):
                            with st.spinner("Compiling formatted Word Document..."):
                                docx_gen = DOCXReportGenerator()
                                docx_path = os.path.abspath("reports/executive_report.docx")
                                docx_gen.generate_report(compressed_payload, st.session_state["exec_narrative"], docx_path)
                                st.session_state["docx_path"] = docx_path
                                st.success(f"DOCX successfully compiled: {docx_path}")
                                st.rerun()
                                
                        if "docx_path" in st.session_state and os.path.exists(st.session_state["docx_path"]):
                            with open(st.session_state["docx_path"], "rb") as f:
                                st.download_button(
                                    label="📥 Download Executive Word Report",
                                    data=f.read(),
                                    file_name="executive_report.docx",
                                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                                )
                                
                    # Developer Payload & Prompt Tools hidden from UI

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.code(traceback.format_exc(), language='python')
            st.info("💡 Please check your file format and try again.")

def display_eda_results(eda_results, eda, processed_df, target_col):
    """Display EDA results in the dashboard"""
    st.markdown("---")
    st.header("📊 Exploratory Data Analysis")

    # Key Metrics
    if 'basic_stats' in eda_results:
        stats = eda_results['basic_stats']
        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", stats['dataset_shape'][0])
        with col2:
            st.metric("Columns", stats['dataset_shape'][1])
        with col3:
            missing = sum(stats.get('missing_values_percent', {}).values()) / len(stats.get('missing_values_percent', {}))
            st.metric("Avg Missing %", f"{missing:.2f}%")

    # Key Insights
    if 'key_insights' in eda_results:
        st.subheader("🎯 Key Insights")
        for insight in eda_results['key_insights'][:8]:
            st.markdown(f'<div class="insight-box">{insight}</div>', unsafe_allow_html=True)



def display_model_results(model_results, trainer):
    """Display model training results"""
    st.markdown("---")
    st.header("🤖 Machine Learning Models")

    if not model_results:
        st.warning("No models were successfully trained.")
        return

    # Model comparison table
    comparison_df = trainer.get_model_comparison_df()
    if not comparison_df.empty:
        st.subheader("Model Performance Comparison")
        cols = ['Model', 'Test R2', 'Train R2', 'CV R2', 'Overfit (Train-Test)',
                'Test RMSE', 'Test MAE', 'Ranking Score']
        display_df = comparison_df[[c for c in cols if c in comparison_df.columns]]
        st.dataframe(display_df.style.highlight_max(subset=['Test R2', 'CV R2', 'Ranking Score'], color='green')
                              .highlight_min(subset=['Test RMSE', 'Test MAE'], color='green')
                              .bar(subset=['Overfit (Train-Test)'], color='#ffcccc'),
                    use_container_width=True)

        # overfit warning hidden from UI (calculation kept for internal use)
        max_overfit = display_df['Overfit (Train-Test)'].max()


    # Best model info
    best_name, best_model = trainer.get_best_model()
    # st.success best-model banner hidden from UI (functionality unchanged)


    # Feature importance (with cleaned names)
    feature_imp = trainer.get_feature_importance()
    if feature_imp:
        st.subheader("🎯 Feature Importance")
        imp_items = []
        for feat, imp in feature_imp.items():
            clean = NLGReportGenerator._clean_feature_name(feat)
            imp_items.append((clean, imp))
        imp_df = pd.DataFrame(imp_items, columns=['Feature', 'Importance'])
        imp_df = imp_df.sort_values('Importance', ascending=False).head(15)

        fig = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                    title="Top Features Driving Sales",
                    color='Importance', color_continuous_scale='viridis')
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

def display_forecast_results(trend_data, forecast_results, forecaster, target_col=None, compare_results=None):
    """Display forecasting results with quality metrics and enhanced visualization"""
    st.markdown("---")
    insight_mode = forecast_results.get('insight_mode') if isinstance(forecast_results, dict) else None
    
    # Get active unit and type from session state (Task 2 dynamic formatting)
    unit = st.session_state.get('target_unit', 'USD')
    target_type = st.session_state.get('target_type', 'Revenue')
    
    prefix = ""
    suffix = ""
    if unit == "USD":
        prefix = "$"
    elif unit == "INR":
        prefix = "₹"
    elif unit == "EUR":
        prefix = "€"
    else:
        suffix = f" {unit}" 
        
    st.header(f"🔮 Seasonal Business Insights ({target_type})" if insight_mode in ('season', 'month') else f"📈 {target_type} Forecasting")

    # Insight-mode fallback (no true chronological forecast)
    if insight_mode in ('season', 'month'):
        st.info(
            "Chronological forecasting is unavailable because the dataset does not contain continuous time-series history. "
            "Seasonal business intelligence has been generated instead."
        )
        outlook = forecast_results.get('business_outlook')
        if outlook:
            st.write(outlook)

        if insight_mode == 'season':
            best = str(forecast_results.get('best_season', 'N/A'))
            worst = str(forecast_results.get('worst_season', 'N/A'))
            strength = float(forecast_results.get('seasonality_strength', 0) or 0)
            label = forecast_results.get('seasonality_label')
            strength_txt = f"{strength:.1f}%" + (f" ({label})" if label else "")
            st.metric("Strongest Season", f"{best} historically demonstrates the strongest demand concentration")
            st.metric("Weakest Season", f"{worst} historically shows softer demand relative to other seasons")
            st.metric("Seasonality Strength", strength_txt)
            ranking = forecast_results.get('season_ranking', {})
            if isinstance(ranking, dict) and ranking:
                st.dataframe(pd.DataFrame({"Season": list(ranking.keys()), "Total": list(ranking.values())}))
            warn = forecast_results.get('cyclical_mode_warning')
            if warn:
                st.info(warn)
                cyc = forecast_results.get('cyclical_outlook_percent_by_season', {})
                if isinstance(cyc, dict) and cyc:
                    st.dataframe(pd.DataFrame({"Season": list(cyc.keys()), "Cycle Change (%)": list(cyc.values())}))

            st.caption("Note: This is a seasonal outlook based on historical seasonal patterns, not a time-series projection.")
            return

        if insight_mode == 'month':
            st.metric("Best Month", str(forecast_results.get('best_month', 'N/A')))
            st.metric("Worst Month", str(forecast_results.get('worst_month', 'N/A')))
            st.metric("Monthly Volatility", f"{forecast_results.get('volatility_score', 0):.1f}%")
            ranking = forecast_results.get('month_ranking', {})
            if isinstance(ranking, dict) and ranking:
                st.dataframe(pd.DataFrame({"Month": list(ranking.keys()), "Total": list(ranking.values())}))
            st.caption("Note: This is a monthly pattern view without year context; future forecasts are not generated.")
            return

    # Render Leaderboard and Selector if competitive cross-validation was run
    active_forecast = forecast_results
    if compare_results and 'model_scores' in compare_results:
        # Leaderboard UI hidden from interface — data/logic kept for plot below
        any_wmape_none = any(scores['wmape'] is None for scores in compare_results['model_scores'].values())
        ranking_metric = 'mae' if any_wmape_none else 'wmape'
        sorted_scores = sorted(compare_results['model_scores'].items(), key=lambda x: x[1][ranking_metric])
        mae_col = f"MAE ({unit})"
        rmse_col = f"RMSE ({unit})"

        # # --- Commented out Leaderboard UI & Model Selection ---
        # leaderboard_data = []
        # for name, scores in sorted_scores:
        #     wmape_val = f"{scores['wmape']:.2f}%" if scores['wmape'] is not None else "N/A"
        #     leaderboard_data.append({
        #         "Model": name,
        #         "WMAPE": wmape_val,
        #         mae_col: scores['mae'],
        #         rmse_col: scores['rmse']
        #     })
        # leaderboard_df = pd.DataFrame(leaderboard_data)
        # st.subheader("🏆 Forecasting Model Leaderboard")
        # st.dataframe(leaderboard_df, use_container_width=True)
        # 
        # selected_model_name = st.selectbox(
        #     "Select Forecasting Model", 
        #     options=available_models, 
        #     index=available_models.index(compare_results['best_model'])
        # )

        available_models = list(compare_results['model_results'].keys())
        # Auto-select best model without showing selectbox
        selected_model_name = compare_results['best_model']

        active_forecast = compare_results['model_results'][selected_model_name]
        active_scores = compare_results['model_scores'].get(selected_model_name, {'wmape': 0.0, 'mae': 0.0, 'rmse': 0.0})
        wmape_lbl = f"{active_scores['wmape']:.2f}%" if active_scores['wmape'] is not None else "N/A (Zero Actuals)"
        active_mae = f"{prefix}{active_scores['mae']:,.2f}{suffix}" if prefix else f"{active_scores['mae']:,.2f}{suffix}"
        active_rmse = f"{prefix}{active_scores['rmse']:,.2f}{suffix}" if prefix else f"{active_scores['rmse']:,.2f}{suffix}"

    # Trend summary
    if trend_data:
        st.subheader("📊 Trend Analysis")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            growth = trend_data.get('total_growth_percent', 0)
            st.metric("Total Growth", f"{growth:.1f}%", delta=f"{growth:.1f}%")
        with col2:
            avg_val = trend_data.get('avg_monthly_sales', 0)
            st.metric(f"Avg Monthly {target_type}", format_number_compact(avg_val, unit=unit))
        with col3:
            st.metric("Historical Trend", trend_data.get('trend_direction', 'Unknown'),
                      help="OLS slope of recent historical data (last 6 months)")
        with col4:
            peak = trend_data.get('peak_month', 'N/A')
            st.metric("Peak Month", str(peak))

    # Forecast quality metrics
    if active_forecast and 'error' not in active_forecast:
        fq = NLGReportGenerator._generate_forecast_quality(active_forecast)
        if fq:
            st.subheader("\U0001f52c Forecast Quality")
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("Confidence", fq['confidence_label'], help="Based on model fit quality and CI width")
            with c2:
                st.metric("Confidence Score", f"{fq['confidence_score']}/100")
            with c3:
                ev = fq.get('expected_variation_percent', fq.get('avg_ci_width_percent', 0) / 2)
                st.metric("Expected Variation", f"\u00b1{ev:.1f}%", help="Half-width of confidence interval")
            with c4:
                st.metric("Forecast Change", f"{fq['forecast_change_percent']:+.1f}%",
                          help="OLS slope trend within the forecast window")
            with c5:
                fc_trend = fq.get('forecast_trend_label', active_forecast.get('trend_direction', 'N/A'))
                st.metric("Forecast Trend", fc_trend,
                          help="Direction derived from forecast slope (always matches Forecast Change sign)")

    # Forecast chart
    if active_forecast and 'error' not in active_forecast:
        st.subheader(f"🔮 {target_type} Forecast")

        forecast_df = pd.DataFrame({
            'Date': active_forecast.get('dates', []),
            'Forecast': active_forecast.get('avg_forecast', []),
            'Lower_CI': active_forecast.get('confidence_intervals', ([], []))[1],
            'Upper_CI': active_forecast.get('confidence_intervals', ([], []))[0]
        })

        # ── Safety net: ensure Forecast values are consistent with CI band ──────
        # If the avg_forecast values are implausibly small relative to the CI
        # midpoint (e.g. SARIMA diverged internally), derive the forecast line
        # from the CI midpoint so the chart always renders correctly.
        if not forecast_df.empty and 'Upper_CI' in forecast_df and 'Lower_CI' in forecast_df:
            ci_mid = (forecast_df['Upper_CI'] + forecast_df['Lower_CI']) / 2
            fc_abs_mean = forecast_df['Forecast'].abs().mean()
            ci_abs_mean = ci_mid.abs().mean()
            if ci_abs_mean > 0 and fc_abs_mean < 0.001 * ci_abs_mean:
                forecast_df['Forecast'] = ci_mid


        if not forecast_df.empty:
            fig = go.Figure()

            # Historical data
            hist_dates = active_forecast.get('historical_dates', [])
            hist_values = active_forecast.get('historical_values', [])
            if hist_dates and hist_values:
                hist_dates_clean = [pd.to_datetime(d) for d in hist_dates]
                hist_hover = f'Historical: {prefix}%{{y:,.2f}}{suffix}<extra></extra>' if prefix else f'Historical: %{{y:,.2f}}{suffix}<extra></extra>'
                fig.add_trace(go.Scatter(
                     x=list(hist_dates_clean),
                     y=list(hist_values),
                     name=f'Historical {target_type}',
                     mode='lines',
                     line=dict(color='#1f77b4', width=2),
                     hovertemplate=hist_hover
                ))

            # Transition / forecast-start vertical line
            if hist_dates:
                last_hist_date = pd.to_datetime(hist_dates[-1])
                fig.add_vline(x=str(last_hist_date), line_width=2, line_dash="dot",
                              line_color="gray")
                fig.add_annotation(x=str(last_hist_date), y=max(hist_values) if hist_values else 0,
                                   text="Forecast Start", showarrow=False,
                                   yshift=15, font=dict(color="gray", size=11))

            # Forecast line (distinct dashed red)
            fc_hover = f'Forecast: {prefix}%{{y:,.2f}}{suffix}<extra></extra>' if prefix else f'Forecast: %{{y:,.2f}}{suffix}<extra></extra>'
            fig.add_trace(go.Scatter(
                x=forecast_df['Date'].tolist(),
                y=forecast_df['Forecast'].tolist(),
                name='Forecast',
                mode='lines',
                line=dict(color='#d62728', dash='dash', width=2.5),
                hovertemplate=fc_hover
            ))

            # Shaded forecast confidence area
            fig.add_trace(go.Scatter(
                x=forecast_df['Date'].tolist() + forecast_df['Date'].tolist()[::-1],
                y=forecast_df['Upper_CI'].tolist() + forecast_df['Lower_CI'].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(214,39,40,0.08)',
                line=dict(color='rgba(255,255,255,0)'),
                name='Confidence Interval',
                hoverinfo='skip'
            ))

            # Upper / Lower CI dotted lines
            fig.add_trace(go.Scatter(
                x=forecast_df['Date'].tolist(),
                y=forecast_df['Upper_CI'].tolist(),
                mode='lines',
                line=dict(color='rgba(214,39,40,0.4)', width=1, dash='dot'),
                name='Upper CI',
                showlegend=False,
                hovertemplate=f'Upper CI: {prefix}%{{y:,.2f}}{suffix}<extra></extra>' if prefix else f'Upper CI: %{{y:,.2f}}{suffix}<extra></extra>'
            ))
            fig.add_trace(go.Scatter(
                x=forecast_df['Date'].tolist(),
                y=forecast_df['Lower_CI'].tolist(),
                mode='lines',
                line=dict(color='rgba(214,39,40,0.4)', width=1, dash='dot'),
                name='Lower CI',
                showlegend=False,
                hovertemplate=f'Lower CI: {prefix}%{{y:,.2f}}{suffix}<extra></extra>' if prefix else f'Lower CI: %{{y:,.2f}}{suffix}<extra></extra>'
            ))

            # Seasonality markers (peak / trough annotations)
            if trend_data:
                peak_month = trend_data.get('peak_month')
                low_month = trend_data.get('low_month')
                for label, month_str, color in [("Peak", peak_month, "green"), ("Trough", low_month, "orange")]:
                    if month_str and month_str != 'N/A':
                        try:
                            ts = pd.to_datetime(month_str)
                            if hist_dates:
                                hist_ts = [pd.to_datetime(d) for d in hist_dates]
                                closest = min(hist_ts, key=lambda d: abs(d - ts))
                                closest_str = str(closest)
                                fig.add_vline(x=closest_str, line_width=1, line_dash="dash",
                                              line_color=color, opacity=0.5)
                                fig.add_annotation(x=closest_str, y=max(hist_values) if hist_values else 0,
                                                   text=f"{label}", showarrow=False,
                                                   yshift=10, font=dict(color=color, size=10))
                        except Exception:
                            pass

            # Forecast change annotation in title
            fq = NLGReportGenerator._generate_forecast_quality(active_forecast)
            change_text = f" ({fq['forecast_change_percent']:+.1f}%)" if fq else ""
            fig.update_layout(
                title=f"{target_type} Forecast with Confidence Intervals{change_text}",
                xaxis_title="Date",
                yaxis_title=target_type,
                hovermode='x unified',
                yaxis=dict(
                    tickprefix=prefix,
                    ticksuffix=suffix,
                    tickformat=",.2s",  # SI prefix: 1.5M, 2.3K, etc. (issue #10)
                    title_font=dict(size=14),
                    tickfont=dict(size=12)
                ),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )

            st.plotly_chart(fig, use_container_width=True)

            # Forecast table
            st.subheader("Forecast Details")
            st.dataframe(forecast_df, use_container_width=True)

def display_nlg_report(report):
    """Display NLG report"""
    st.markdown("---")
    st.header("📝 AI-Generated Business Report")

    with st.container():
        st.text_area("Complete Analysis Report", report, height=600)

if __name__ == "__main__":
    main()
