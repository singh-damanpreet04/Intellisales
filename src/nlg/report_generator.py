"""
Natural Language Generation Module
Converts analysis results into human-readable business reports
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime

class NLGReportGenerator:
    """Generates natural language insights from sales analysis"""

    def __init__(self, audit_mode: bool = False):
        self.report_sections = []
        self.audit_mode = audit_mode

        # Columns where high concentration is often intentional and not inherently risky.
        # e.g., single-brand focus, gender skew in niche products, one-off events.
        # Avoid false business-risk assumptions for intentionally concentrated categories.
        self.BUSINESS_NORMAL_COLUMNS = {
            'brand_type', 'customer_gender', 'sales_event',
            'inventory_pressure', 'product_line', 'channel_type',
            'loyalty_tier', 'campaign_type'
        }

        # Derived or mathematically obvious columns that should not generate
        # strategic business insights because the relationship is tautological.
        self.DERIVED_COLUMNS = {
            'revenue', 'final_price', 'total_revenue',
            'sales_amount', 'calculated_sales'
        }

        # Lightweight semantic templates: convert raw categorical statistics into
        # executive-friendly business meaning.  Key = column name (lower-case).
        # Inner dict key = dominant category value (lower-case).
        # Used in both factor analysis and structured recommendations.
        self.BUSINESS_INTERPRETATIONS = {
            'sales_event': {
                'normal': "Most sales occur during regular business periods, suggesting stable baseline demand with limited promotional dependency.",
                'promotion': "Promotional events dominate the sales mix — validate whether this reflects a planned strategy or an over-reliance on discounts.",
                'holiday': "Holiday-driven purchasing is the primary sales driver — ensure inventory and marketing plans align with seasonal peaks.",
            },
            'inventory_pressure': {
                'low': "Inventory conditions appear operationally stable with limited stock pressure, supporting consistent fulfillment.",
                'high': "Elevated inventory pressure indicates potential stock constraints — review procurement lead times and safety-stock levels.",
                'medium': "Moderate inventory pressure suggests a balanced stock position; monitor for seasonal demand spikes.",
            },
            'customer_gender': {
                'male': "Male customers represent the majority segment — assess whether assortment and messaging reflect this demographic concentration.",
                'female': "Female customers represent the majority segment — assess whether assortment and messaging reflect this demographic concentration.",
            },
            'brand_type': {
                'premium': "Premium-brand concentration indicates a positioning strategy focused on higher-margin, higher-ASP products.",
                'standard': "Standard-brand concentration suggests a volume-oriented assortment; evaluate margin mix against growth goals.",
            },
            'channel_type': {
                'online': "Online channel dominance signals digital-first demand; invest in e-commerce conversion and fulfillment reliability.",
                'offline': "Store-based channel dominance indicates strong physical retail presence; optimize in-store experience and local inventory.",
                'retail': "Retail channel concentration is typical for traditional distribution — explore digital expansion to diversify reach.",
            },
        }

        # Normalized-key variants so templates still apply when datasets use
        # naming differences (spaces/underscores/hyphens/casing).
        self._BUSINESS_NORMAL_COLUMNS_NORM = {
            str(c).lower().replace('_', '').replace(' ', '').replace('-', '')
            for c in self.BUSINESS_NORMAL_COLUMNS
        }
        self._BUSINESS_INTERPRETATIONS_NORM = {
            str(col).lower().replace('_', '').replace(' ', '').replace('-', ''): mapping
            for col, mapping in self.BUSINESS_INTERPRETATIONS.items()
            if isinstance(mapping, dict)
        }

    @staticmethod
    def _clean_feature_name(name: str) -> str:
        """Convert pipeline feature names to readable labels.
        num__base_price -> Base Price
        cat__zone_North -> Zone: North
        """
        clean = name
        if clean.startswith('num__'):
            clean = clean[5:]
        elif clean.startswith('cat__'):
            clean = clean[5:]
        clean = clean.replace('_', ' ').title()
        if ' ' in clean and len(clean.split(' ')) == 2:
            parts = clean.split(' ')
            if parts[1].lower() not in ('id', 'code', 'no', 'number', 'pct', 'usd', 'price', 'rate'):
                clean = f"{parts[0]}: {parts[1]}"
        return clean

    @staticmethod
    def _generate_forecast_quality(forecast_results: Dict) -> Dict:
        """Compute forecast quality metrics: MAPE, volatility, confidence score."""
        if not forecast_results or 'error' in forecast_results:
            return {}
        
        # Consume pre-calculated metrics directly if available to ensure single source of truth
        if 'forecast_change_percent' in forecast_results and 'confidence_score' in forecast_results:
            return {
                'volatility_percent': forecast_results.get('volatility_percent', 0.0),
                'avg_ci_width_percent': forecast_results.get('avg_ci_width_percent', 0.0),
                'expected_variation_percent': forecast_results.get('expected_variation_percent',
                    round(forecast_results.get('avg_ci_width_percent', 0.0) / 2.0, 1)),
                'confidence_score': forecast_results.get('confidence_score', 0.0),
                'confidence_label': forecast_results.get('confidence_label', 'Medium'),
                'forecast_change_percent': forecast_results.get('forecast_change_percent', 0.0),
                'forecast_trend_label': forecast_results.get('forecast_trend_label',
                    forecast_results.get('trend_direction', 'N/A')),
            }


        forecasts = forecast_results.get('avg_forecast', [])
        upper, lower = forecast_results.get('confidence_intervals', ([], []))
        if not forecasts:
            return {}

        mean_fc = np.mean(forecasts)
        std_fc = np.std(forecasts)
        volatility = (std_fc / mean_fc * 100) if mean_fc != 0 else 0

        ci_widths = []
        for i in range(len(forecasts)):
            if i < len(upper) and i < len(lower):
                width = upper[i] - lower[i]
                ci_widths.append((width / forecasts[i] * 100) if forecasts[i] != 0 else 0)
        avg_ci_pct = np.mean(ci_widths) if ci_widths else 0

        confidence = max(0, 100 - avg_ci_pct - volatility)
        confidence_label = 'High' if confidence > 75 else 'Medium' if confidence > 40 else 'Low'
        change_pct = ((forecasts[-1] - forecasts[0]) / abs(forecasts[0]) * 100) if forecasts[0] != 0 else 0

        return {
            'volatility_percent': round(volatility, 2),
            'avg_ci_width_percent': round(avg_ci_pct, 2),
            'confidence_score': round(confidence, 1),
            'confidence_label': confidence_label,
            'forecast_change_percent': round(change_pct, 2)
        }

    @staticmethod
    def _generate_business_kpis(df: pd.DataFrame, eda_results: Dict, target_col: Optional[str] = None) -> List[str]:
        """Generate business-level KPI bullets from available data."""
        kpis = []
        if not target_col or target_col not in df.columns:
            return kpis

        # 1. Average Order Value (AOV) / Average Transaction Value (ATV) - AUD-3.1
        # Normalize and scan for common order identifiers: order_id, order number, invoice_no, invoice_number, transaction_no, bill_id, receipt_id, purchase_id
        order_col = None
        order_keywords = {'orderid', 'ordernumber', 'invoiceno', 'invoicenumber', 'transactionno', 'billid', 'receiptid', 'purchaseid'}
        
        for col in df.columns:
            norm_col = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            if norm_col in order_keywords:
                order_col = col
                break
                
        if order_col:
            unique_orders = df[order_col].nunique()
            if unique_orders > 0:
                aov = df[target_col].sum() / unique_orders
                kpis.append(f"Average Order Value (AOV): {aov:,.2f}")
            else:
                aov = df[target_col].mean()
                kpis.append(f"Average Transaction Value (ATV): {aov:,.2f}")
        else:
            # Fall back to Average Transaction Value (ATV) using row-level mean
            aov = df[target_col].mean()
            kpis.append(f"Average Transaction Value (ATV): {aov:,.2f}")

        ts = eda_results.get('time_series_analysis', {})
        
        # 2. Growth Label - AUD-3.3
        # Replace "Monthly Revenue Growth" with "Recent 6-Month Trend Growth"
        if 'recent_growth_percent' in ts:
            kpis.append(f"Recent 6-Month Trend Growth: {ts['recent_growth_percent']:+.1f}%")

        if 'peak_month' in ts:
            kpis.append(f"Peak Sales Month: {ts['peak_month']} (Value: {ts.get('peak_month_value', 0):,.2f})")
        if 'low_month' in ts:
            kpis.append(f"Worst Sales Month: {ts['low_month']} (Value: {ts.get('low_month_value', 0):,.2f})")

        # 3. Volatility Metric - AUD-3.2 (CV of Monthly Sales as Version 1)
        # Add comments indicating that a future enhancement may use trend-adjusted volatility or MoM growth volatility.
        # Ensure division-by-zero and short-series safeguards remain in place.
        monthly_sales = ts.get('monthly_trends', ts.get('monthly_sales', {}))
        if monthly_sales and isinstance(monthly_sales, dict):
            vals = list(monthly_sales.values())
            if len(vals) >= 2:
                mean_val = np.mean(vals)
                std_val = np.std(vals)
                # Volatility Version 1: Coefficient of Variation (CV) of Monthly Sales.
                # Future Enhancement Note: Future versions may detrend the series to compute
                # Trend-Adjusted Coefficient of Variation (TACV) or calculate standard deviation of MoM growth rates.
                vol = (std_val / mean_val * 100.0) if mean_val != 0 else 0.0
                label = 'High' if vol > 20 else 'Moderate' if vol > 5 else 'Low'
                kpis.append(f"Revenue Volatility: {label} (Coefficient of Variation = {vol:.1f}%)")
            else:
                kpis.append("Revenue Volatility: Low (Insufficient data periods for CV)")
        else:
            kpis.append("Revenue Volatility: Low (No monthly trends available)")

        # Discount Dependency
        disc_col = None
        for c in df.columns:
            if any(k in c.lower() for k in ('discount', 'disc')):
                disc_col = c
                break
        if disc_col and pd.api.types.is_numeric_dtype(df[disc_col]):
            disc_corr = df[disc_col].corr(df[target_col])
            if not pd.isna(disc_corr):
                dep = 'High' if abs(disc_corr) > 0.5 else 'Moderate' if abs(disc_corr) > 0.2 else 'Low'
                kpis.append(f"Discount Dependency: {dep} (correlation = {disc_corr:.2f})")

        return kpis

    def generate_executive_summary(self, df: pd.DataFrame, eda_results: Dict,
                                   model_results: Dict, forecast_results: Dict,
                                   target_col: Optional[str] = None) -> str:
        """Generate executive summary report"""
        sections = []

        # Header
        sections.append("=" * 80)
        sections.append("                    INTELLISALES - AI SALES ANALYSIS REPORT")
        sections.append("=" * 80)
        sections.append(f"\nGenerated on: {datetime.now().strftime('%B %d, %Y at %H:%M')}")
        sections.append(f"Dataset: {len(df)} records, {len(df.columns)} variables")

        # Executive Summary
        sections.append("\n" + "=" * 80)
        sections.append("1. EXECUTIVE SUMMARY")
        sections.append("=" * 80)

        # Data Quality
        if 'data_quality' in eda_results:
            quality = eda_results['data_quality']
            sections.append(f"\n📊 Data Quality:")
            sections.append(f"   • Duplicate rows: {quality.get('duplicate_rows', 0)}")
            sections.append(f"   • Data issues: {len(quality.get('data_issues', []))}")

        # Business KPIs
        kpis = self._generate_business_kpis(df, eda_results, target_col)
        if kpis:
            sections.append(f"\n💼 Business KPIs:")
            for kpi in kpis:
                sections.append(f"   • {kpi}")

        # Key Insights
        if 'key_insights' in eda_results:
            sections.append(f"\n🎯 Key Insights:")
            for insight in eda_results['key_insights'][:5]:
                sections.append(f"   • {insight}")

        # Model Performance
        if model_results:
            sections.append(f"\n🤖 Model Performance:")
            best_model = max(model_results.keys(), key=lambda k: model_results[k]['test_r2'])
            sections.append(f"   • Best Model: {best_model}")
            sections.append(f"   • Test R2 Score: {model_results[best_model]['test_r2']:.4f}")
            sections.append(f"   • Test RMSE: {model_results[best_model]['test_rmse']:,.2f}")
            sections.append(f"   • Test MAE: {model_results[best_model]['test_mae']:,.2f}")

        # Forecast Summary
        insight_mode = forecast_results.get('insight_mode') if isinstance(forecast_results, dict) else None
        if insight_mode in ('season', 'month'):
            sections.append("\n🗓️ Seasonal Business Insights:")
            sections.append(
                "   • Chronological forecasting is unavailable because the dataset does not contain continuous time-series history. "
                "Seasonal business intelligence has been generated instead."
            )
            if insight_mode == 'season':
                best = forecast_results.get('best_season', 'N/A')
                worst = forecast_results.get('worst_season', 'N/A')
                label = forecast_results.get('seasonality_label')
                strength = forecast_results.get('seasonality_strength', 0)
                strength_txt = f"{strength:.1f}%" + (f" ({label})" if label else "")
                sections.append(f"   • {best} historically demonstrates the strongest demand concentration")
                sections.append(f"   • {worst} historically shows softer demand relative to other seasons")
                sections.append(f"   • Seasonality strength: {strength_txt}")
            elif insight_mode == 'month':
                sections.append(f"   • Best month (historical): {forecast_results.get('best_month', 'N/A')}")
                sections.append(f"   • Weakest month (historical): {forecast_results.get('worst_month', 'N/A')}")
                sections.append(f"   • Monthly variability score: {forecast_results.get('volatility_score', 0):.1f}%")
        elif forecast_results and 'error' not in forecast_results:
            sections.append(f"\n📈 Forecast Summary:")
            sections.append(f"   • Forecast periods: {len(forecast_results.get('dates', []))}")
            sections.append(f"   • Next period prediction: {forecast_results.get('avg_forecast', [0])[0]:,.2f}")
            sections.append(f"   • Trend direction: {forecast_results.get('trend_direction', 'Unknown')}")
            fq = self._generate_forecast_quality(forecast_results)
            if fq:
                sections.append(f"   • Forecast Confidence: {fq['confidence_label']} (Score: {fq['confidence_score']}/100)")
                sections.append(f"   • Expected Variation Range: ±{fq['avg_ci_width_percent']:.1f}%")
                sections.append(f"   • Forecast Change: {fq['forecast_change_percent']:+.1f}%")

        # Trend Analysis
        if 'time_series_analysis' in eda_results:
            ts_data = eda_results['time_series_analysis']
            sections.append(f"\n📊 Sales Trend:")

            # Render Multi-Horizon Trend Framework if present
            if 'long_term_trend' in ts_data:
                sections.append(f"   • Multi-Horizon Trends:")
                sections.append(f"     - Long-Term Trend: {ts_data['long_term_trend']} (Confidence: {ts_data.get('long_term_confidence', 'Low')})")
                sections.append(f"     - Recent Trend: {ts_data['recent_trend']} (Confidence: {ts_data.get('recent_confidence', 'Low')})")
                sections.append(f"     - Expected Trend: {ts_data['expected_trend']} (Confidence: {ts_data.get('expected_confidence', 'Low')})")
                sections.append(f"     - Interpretation: {ts_data.get('business_interpretation', '')}")
            else:
                # Report recent trend (what matters for decisions)
                if 'recent_growth_percent' in ts_data:
                    recent = ts_data['recent_growth_percent']
                    overall = ts_data.get('total_growth_percent', 0)
                    recent_dir = "growing" if recent > 2 else "declining" if recent < -2 else "stable"
                    sections.append(f"   • Recent trend (last 6 months): {recent_dir} at {abs(recent):.1f}%")
                    sections.append(f"   • Overall period growth: {overall:+.1f}%")
                elif 'total_growth_percent' in ts_data:
                    growth = ts_data['total_growth_percent']
                    direction = "grew" if growth > 0 else "declined"
                    sections.append(f"   • Overall sales {direction} by {abs(growth):.1f}% during the period")

            sections.append(f"   • Peak month: {ts_data.get('peak_month', 'N/A')} (value: {ts_data.get('peak_month_value', 0):,.2f})")
            sections.append(f"   • Lowest month: {ts_data.get('low_month', 'N/A')} (value: {ts_data.get('low_month_value', 0):,.2f})")
            if 'peak_quarter' in ts_data:
                sections.append(f"   • Peak quarter: {ts_data.get('peak_quarter', 'N/A')} (value: {ts_data.get('peak_quarter_value', 0):,.2f})")
            if 'low_quarter' in ts_data:
                sections.append(f"   • Lowest quarter: {ts_data.get('low_quarter', 'N/A')} (value: {ts_data.get('low_quarter_value', 0):,.2f})")

        # Correlation Insights (with cleaned names and safe wording)
        if 'bivariate_analysis' in eda_results:
            bivariate = eda_results['bivariate_analysis']
            if 'target_correlations' in bivariate:
                correlations = bivariate['target_correlations']
                if correlations:
                    # Filter out derived columns first
                    non_derived = {
                        k: v for k, v in correlations.items()
                        if not any(d in k.lower() for d in self.DERIVED_COLUMNS)
                    }
                    if non_derived:
                        strongest = list(non_derived.keys())[0]
                        corr_val = non_derived[strongest]
                        abs_corr = abs(corr_val)
                        if abs_corr >= 0.30:
                            classification = (
                                'Strong' if abs_corr >= 0.70 else
                                'Moderate' if abs_corr >= 0.50 else
                                'Weak'
                            )
                            clean_name = self._clean_feature_name(strongest)
                            sections.append(f"\n🔗 Factor Analysis:")
                            sections.append(f"   • Strongest statistical association: {clean_name} (r={corr_val:.3f}, {classification.lower()} association)")
                            sections.append(f"     This factor has a {classification.lower()} statistical relationship to the target — investigate the")
                            sections.append(f"     underlying business relationship before treating it as a lever.")
                        else:
                            sections.append(f"\n🔗 Factor Analysis:")
                            sections.append("   • No statistically meaningful correlations detected.")
                    else:
                        sections.append(f"\n🔗 Factor Analysis:")
                        sections.append("   • No statistically meaningful correlations detected.")
                else:
                    sections.append(f"\n🔗 Factor Analysis:")
                    sections.append("   • No statistically meaningful correlations detected.")

        # Recommendations (structured and safe wording)
        sections.append(f"\n💡 Key Recommendations:")
        structured = self._generate_structured_recommendations(eda_results, model_results, forecast_results, df=df, target_col=target_col)
        for line in structured.split('\n'):
            line = line.strip()
            if line.startswith('•') and len(line) < 200:
                sections.append(f"   {line}")

        sections.append("\n" + "=" * 80)
        sections.append("                    END OF EXECUTIVE SUMMARY")
        sections.append("=" * 80)

        return "\n".join(sections)

    def generate_detailed_analysis_report(self, eda_results: Dict) -> str:
        """Generate detailed analysis report"""
        sections = []

        sections.append("\n" + "=" * 80)
        sections.append("2. DETAILED ANALYSIS")
        sections.append("=" * 80)

        # Univariate Analysis
        if 'univariate_analysis' in eda_results:
            sections.append(f"\n📊 Variable Analysis:")
            for var, stats in eda_results['univariate_analysis'].items():
                if 'distribution' in stats:
                    dist = stats['distribution']
                    sections.append(f"\n   {var}:")
                    sections.append(f"      • Mean: {dist.get('mean', 0):,.2f}")
                    sections.append(f"      • Std: {dist.get('std', 0):,.2f}")
                    sections.append(f"      • Range: {dist.get('min', 0):,.2f} - {dist.get('max', 0):,.2f}")

        # Correlation Analysis
        if 'correlation_analysis' in eda_results:
            corr = eda_results['correlation_analysis']
            if 'highly_correlated_pairs' in corr:
                sections.append(f"\n🔗 Highly Correlated Variables:")
                for pair in corr['highly_correlated_pairs'][:5]:
                    sections.append(f"   • {pair['var1']} ↔ {pair['var2']}: {pair['correlation']:.3f}")

        # Categorical Analysis
        if 'categorical_analysis' in eda_results:
            sections.append(f"\n📋 Categorical Variables:")
            for cat, info in eda_results['categorical_analysis'].items():
                sections.append(f"   • {cat}: {info.get('unique_count', 0)} unique values")
                if 'mode' in info:
                    sections.append(f"      Most common: {info['mode']} ({info.get('mode_percentage', 0):.1f}%)")

        return "\n".join(sections)

    def generate_factor_analysis_report(self, df: pd.DataFrame, feature_importance: Dict,
                                          target_col: Optional[str] = None) -> str:
        """Generate factor analysis report explaining what drives sales.

        Args:
            df: Processed dataframe.
            feature_importance: Dict of {feature_name: importance_percent}.
            target_col: Explicit target column name. If None, falls back to first numeric column.
        """
        sections = []

        sections.append("\n" + "=" * 80)
        sections.append("3. FACTOR ANALYSIS - WHAT DRIVES SALES")
        sections.append("=" * 80)

        # Resolve target column explicitly
        if target_col is None or target_col not in df.columns:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            target_col = numeric_cols[0] if len(numeric_cols) > 0 else None
            if target_col:
                sections.append(f"\n[NOTE] No explicit target passed; using '{target_col}' for category analysis.")

        if not feature_importance:
            sections.append("\n⚠️ Feature importance not available for the selected model.")
            return "\n".join(sections)

        # --- FEATURE IMPORTANCE TABLE ---
        # Filter negligible feature importances (< 0.5%) to reduce noise and improve readability.
        sorted_features_all = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        sorted_features = [(f, v) for f, v in sorted_features_all if v >= 0.5]

        # Detect and annotate derived / mathematically obvious drivers
        # so executives understand why a variable ranks highly without being misled.
        derived_mentioned = False

        sections.append(f"\n🎯 Top Factors Affecting Sales Performance:")
        display_count = 0
        for i, (feature, importance) in enumerate(sorted_features, 1):
            if display_count >= 10:
                break
            clean = self._clean_feature_name(feature)
            # Skip mathematically obvious variables from strategic top-list,
            # but list them in a technical note.
            if any(d in feature.lower() for d in self.DERIVED_COLUMNS):
                if not derived_mentioned:
                    sections.append(f"   [Technical] {clean} ({importance:.2f}%) — excluded from strategic interpretation because it is mathematically related to the target variable.")
                    derived_mentioned = True
                continue
            sections.append(f"   {display_count + 1}. {clean}: {importance:.2f}% relative model importance")
            display_count += 1

        # --- BUSINESS INTERPRETATION ---
        # Choose the top NON-derived feature for the strategic narrative.
        top_strategic = None
        for feature, importance in sorted_features_all:
            if any(d in feature.lower() for d in self.DERIVED_COLUMNS):
                continue
            if importance >= 0.5:
                top_strategic = (feature, importance)
                break

        sections.append(f"\n💡 Business Interpretation:")
        if top_strategic:
            top_feature_raw, top_imp = top_strategic
            top_feature = self._clean_feature_name(top_feature_raw)
            sections.append(
                f"   • '{top_feature}' is the leading business driver "
                f"({top_imp:.2f}% relative model importance).  Investigate whether this "
                f"reflects a controllable lever (e.g., pricing, marketing spend) or a "
                f"structural market condition before allocating resources against it."
            )
        elif derived_mentioned:
            sections.append(
                "   • The highest-ranked features are mathematically related to the target. "
                "Focus on non-derived drivers below for actionable business insights."
            )
        else:
            sections.append(
                "   • No single factor dominates; performance appears driven by a "
                "combination of variables.  Consider multivariate experiments to isolate relative model importance."
            )

        # --- CATEGORICAL FEATURE IMPORTANCE ANALYSIS ---
        # Use semantic BUSINESS_INTERPRETATIONS where available to avoid raw-stats dump.
        id_keywords = {
            'customerid', 'orderid', 'billno', 'invoiceno', 'transactionid', 
            'invoiceid', 'receiptid', 'purchaseid', 'billid', 'transactionno', 
            'customer_id', 'order_id', 'bill_no', 'invoice_no', 'transaction_id'
        }
        raw_cat_cols = df.select_dtypes(include=['object', 'category']).columns
        cat_cols = []
        for col in raw_cat_cols:
            col_norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            is_id = any(k in col_norm for k in id_keywords)
            is_high_card = df[col].nunique() / len(df) > 0.95 and len(df) > 5
            if not is_id and not is_high_card:
                cat_cols.append(col)

        if target_col and len(cat_cols) > 0:
            sections.append(f"\n📊 Category Feature Importance Analysis (Target: {target_col}):")
            for col in cat_cols[:3]:
                if df[col].nunique() < 20:
                    try:
                        avg_by_cat = df.groupby(col)[target_col].mean()
                        sum_by_cat = df.groupby(col)[target_col].sum()
                        
                        if len(avg_by_cat) > 0 and len(sum_by_cat) > 0:
                            best_mean_cat = avg_by_cat.idxmax()
                            best_sum_cat = sum_by_cat.idxmax()
                            
                            best_mean_val = avg_by_cat.max()
                            best_sum_val = sum_by_cat.max()

                            col_lower = col.lower()
                            col_key = col_lower.replace('_', '').replace(' ', '').replace('-', '')
                            
                            sections.append(f"   • {col.title()}:")
                            sections.append(f"     - Highest Total Contribution (SUM): '{best_sum_cat}' with {best_sum_val:,.2f} total")
                            sections.append(f"     - Highest Average Transaction Value (MEAN): '{best_mean_cat}' with {best_mean_val:,.2f} average")
                            
                            # Prefer semantic business interpretation based on dominant category (by total sum)
                            best_cat_lower = str(best_sum_cat).lower()
                            semantic = None
                            mapping = self._BUSINESS_INTERPRETATIONS_NORM.get(col_key)
                            if isinstance(mapping, dict):
                                semantic = mapping.get(best_cat_lower)
                            if semantic:
                                sections.append(f"     - Insight: {semantic}")
                    except Exception as e:
                        logger.debug("Category analysis failed for %s: %s", col, e)
                        continue

        return "\n".join(sections)

    def generate_forecast_report(self, forecast_results: Dict) -> str:
        """Generate forecast analysis report"""
        sections = []

        insight_mode = forecast_results.get('insight_mode') if isinstance(forecast_results, dict) else None

        sections.append("\n" + "=" * 80)
        sections.append("4. SEASONAL BUSINESS INSIGHTS" if insight_mode in ('season', 'month') else "4. SALES FORECAST")
        sections.append("=" * 80)

        # Fallback insight mode for datasets without a true chronological index.
        # Business output rule: avoid 'forecast' wording when time ordering cannot be inferred.
        if insight_mode in ('season', 'month'):
            sections.append(
                "\nChronological forecasting is unavailable because the dataset does not contain continuous time-series history. "
                "Seasonal business intelligence has been generated instead."
            )

            outlook = forecast_results.get('business_outlook')
            if outlook:
                sections.append(f"\n• {outlook}")

            if insight_mode == 'season':
                best = forecast_results.get('best_season', 'N/A')
                worst = forecast_results.get('worst_season', 'N/A')
                strength = forecast_results.get('seasonality_strength', 0)
                label = forecast_results.get('seasonality_label')
                strength_txt = f"{strength:.1f}%" + (f" ({label})" if label else "")
                sections.append(f"\n• {best} historically demonstrates the strongest demand concentration.")
                sections.append(f"• {worst} historically shows softer demand relative to other seasons.")
                sections.append(f"• Seasonality strength: {strength_txt}")

                ranking = forecast_results.get('season_ranking', {})
                if isinstance(ranking, dict) and ranking:
                    sections.append("\nSeason demand distribution:")
                    for k, v in list(ranking.items())[:6]:
                        sections.append(f"   • {k}: {v:,.2f}")

                warn = forecast_results.get('cyclical_mode_warning')
                if warn:
                    sections.append(f"\n[NOTE] {warn}")
                    cyc = forecast_results.get('cyclical_outlook_percent_by_season', {})
                    if isinstance(cyc, dict) and cyc:
                        sections.append("\nCyclical outlook (directional):")
                        for k, v in list(cyc.items())[:6]:
                            sections.append(f"   • {k}: {v:+.2f}% across available years")

                sections.append("\nOperational planning suggestions:")
                sections.append("   • Align inventory and staffing to historically stronger demand seasons")
                sections.append("   • Time major campaigns ahead of peak seasons; protect margin in weaker seasons")

                return "\n".join(sections)

            if insight_mode == 'month':
                sections.append(f"\n• Best month: {forecast_results.get('best_month', 'N/A')}")
                sections.append(f"• Weakest month: {forecast_results.get('worst_month', 'N/A')}")
                sections.append(f"• Monthly volatility score: {forecast_results.get('volatility_score', 0):.1f}%")

                ranking = forecast_results.get('month_ranking', {})
                if isinstance(ranking, dict) and ranking:
                    sections.append("\nMonth performance ranking:")
                    for k, v in list(ranking.items())[:6]:
                        sections.append(f"   • Month {k}: {v:,.2f}")

                sections.append("\nCyclical demand observations:")
                sections.append("   • Use month rankings to plan promotions, inventory, and capacity")
                sections.append("   • A true future outlook requires year-level chronology")

                return "\n".join(sections)

        if not forecast_results or 'error' in forecast_results:
            sections.append("\n⚠️ Forecast data not available.")
            return "\n".join(sections)

        # Actual forecast direction from the values
        forecast_dir = forecast_results.get('trend_direction', 'Stable / Flat')
        forecast_desc = {
            'Increasing': "Sales are projected to INCREASE over the forecast horizon",
            'Decreasing': "Sales are projected to DECLINE over the forecast horizon — attention needed",
            'Stable / Flat': "Sales are projected to remain STABLE with minor fluctuations"
        }.get(forecast_dir, "Sales trend is uncertain")

        sections.append(f"\n📈 Forecast Direction: {forecast_dir}")
        sections.append(f"   • {forecast_desc}")

        dates = forecast_results.get('dates', [])
        forecasts = forecast_results.get('avg_forecast', [])

        sections.append(f"\n📈 Sales Forecast for Next {len(dates)} Periods:")
        sections.append(f"\n   {'Period':<20} {'Forecast':<15} {'Lower CI':<15} {'Upper CI':<15}")
        sections.append(f"   {'-'*20} {'-'*15} {'-'*15} {'-'*15}")

        upper_ci, lower_ci = forecast_results.get('confidence_intervals', ([], []))

        for i in range(min(len(dates), len(forecasts))):
            date_str = pd.Timestamp(dates[i]).strftime('%Y-%m-%d')
            forecast_val = forecasts[i]
            lower = lower_ci[i] if i < len(lower_ci) else forecast_val * 0.9
            upper = upper_ci[i] if i < len(upper_ci) else forecast_val * 1.1

            sections.append(f"   {date_str:<20} {forecast_val:>14,.2f} {lower:>14,.2f} {upper:>14,.2f}")

        # Trend interpretation — uses actual forecast direction, not just slope
        if forecast_dir == 'Increasing':
            sections.append(f"\n📊 Trend Analysis: Sales are projected to INCREASE")
            sections.append(f"   • Growth momentum continues — ensure capacity and inventory")
        elif forecast_dir == 'Decreasing':
            sections.append(f"\n📊 Trend Analysis: Sales are projected to DECLINE")
            sections.append(f"   • ⚠️ Attention needed to investigate causes and plan recovery")
        else:
            sections.append(f"\n📊 Trend Analysis: Sales are projected to STABILIZE")
            sections.append(f"   • Focus on efficiency and margin improvement")

        return "\n".join(sections)

    def _generate_structured_recommendations(self, eda_results: Dict, model_results: Dict,
                                             forecast_results: Dict, df: Optional[pd.DataFrame] = None,
                                             target_col: Optional[str] = None) -> str:
        """Generate structured business report with actionable, decision-oriented
        recommendations organized into risk alerts, opportunities, operational
        actions, and strategic actions. Uses safe wording."""
        risk_alerts = []
        opportunities = []
        operational = []
        strategic = []

        # --- TREND-BASED SIGNALS ---
        recent_growth = None
        trend_dir = None
        ts = eda_results.get('time_series_analysis', {})
        if ts:
            recent_growth = ts.get('recent_growth_percent', ts.get('total_growth_percent', 0))
            trend_dir = ts.get('trend_direction', 'Stable / Flat')

        forecast_dir = forecast_results.get('trend_direction', 'Stable / Flat') if forecast_results else 'Stable / Flat'

        # Check if continuous time-series exists
        insight_mode = forecast_results.get('insight_mode') if isinstance(forecast_results, dict) else None
        has_time_series = (
            isinstance(forecast_results, dict)
            and forecast_results.get('model') not in ('N/A', None, 'N/A Model')
            and 'dates' in forecast_results
            and len(forecast_results['dates']) > 0
            and insight_mode not in ('season', 'month')
        )

        if has_time_series:
            # Separate historical growth evaluation from forecast/trend direction logic
            if recent_growth is not None:
                if recent_growth < 0:
                    risk_alerts.append(f"Recent historical growth is {abs(recent_growth):.1f}% negative — model budgets conservatively [Metric: recent_growth_percent | Trigger: Negative recent growth | Confidence: High]")
                else:
                    opportunities.append(f"Recent historical growth remains positive at {recent_growth:+.1f}% — build on this baseline [Metric: recent_growth_percent | Trigger: Positive recent growth | Confidence: High]")

            if trend_dir == 'Downward' or forecast_dir == 'Decreasing':
                risk_alerts.append("Sales trend is declining — investigate root causes (seasonal, competitive, or structural) [Metric: trend_direction | Trigger: Downward trend / Decreasing forecast | Confidence: High]")
                strategic.append("Review pricing strategy and competitive positioning [Metric: trend_direction | Trigger: Downward trend / Decreasing forecast | Confidence: Medium]")
                operational.append("Run targeted promotions or customer retention campaigns [Metric: trend_direction | Trigger: Downward trend / Decreasing forecast | Confidence: Medium]")
            elif trend_dir == 'Upward' or forecast_dir == 'Increasing':
                if recent_growth and recent_growth > 20:
                    opportunities.append("Strong growth momentum (>20%) — ensure supply chain and inventory capacity [Metric: recent_growth_percent | Trigger: Upward trend / Increasing forecast (>20%) | Confidence: High]")
                    strategic.append("Explore expansion opportunities while demand signals remain positive [Metric: recent_growth_percent | Trigger: Upward trend / Increasing forecast (>20%) | Confidence: Medium]")
                elif recent_growth and recent_growth > 2:
                    opportunities.append(f"Moderate growth ({recent_growth:.1f}%) — maintain trajectory with incremental optimization [Metric: recent_growth_percent | Trigger: Upward trend / Increasing forecast (>2%) | Confidence: High]")
                    operational.append("Focus on customer acquisition to sustain momentum [Metric: recent_growth_percent | Trigger: Upward trend / Increasing forecast (>2%) | Confidence: Medium]")
                else:
                    opportunities.append("Forecast suggests growth but recent momentum is modest — test targeted campaigns [Metric: recent_growth_percent | Trigger: Upward trend / Increasing forecast (modest) | Confidence: Medium]")
            elif 'Stable' in forecast_dir:
                operational.append("Revenue growth is stabilizing — focus on improving margins, retention, and operational efficiency [Metric: forecast_direction | Trigger: Stable forecast | Confidence: High]")
                strategic.append("Test new channels, promotions, or product variants to detect demand shifts [Metric: forecast_direction | Trigger: Stable forecast | Confidence: Medium]")
            else:
                operational.append("Sales are flat — focus on margin improvement and operational efficiency [Metric: forecast_direction | Trigger: Flat forecast | Confidence: High]")
                strategic.append("Test new channels, promotions, or product variants to detect demand shifts [Metric: forecast_direction | Trigger: Flat forecast | Confidence: Medium]")

        # --- SEASONALITY (actionable) ---
        if 'seasonal_patterns' in ts and ts.get('seasonal_patterns'):
            sp = ts['seasonal_patterns']
            if len(sp) > 1:
                best_month = max(sp, key=sp.get)
                worst_month = min(sp, key=sp.get)
                operational.append(
                    f"Increase inventory and marketing spend before month {best_month} peak season. "
                    f"Reduce procurement before month {worst_month} slowdown. [Metric: seasonal_patterns | Trigger: Seasonal peak/low months | Confidence: High]"
                )

        # --- DATA QUALITY SIGNALS ---
        if 'data_quality' in eda_results:
            dq = eda_results['data_quality']
            dup_pct = dq.get('duplicate_percentage', 0)
            if dup_pct > 5:
                risk_alerts.append(f"High duplicates ({dup_pct:.1f}%) detected — clean data pipeline to improve analysis accuracy [Metric: duplicate_percentage | Trigger: Duplicates > 5% | Confidence: High]")
            issues = dq.get('data_issues', [])
            if len(issues) > 3:
                risk_alerts.append("Multiple data quality issues detected — prioritize data governance [Metric: data_issues | Trigger: Multi-issues > 3 | Confidence: High]")

        # --- OUTLIER SIGNALS (Task 5E Outlier Narrative Hardening) ---
        if 'outlier_analysis' in eda_results:
            outlier_data = eda_results['outlier_analysis']
            outlier_cols = [col for col, info in outlier_data.items() if info.get('outlier_percentage', 0) > 5]
            if outlier_cols:
                risk_alerts.append(f"High outliers in {', '.join(outlier_cols[:3])} — review whether detected outliers represent data quality issues or genuine business events. [Metric: outlier_percentage | Trigger: Outliers > 5% | Confidence: High]")

        # --- CORRELATION / FEATURE SIGNALS (Task 5E Correlation Gating) ---
        if 'bivariate_analysis' in eda_results:
            biv = eda_results.get('bivariate_analysis', {})
            if not isinstance(biv, dict):
                biv = {}
            corrs = biv.get('target_correlations', {})
            if isinstance(corrs, dict):
                # Filter out mathematically obvious / derived relationships
                # and apply correlation threshold >= 0.30
                strong_corrs = {
                    k: v for k, v in corrs.items()
                    if abs(v) >= 0.30 and not any(d in k.lower() for d in self.DERIVED_COLUMNS)
                }
                if strong_corrs:
                    top_feature = list(strong_corrs.keys())[0]
                    corr_val = strong_corrs[top_feature]
                    abs_corr = abs(corr_val)
                    classification = (
                        'Strong' if abs_corr >= 0.70 else
                        'Moderate' if abs_corr >= 0.50 else
                        'Weak'
                    )
                    clean_feat = self._clean_feature_name(top_feature)
                    if any(k in top_feature.lower() for k in ('discount', 'disc')):
                        opportunities.append(
                            f"Discount intensity ({clean_feat}) has a {classification.lower()} correlation with sales changes (r={corr_val:.2f}). "
                            f"Test controlled discount campaigns in high-performing regions. [Metric: target_correlations | Trigger: Strong discount correlation (r >= 0.3) | Confidence: High]"
                        )
                    elif any(k in top_feature.lower() for k in ('price', 'unit_price')):
                        strategic.append(
                            f"{clean_feat} has a {classification.lower()} association with revenue (r={corr_val:.2f}). "
                            f"Review pricing elasticity and consider dynamic pricing experiments. [Metric: target_correlations | Trigger: Strong price correlation (r >= 0.3) | Confidence: High]"
                        )
                    else:
                        opportunities.append(
                            f"{clean_feat} has a {classification.lower()} association with the target (r={corr_val:.2f}) — "
                            f"explore whether this relationship is causal or structural before acting on it. [Metric: target_correlations | Trigger: Strong correlation (r >= 0.3) | Confidence: Medium]"
                        )
                else:
                    opportunities.append("No statistically meaningful correlations detected. [Metric: target_correlations | Trigger: All correlations < 0.3 | Confidence: High]")

        # --- CATEGORICAL TARGET METRIC SEGMENT INSIGHTS (Task 4 Recommendation Hardening) ---
        if df is not None and target_col and target_col in df.columns:
            id_keywords = {
                'customerid', 'orderid', 'billno', 'invoiceno', 'transactionid', 
                'invoiceid', 'receiptid', 'purchaseid', 'billid', 'transactionno',
                'customer_id', 'order_id', 'bill_no', 'invoice_no', 'transaction_id'
            }
            # Find eligible categorical columns
            raw_cat_cols = df.select_dtypes(include=['object', 'category']).columns
            cat_cols = []
            for col in raw_cat_cols:
                col_norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
                is_id = any(k in col_norm for k in id_keywords)
                is_high_card = df[col].nunique() / len(df) > 0.95 and len(df) > 5
                if not is_id and not is_high_card and col.lower() not in {target_col.lower(), 'date', 'year', 'month'}:
                    cat_cols.append(col)
            
            # Analyze each category in order of feature importance / revenue contribution
            for col in cat_cols[:4]:
                try:
                    avg_by_cat = df.groupby(col)[target_col].mean()
                    sum_by_cat = df.groupby(col)[target_col].sum()
                    total_val = sum_by_cat.sum()
                    
                    if not sum_by_cat.empty:
                        best_sum_cat = sum_by_cat.idxmax()
                        best_sum_val = sum_by_cat.max()
                        pct_contrib = (best_sum_val / total_val * 100.0) if total_val > 0 else 0.0
                        
                        best_mean_cat = avg_by_cat.idxmax()
                        best_mean_val = avg_by_cat.max()
                        
                        col_key = col.lower().replace('_', '').replace(' ', '').replace('-', '')
                        mapping = self._BUSINESS_INTERPRETATIONS_NORM.get(col_key, {})
                        
                        # Structured segments recommendation using SUM/MEAN target metrics
                        if pct_contrib > 40.0:
                            semantic = mapping.get(str(best_sum_cat).lower()) if isinstance(mapping, dict) else None
                            if semantic:
                                strategic.append(f"{semantic} [Metric: revenue_contribution_sum | Trigger: SUM Contribution {pct_contrib:.1f}% | Confidence: High]")
                            else:
                                strategic.append(f"Segment '{best_sum_cat}' in '{col}' represents a major revenue driver, contributing {pct_contrib:.1f}% to total {target_col}. Focus strategic campaigns to retain and grow this segment. [Metric: revenue_contribution_sum | Trigger: SUM Contribution {pct_contrib:.1f}% | Confidence: Medium]")
                        
                        if best_mean_val > 1.2 * df[target_col].mean():
                            operational.append(f"Category '{best_mean_cat}' in '{col}' leads in high transaction value with average of {best_mean_val:,.2f} vs overall average {df[target_col].mean():,.2f}. Optimize premium positioning and cross-sell activities. [Metric: average_transaction_value_mean | Trigger: High Mean {best_mean_val:,.2f} | Confidence: Medium]")
                except Exception as e:
                    logger.debug("Category recommendation analysis failed for %s: %s", col, e)

        # --- MODEL PERFORMANCE (business-relevant only) ---
        if model_results:
            r2_vals = [
                m.get('test_r2') for m in model_results.values()
                if isinstance(m, dict) and 'test_r2' in m
            ]
            if r2_vals:
                best_r2 = max(r2_vals)
                worst_r2 = min(r2_vals)
                if best_r2 < 0.3:
                    risk_alerts.append("⚠️ Model accuracy is very low — predictions may be unreliable for planning. Review data coverage or target definition. [Metric: best_r2 | Trigger: R2 < 0.3 | Confidence: High]")
                elif best_r2 < 0.5:
                    strategic.append("Model accuracy is moderate — consider adding predictive features (weather, promotions, competition) [Metric: best_r2 | Trigger: 0.3 <= R2 < 0.5 | Confidence: High]")
                elif best_r2 > 0.85:
                    opportunities.append("High model confidence — use predictions for budget, capacity, and procurement planning [Metric: best_r2 | Trigger: R2 > 0.85 | Confidence: High]")
                if best_r2 - worst_r2 < 0.1 and len(model_results) > 3:
                    strategic.append("All models perform similarly — the problem may be feature-limited rather than model-limited [Metric: r2_range | Trigger: R2 delta < 0.1 | Confidence: Medium]")

        # --- FORECAST QUALITY (Task 5E Gating) ---
        if has_time_series:
            fq = self._generate_forecast_quality(forecast_results)
            if fq and fq['confidence_label'] == 'Low':
                risk_alerts.append(f"Forecast confidence is low (score {fq['confidence_score']}/100) — use projections with caution and update frequently [Metric: confidence_score | Trigger: Confidence label Low | Confidence: High]")

        # Task 4 gating: If opportunities is empty or contains ONLY the fallback correlation warning,
        # replace with the explicit text
        has_real_opp = any("No statistically" not in opp for opp in opportunities)
        if not opportunities or not has_real_opp:
            opportunities = ["No statistically supported growth opportunities were identified from correlation analysis."]

        # Clean audit suffixes if audit_mode is False
        if not getattr(self, 'audit_mode', False):
            import re
            def clean_bullet(b):
                return re.sub(r'\s*\[Metric:[^\]]*\]\s*$', '', b)
            risk_alerts = [clean_bullet(x) for x in risk_alerts]
            opportunities = [clean_bullet(x) for x in opportunities]
            operational = [clean_bullet(x) for x in operational]
            strategic = [clean_bullet(x) for x in strategic]

        # --- BUILD STRUCTURED REPORT SECTION ---
        lines = []
        lines.append("\n" + "=" * 80)
        lines.append("5. STRUCTURED BUSINESS RECOMMENDATIONS")
        lines.append("=" * 80)

        if risk_alerts:
            lines.append("\n🚨 RISK ALERTS:")
            for r in risk_alerts:
                lines.append(f"   • {r}")

        if opportunities:
            lines.append("\n💡 OPPORTUNITIES:")
            for o in opportunities:
                lines.append(f"   • {o}")

        if operational:
            lines.append("\n⚙️ OPERATIONAL ACTIONS:")
            for a in operational:
                lines.append(f"   • {a}")

        if strategic:
            lines.append("\n🎯 STRATEGIC ACTIONS:")
            for s in strategic:
                lines.append(f"   • {s}")

        if not any([risk_alerts, opportunities, operational, strategic]):
            lines.append("\n   Continue monitoring sales metrics for emerging patterns.")

        return "\n".join(lines)

    def generate_full_report(self, df: pd.DataFrame, eda_results: Dict,
                           model_results: Dict, forecast_results: Dict,
                           feature_importance: Dict, trend_data: Optional[Dict] = None,
                           target_col: Optional[str] = None) -> str:
        """Generate complete analysis report with optional forecaster trend data.

        IMPORTANT: trend_data (from TimeSeriesForecaster) is merged INTO
        eda_results['time_series_analysis'] rather than overwriting it,
        so EDA-derived fields like peak_month_value are preserved.
        """
        sections = []

        # Merge forecaster trend_data INTO EDA time_series_analysis (don't clobber)
        if trend_data:
            eda_results = dict(eda_results)  # shallow copy
            ts_existing = dict(eda_results.get('time_series_analysis', {}))
            ts_merged = {**ts_existing, **trend_data}
            eda_results['time_series_analysis'] = ts_merged

        sections.append(self.generate_executive_summary(df, eda_results, model_results, forecast_results, target_col=target_col))
        sections.append(self.generate_detailed_analysis_report(eda_results))
        sections.append(self.generate_factor_analysis_report(df, feature_importance, target_col=target_col))
        sections.append(self.generate_forecast_report(forecast_results))
        sections.append(self._generate_structured_recommendations(eda_results, model_results, forecast_results, df=df, target_col=target_col))

        sections.append("\n" + "=" * 80)
        sections.append("                    END OF REPORT")
        sections.append("=" * 80)
        sections.append(f"\nGenerated by IntelliSales AI Analysis System")
        sections.append(f"For questions or support, contact the Data Science Team")

        return "\n".join(sections)
