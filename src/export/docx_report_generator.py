"""
DOCX Report Generator Module
Compiles validated payload metrics, dynamic matplotlib charts, and narrative text into a styled Microsoft Word report.
"""
import os
from typing import Dict, List
from datetime import datetime

# Guard python-docx import – the module can always be loaded even if python-docx
# is not on the active Python path. Error is raised at generate_report() call-time.
try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    _DOCX_OK = True
except ImportError:
    _DOCX_OK = False

from src.nlg.transformer_payload_builder import TransformerPayloadBuilder


class DOCXReportGenerator:
    """Payload-driven Word DOCX executive board report generator."""

    def __init__(self):
        pass

    def generate_report(self, payload: Dict, narrative: str, output_path: str) -> str:
        """Generate a professionally styled Microsoft Word report with rich tables.
        
        Args:
            payload: Compressed payload dictionary.
            narrative: LLM-generated narrative text.
            output_path: Destination absolute path for the DOCX report.
            
        Returns:
            The output path of the successfully generated DOCX file.
        """
        if not _DOCX_OK:
            raise RuntimeError(
                "python-docx is not installed in this Python environment. "
                "Please run: pip install python-docx"
            )
        # Ensure directories exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        scratch_dir = os.path.join(os.path.dirname(output_path), "temp_docx_charts")
        os.makedirs(scratch_dir, exist_ok=True)

        # 1. Programmatically plot the 9 high-resolution charts
        chart_paths = TransformerPayloadBuilder.generate_board_charts(payload, scratch_dir)

        # 2. Build the python-docx Document
        doc = Document()

        # Styles definition (Premium palette: Slate/Teal)
        primary_color = RGBColor(0x2C, 0x3E, 0x50)   # #2C3E50
        accent_color = RGBColor(0x16, 0xA0, 0x85)    # #16A085
        text_color = RGBColor(0x34, 0x49, 0x5E)      # #34495E
        
        # Modify default style fonts
        style_normal = doc.styles['Normal']
        font = style_normal.font
        font.name = 'Arial'
        font.size = Pt(10)
        font.color.rgb = text_color

        # Read gating flags
        flags = payload.get("metadata", {}).get("gating_flags", {})
        has_age = flags.get("has_age", True)
        has_gender = flags.get("has_gender", True)
        has_state = flags.get("has_state", True)
        has_category = flags.get("has_category", True)
        has_forecast = flags.get("has_forecast", True)

        # Custom title formatting
        title_p = doc.add_paragraph()
        title_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        title_run = title_p.add_run("INTELLISALES EXECUTIVE PERFORMANCE REPORT")
        title_run.font.name = 'Arial'
        title_run.font.size = Pt(22)
        title_run.font.bold = True
        title_run.font.color.rgb = primary_color

        subtitle_p = doc.add_paragraph()
        subtitle_run = subtitle_p.add_run("Downstream Grounded Performance Narrative & Projections")
        subtitle_run.font.size = Pt(12)
        subtitle_run.font.color.rgb = accent_color
        
        # Admin info block
        kpis = payload.get("executive_dashboard", payload.get("business_kpis", {}))
        meta = payload.get("metadata", {})
        unit = meta.get("unit", "INR")
        
        doc.add_paragraph(f"Generated on: {datetime.now().strftime('%B %d, %Y at %H:%M')}\nDocument Type: Board-Ready Executive Brief\nData Integrity: Grounded and Validated Payload\n"
                          f"Top Region: {kpis.get('top_region', 'N/A')} | Top Category: {kpis.get('top_category', 'N/A')} | Largest Demographic Segment: {kpis.get('top_customer_persona', 'N/A')}")

        # Horizontal separator line
        doc.add_paragraph("―" * 50)

        # KPI Metrics Table
        kpi_table = doc.add_table(rows=2, cols=3)
        kpi_table.style = 'Light Shading Accent 1'
        
        hdr_cells = kpi_table.rows[0].cells
        hdr_cells[0].text = "TOTAL REVENUE"
        hdr_cells[1].text = "AVERAGE ORDER VALUE"
        hdr_cells[2].text = "FORECAST GROWTH"
        
        val_cells = kpi_table.rows[1].cells
        val_cells[0].text = f"{kpis.get('total_revenue', kpis.get('total_target_value', 0.0)):,.2f} {unit}"
        val_cells[1].text = f"{kpis.get('average_order_value', 0.0):,.2f} {unit}"
        val_cells[2].text = f"{kpis.get('forecast_growth', 0.0):+.2f}%"

        doc.add_page_break()

        # Helper method for adding headers
        def add_section_header(title):
            h = doc.add_paragraph()
            h.paragraph_format.space_before = Pt(15)
            h.paragraph_format.space_after = Pt(6)
            run = h.add_run(title)
            run.font.size = Pt(14)
            run.font.bold = True
            run.font.color.rgb = primary_color
            return h

        def add_sub_header(title):
            h = doc.add_paragraph()
            h.paragraph_format.space_before = Pt(10)
            h.paragraph_format.space_after = Pt(4)
            run = h.add_run(title)
            run.font.size = Pt(11)
            run.font.bold = True
            run.font.color.rgb = accent_color
            return h

        # Parse narrative into sections
        sections_dict = {}
        current_section = None
        current_lines = []
        for line in narrative.split("\n"):
            line_str = line.strip()
            if not line_str:
                continue
            if line_str.startswith("### Section") or line_str.startswith("###"):
                cleaned_hdr = line_str.replace("###", "").strip()
                if current_section:
                    sections_dict[current_section] = "\n".join(current_lines)
                current_section = cleaned_hdr
                current_lines = []
            elif line_str.startswith("#"):
                pass
            else:
                current_lines.append(line_str)
        if current_section:
            sections_dict[current_section] = "\n".join(current_lines)

        def append_section_narrative(key_prefix):
            matching_key = None
            for k in sections_dict.keys():
                if k.lower().startswith(key_prefix.lower()):
                    matching_key = k
                    break
            
            if matching_key:
                add_sub_header(matching_key)
                content = sections_dict[matching_key]
                for line in content.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("-") or line.startswith("*"):
                        line_clean = line.replace("-", "", 1).replace("*", "", 1).strip()
                        p = doc.add_paragraph(style='List Bullet')
                        p.add_run(line_clean)
                    else:
                        doc.add_paragraph(line)

        # --- SECTION 1: TOP EXECUTIVE FINDINGS ---
        add_section_header("1. Top Executive Findings")
        append_section_narrative("Section One")
        
        # Findings List Table
        findings_list = payload.get("top_executive_findings", [])
        if findings_list:
            findings_tbl = doc.add_table(rows=0, cols=1)
            findings_tbl.style = 'Light Shading'
            for finding in findings_list:
                row_cells = findings_tbl.add_row().cells
                row_cells[0].text = f"🔍 {finding}"
        doc.add_paragraph()

        # --- SECTION 2: EXECUTIVE HEALTH SCORECARD ---
        add_section_header("2. Executive Health Scorecard")
        append_section_narrative("Section Two")
        
        sc_data = payload.get("executive_health_scorecard", {})
        overall_score = sc_data.get("overall_score", 0.0)
        overall_rating = sc_data.get("overall_rating", "N/A")
        ind_scores = sc_data.get("individual_scores", {})
        
        score_tbl = doc.add_table(rows=2, cols=2)
        score_tbl.style = 'Light Shading Accent 1'
        score_tbl.rows[0].cells[0].text = "OVERALL HEALTH SCORE"
        score_tbl.rows[0].cells[1].text = "OVERALL STRATEGIC RATING"
        score_tbl.rows[1].cells[0].text = f"{overall_score:.1f} / 100"
        score_tbl.rows[1].cells[1].text = overall_rating.upper()
        
        doc.add_paragraph()
        
        grid_tbl = doc.add_table(rows=4, cols=3)
        grid_tbl.style = 'Table Grid'
        hdr_cells = grid_tbl.rows[0].cells
        hdr_cells[0].text = "Dimension"
        hdr_cells[1].text = "Score"
        hdr_cells[2].text = "Assessment"
        
        dimensions = [
            ("Revenue Health", ind_scores.get("revenue_health", 0.0)),
            ("Growth Momentum", ind_scores.get("growth_momentum", 0.0)),
            ("Forecast Health", ind_scores.get("forecast_health", 0.0)),
            ("Forecast Confidence", ind_scores.get("forecast_confidence", 0.0)),
            ("Customer Diversification", ind_scores.get("customer_diversification", 0.0)),
            ("Geographic Diversification", ind_scores.get("geographic_diversification", 0.0)),
            ("Category Diversification", ind_scores.get("category_diversification", 0.0)),
            ("Concentration Risk", ind_scores.get("concentration_risk", 0.0)),
            ("Operational Stability", ind_scores.get("operational_stability", 0.0))
        ]
        
        for name, score in dimensions:
            row_cells = grid_tbl.add_row().cells
            row_cells[0].text = name
            row_cells[1].text = f"{score:.1f}"
            row_cells[2].text = "Excellent" if score >= 80 else "Good" if score >= 70 else "Moderate" if score >= 60 else "Weak" if score >= 40 else "Critical"

        doc.add_page_break()

        # --- SECTION 3: EXECUTIVE PERFORMANCE DASHBOARD ---
        add_section_header("3. Executive Performance Dashboard")
        append_section_narrative("Section Three")
        
        dash_table = doc.add_table(rows=1, cols=3)
        dash_table.style = 'Light Shading'
        hdr = dash_table.rows[0].cells
        hdr[0].text = "Business Metric"
        hdr[1].text = "Ledger Value"
        hdr[2].text = "Operational Context"
        
        dash_metrics = [
            ["Total Summed Revenue", f"{kpis.get('total_revenue', kpis.get('total_target_value', 0.0)):,.2f} {unit}", "Aggregated transaction values over full history."],
            ["Average Basket (AOV)", f"{kpis.get('average_order_value', 0.0):,.2f} {unit}", "Average gross value generated per unique order."],
            ["Forecast Growth Trend", f"{kpis.get('forecast_growth', 0.0):+.2f}%", "Extrapolated growth rate over the upcoming forecast horizon."],
            ["Historical Volatility (CV)", f"{kpis.get('volatility', 0.0):.2f}%", "Revenue coefficient of variation representing stability risk."],
            ["Top-Performing Region", str(kpis.get('top_region', 'N/A')), "Highest contributing regional geography by total revenue."],
            ["Top-Performing Category", str(kpis.get('top_category', 'N/A')), "Primary category driver by transaction volumes."],
            ["Largest Customer Demographic", str(kpis.get('top_customer_persona', 'N/A')), "Demographic segment representing the largest consumer bracket."]
        ]
        for m in dash_metrics:
            row = dash_table.add_row().cells
            row[0].text = m[0]
            row[1].text = m[1]
            row[2].text = m[2]
            
        doc.add_paragraph()

        # --- SECTION 4: FINANCIAL PERFORMANCE REVIEW ---
        add_section_header("4. Financial Performance Review")
        append_section_narrative("Section Four")
        
        doc.add_page_break()

        # --- SECTION 5: REGIONAL PERFORMANCE ANALYSIS ---
        if has_state:
            add_section_header("5. Regional Performance Analysis")
            append_section_narrative("Section Five")
            
            if "top_states_revenue" in chart_paths:
                doc.add_picture(chart_paths["top_states_revenue"], width=Inches(5.5))
                doc.add_paragraph()
                
            reg_data = payload.get("regional_intelligence", {})
            top_sts = reg_data.get("top_states", [])
            if top_sts:
                r_table = doc.add_table(rows=1, cols=5)
                r_table.style = 'Table Grid'
                hdr = r_table.rows[0].cells
                hdr[0].text = "State/Region"
                hdr[1].text = "Revenue"
                hdr[2].text = "Contribution %"
                hdr[3].text = "AOV"
                hdr[4].text = "Top Category (AOV)"
                
                for s in top_sts[:5]:
                    row = r_table.add_row().cells
                    row[0].text = str(s.get("state"))
                    row[1].text = f"{s.get('revenue'):,.2f} {unit}"
                    row[2].text = f"{s.get('contribution_pct'):.2f}%"
                    row[3].text = f"{s.get('aov'):,.2f} {unit}"
                    row[4].text = f"{s.get('top_category')} ({s.get('top_category_aov'):,.0f} {unit})"
            
            doc.add_paragraph()
            
            # Opportunity Sizing Table
            opp_eng = payload.get("regional_opportunity_engine", {})
            opp_sizing = opp_eng.get("opportunity_sizing", [])
            if opp_sizing:
                doc.add_paragraph("Underperforming Regional Opportunity Sizing:").runs[0].font.bold = True
                opp_table = doc.add_table(rows=1, cols=5)
                opp_table.style = 'Table Grid'
                hdr = opp_table.rows[0].cells
                hdr[0].text = "State"
                hdr[1].text = "Current Revenue"
                hdr[2].text = "Average Benchmark"
                hdr[3].text = "Revenue Gap"
                hdr[4].text = "Potential Opportunity"
                
                for o in opp_sizing[:5]:
                    row = opp_table.add_row().cells
                    row[0].text = str(o.get("state"))
                    row[1].text = f"{o.get('current_revenue'):,.2f} {unit}"
                    row[2].text = f"{o.get('average_state_revenue'):,.2f} {unit}"
                    row[3].text = f"{o.get('revenue_gap'):,.2f} {unit}"
                    row[4].text = f"{o.get('potential_opportunity'):,.2f} {unit}"
            doc.add_page_break()

        # --- SECTION 6: REGIONAL CATEGORY STRATEGY MATRIX ---
        rc_matrix_data = payload.get("regional_category_matrix", {})
        matrix_list = rc_matrix_data.get("matrix", [])
        if has_state and has_category and matrix_list:
            add_section_header("6. Regional Category Strategy Matrix")
            append_section_narrative("Section Six")
            
            mat_table = doc.add_table(rows=1, cols=6)
            mat_table.style = 'Table Grid'
            hdr = mat_table.rows[0].cells
            hdr[0].text = "State"
            hdr[1].text = "Dominant Category"
            hdr[2].text = "Category Revenue"
            hdr[3].text = "Revenue Share"
            hdr[4].text = "Highest AOV Category"
            hdr[5].text = "Weakest Category"
            
            for row in matrix_list:
                cells = mat_table.add_row().cells
                cells[0].text = row.get("state")
                cells[1].text = row.get("top_category")
                cells[2].text = f"{row.get('top_category_revenue'):,.2f} {unit}"
                cells[3].text = f"{row.get('top_category_share_pct'):.2f}%"
                cells[4].text = row.get("highest_aov_category")
                cells[5].text = row.get("weakest_category")
            doc.add_page_break()

        # --- SECTION 7: PRODUCT PORTFOLIO CLASSIFICATION ---
        if has_category:
            add_section_header("7. Product Portfolio Classification")
            append_section_narrative("Section Seven")
            
            if "top_categories_revenue" in chart_paths:
                doc.add_picture(chart_paths["top_categories_revenue"], width=Inches(5.5))
                doc.add_paragraph()
                
            p_analysis = payload.get("portfolio_analysis", {})
            doc.add_paragraph("Category Scorecard Summary:").runs[0].font.bold = True
            doc.add_paragraph(f"• Core Drivers (Revenue Share >= 20%): {', '.join(p_analysis.get('core_drivers', [])) or 'None'}")
            doc.add_paragraph(f"• Premium Categories (AOV > 1.2x average): {', '.join(p_analysis.get('premium_categories', [])) or 'None'}")
            doc.add_paragraph(f"• Underperforming Categories: {', '.join(p_analysis.get('underperforming_categories', [])) or 'None'}")
            if p_analysis.get("concentration_risks"):
                doc.add_paragraph(f"• Concentration Risks (Share >= 40%): {', '.join(p_analysis.get('concentration_risks'))}")
            doc.add_page_break()

        # --- SECTION 8: CUSTOMER COHORT DEMOGRAPHICS ---
        if has_age:
            add_section_header("8. Customer Cohort Demographics")
            append_section_narrative("Section Eight")
            
            if "age_segment_revenue" in chart_paths:
                doc.add_picture(chart_paths["age_segment_revenue"], width=Inches(5.5))
                doc.add_paragraph()
                
            cust_data = payload.get("customer_intelligence", {})
            cohorts = cust_data.get("cohorts", [])
            if cohorts:
                c_table = doc.add_table(rows=1, cols=5)
                c_table.style = 'Table Grid'
                hdr = c_table.rows[0].cells
                hdr[0].text = "Age Cohort Group"
                hdr[1].text = "Summed Revenue"
                hdr[2].text = "Revenue Share %"
                hdr[3].text = "AOV Value"
                hdr[4].text = "Transaction Count"
                
                for c in cohorts:
                    row = c_table.add_row().cells
                    row[0].text = str(c.get("cohort"))
                    row[1].text = f"{c.get('revenue'):,.2f} {unit}"
                    row[2].text = f"{c.get('share_pct'):.2f}%"
                    row[3].text = f"{c.get('aov'):,.2f} {unit}"
                    row[4].text = f"{c.get('transaction_count'):,}"
            doc.add_page_break()

        # --- SECTION 9: GENDER-CATEGORY INTERSECTIONS ---
        if has_gender:
            add_section_header("9. Gender-Category Intersections")
            append_section_narrative("Section Nine")
            
            if "gender_revenue_distribution" in chart_paths:
                doc.add_picture(chart_paths["gender_revenue_distribution"], width=Inches(5.5))
                doc.add_paragraph()
                
            g_data = payload.get("gender_category_analysis", {})
            g_cohorts = g_data.get("cohorts", [])
            if g_cohorts:
                g_table = doc.add_table(rows=1, cols=4)
                g_table.style = 'Table Grid'
                hdr = g_table.rows[0].cells
                hdr[0].text = "Gender Cohort"
                hdr[1].text = "Revenue Share %"
                hdr[2].text = "Average AOV"
                hdr[3].text = "Top Preferred Category (Revenue)"
                
                for gc in g_cohorts:
                    row = g_table.add_row().cells
                    row[0].text = str(gc.get("gender"))
                    row[1].text = f"{gc.get('share_pct'):.2f}%"
                    row[2].text = f"{gc.get('aov'):,.2f} {unit}"
                    row[3].text = f"{gc.get('top_category_sum')} ({gc.get('top_category_sum_revenue'):,.0f} {unit})"
            doc.add_page_break()

        # --- SECTION 10: EXECUTIVE BENCHMARKING SCORECARD ---
        bench = payload.get("benchmark_analysis", {})
        if bench and any(bench.values()):
            add_section_header("10. Executive Benchmarking Scorecard")
            append_section_narrative("Section Ten")
            
            b_table = doc.add_table(rows=1, cols=6)
            b_table.style = 'Table Grid'
            hdr = b_table.rows[0].cells
            hdr[0].text = "Benchmark Entity"
            hdr[1].text = "Entity AOV"
            hdr[2].text = "Co. Avg AOV"
            hdr[3].text = "AOV Diff %"
            hdr[4].text = "Revenue Diff %"
            hdr[5].text = "Strategic Interpretation"
            
            for s in bench.get("top_states", [])[:2]:
                row = b_table.add_row().cells
                row[0].text = f"{s.get('entity')} (State)"
                row[1].text = f"{s.get('entity_aov'):,.2f}"
                row[2].text = f"{s.get('company_avg_aov'):,.2f}"
                row[3].text = f"{s.get('aov_diff_pct'):+.1f}%"
                row[4].text = f"{s.get('revenue_diff_pct'):+.1f}%"
                row[5].text = s.get("interpretation")
                
            for c in bench.get("top_categories", [])[:2]:
                row = b_table.add_row().cells
                row[0].text = f"{c.get('entity')} (Category)"
                row[1].text = f"{c.get('entity_aov'):,.2f}"
                row[2].text = f"{c.get('company_avg_aov'):,.2f}"
                row[3].text = f"{c.get('aov_diff_pct'):+.1f}%"
                row[4].text = f"{c.get('revenue_diff_pct'):+.1f}%"
                row[5].text = c.get("interpretation")

            for a in bench.get("top_age_segments", [])[:2]:
                row = b_table.add_row().cells
                row[0].text = f"{a.get('entity')} (Age)"
                row[1].text = f"{a.get('entity_aov'):,.2f}"
                row[2].text = f"{a.get('company_avg_aov'):,.2f}"
                row[3].text = f"{a.get('aov_diff_pct'):+.1f}%"
                row[4].text = f"{a.get('revenue_diff_pct'):+.1f}%"
                row[5].text = a.get("interpretation")

            for g in bench.get("top_gender_segments", [])[:2]:
                row = b_table.add_row().cells
                row[0].text = f"{g.get('entity')} (Gender)"
                row[1].text = f"{g.get('entity_aov'):,.2f}"
                row[2].text = f"{g.get('company_avg_aov'):,.2f}"
                row[3].text = f"{g.get('aov_diff_pct'):+.1f}%"
                row[4].text = f"{g.get('revenue_diff_pct'):+.1f}%"
                row[5].text = g.get("interpretation")
            doc.add_page_break()

        # --- SECTION 11: REVENUE CONCENTRATION & PARETO ANALYSIS ---
        add_section_header("11. Revenue Concentration & Pareto Analysis")
        append_section_narrative("Section Eleven")

        if "revenue_concentration" in chart_paths:
            doc.add_picture(chart_paths["revenue_concentration"], width=Inches(5.5))
            doc.add_paragraph()

        rc = payload.get("revenue_concentration", {})
        rc_table = doc.add_table(rows=1, cols=3)
        rc_table.style = 'Table Grid'
        hdr = rc_table.rows[0].cells
        hdr[0].text = "Concentration Dimension"
        hdr[1].text = "Revenue Contribution Share %"
        hdr[2].text = "Diversification Risk Assessment"
        
        rc_metrics = [
            ["Top 3 States Cumulative Share", f"{rc.get('top_3_states_contribution_pct'):.2f}%", rc.get("risk_classification")],
            ["Top 5 States Cumulative Share", f"{rc.get('top_5_states_contribution_pct'):.2f}%", rc.get("risk_classification")],
            ["Top 3 Categories Cumulative Share", f"{rc.get('top_3_categories_contribution_pct'):.2f}%", rc.get("risk_classification")],
            ["Top 5 Categories Cumulative Share", f"{rc.get('top_5_categories_contribution_pct'):.2f}%", rc.get("risk_classification")],
            ["Pareto Index (Top 20% Segments)", f"{rc.get('pareto_top_20_segment_pairs_pct'):.2f}%", rc.get("risk_classification")]
        ]
        for r in rc_metrics:
            row = rc_table.add_row().cells
            row[0].text = r[0]
            row[1].text = r[1]
            row[2].text = r[2]
        doc.add_page_break()

        # --- SECTION 12: STRATEGIC & OPERATIONAL DRIVERS ---
        add_section_header("12. Strategic & Operational Drivers")
        append_section_narrative("Section Twelve")

        if "driver_importance" in chart_paths:
            doc.add_picture(chart_paths["driver_importance"], width=Inches(5.5))
            doc.add_paragraph()

        drivers_list = payload.get("drivers", [])
        if drivers_list:
            d_table = doc.add_table(rows=1, cols=4)
            d_table.style = 'Table Grid'
            hdr_cells = d_table.rows[0].cells
            hdr_cells[0].text = "Feature Name"
            hdr_cells[1].text = "Relative Importance"
            hdr_cells[2].text = "Business Explanation"
            hdr_cells[3].text = "Recommended Action"
            
            for d in drivers_list[:4]:
                row_cells = d_table.add_row().cells
                row_cells[0].text = d.get("feature", "N/A")
                row_cells[1].text = f"{d.get('importance', 0.0):.2f}%"
                row_cells[2].text = d.get("business_explanation", "N/A")
                row_cells[3].text = d.get("business_action", "N/A")
        doc.add_page_break()

        # --- SECTION 13: ENHANCED FORECAST SCENARIOS ---
        if has_forecast:
            add_section_header("13. Enhanced Forecast Scenarios")
            append_section_narrative("Section Thirteen")
            
            if "forecast_trend" in chart_paths:
                doc.add_picture(chart_paths["forecast_trend"], width=Inches(5.5))
                doc.add_paragraph()
                
            f_scenarios = payload.get("forecast_scenarios", {})
            fc = payload.get("forecast", {})
            sc_table = doc.add_table(rows=1, cols=4)
            sc_table.style = 'Table Grid'
            hdr = sc_table.rows[0].cells
            hdr[0].text = "Forecast Scenario Horizon"
            hdr[1].text = "Projected Total Revenue Sum"
            hdr[2].text = "Confidence Score Index"
            hdr[3].text = "Risk Label Assessment"
            
            sc_scenarios = [
                ["Worst-Case (Lower CI Limit)", f"{f_scenarios.get('worst_case_total'):,.2f} {unit}", f"{fc.get('confidence_score'):.1f}/100", f_scenarios.get("risk_level")],
                ["Base-Case (Expected Mean)", f"{f_scenarios.get('base_case_total'):,.2f} {unit}", f"{fc.get('confidence_score'):.1f}/100", f_scenarios.get("risk_level")],
                ["Best-Case (Upper CI Limit)", f"{f_scenarios.get('best_case_total'):,.2f} {unit}", f"{fc.get('confidence_score'):.1f}/100", f_scenarios.get("risk_level")]
            ]
            for s in sc_scenarios:
                row = sc_table.add_row().cells
                row[0].text = s[0]
                row[1].text = s[1]
                row[2].text = s[2]
                row[3].text = s[3]
            
            doc.add_paragraph()
            
            f_impact = payload.get("forecast_business_impact", {})
            if f_impact:
                doc.add_paragraph("Forecast Business Impact Assessment:").runs[0].font.bold = True
                imp_table = doc.add_table(rows=1, cols=3)
                imp_table.style = 'Table Grid'
                hdr = imp_table.rows[0].cells
                hdr[0].text = "Metric Parameter"
                hdr[1].text = "Projections / Limits"
                hdr[2].text = "Variance Impact %"
                
                imp_metrics = [
                    ["Base-Case Projected Revenue", f"{f_impact.get('base_case_revenue'):,.2f} {unit}", "Base baseline reference"],
                    ["Best-Case Revenue Opportunity", f"{f_impact.get('best_case_revenue'):,.2f} {unit}", f"+{f_impact.get('upside_pct'):.1f}% (Upside Opportunity)"],
                    ["Worst-Case Downside Risk Limit", f"{f_impact.get('worst_case_revenue'):,.2f} {unit}", f"-{f_impact.get('downside_pct'):.1f}% (Downside Exposure)"],
                    ["Calculated Revenue Opportunity Upside", f"{f_impact.get('revenue_opportunity'):,.2f} {unit}", "Potential Planning Upside"],
                    ["Calculated Revenue At Risk Downside", f"{f_impact.get('revenue_at_risk'):,.2f} {unit}", "Maximum Risk Protection Required"]
                ]
                for m in imp_metrics:
                    row = imp_table.add_row().cells
                    row[0].text = m[0]
                    row[1].text = m[1]
                    row[2].text = m[2]
            doc.add_page_break()

        # --- SECTION 14: BOARD-LEVEL STRATEGIC RECOMMENDATIONS ---
        add_section_header("14. Board-Level Strategic Recommendations")
        append_section_narrative("Section Fourteen")

        prio_list = payload.get("executive_priorities", [])
        if prio_list:
            doc.add_paragraph("Executive Priority road map & Actions Matrix:").runs[0].font.bold = True
            p_table = doc.add_table(rows=1, cols=5)
            p_table.style = 'Table Grid'
            hdr = p_table.rows[0].cells
            hdr[0].text = "Timeline"
            hdr[1].text = "Priority"
            hdr[2].text = "Business Area"
            hdr[3].text = "Action Initiative"
            hdr[4].text = "Supporting Metric"
            
            for p in prio_list:
                row = p_table.add_row().cells
                row[0].text = p.get("timeline")
                row[1].text = p.get("priority")
                row[2].text = p.get("business_area")
                row[3].text = f"{p.get('action')} (Outcome: {p.get('expected_outcome')})"
                row[4].text = p.get("supporting_metric")
            doc.add_paragraph()

        recs = payload.get("recommendations", {})
        if recs:
            doc.add_paragraph("🚨 RISK ALERTS & CONTEXT").runs[0].font.bold = True
            for alert in recs.get("risk_alerts", []):
                txt = alert.get("text", "") if isinstance(alert, dict) else str(alert)
                doc.add_paragraph(txt, style='List Bullet')

            doc.add_paragraph("💡 PERFORMANCE OPPORTUNITIES").runs[0].font.bold = True
            for opp in recs.get("opportunities", []):
                txt = opp.get("text", "") if isinstance(opp, dict) else str(alert)
                doc.add_paragraph(txt, style='List Bullet')

            doc.add_paragraph("⚙️ OPERATIONAL ACTIONS").runs[0].font.bold = True
            for act in recs.get("strategic_actions", []) + recs.get("operational_actions", []):
                txt = act.get("text", "") if isinstance(act, dict) else str(act)
                doc.add_paragraph(txt, style='List Bullet')

        # Save document
        doc.save(output_path)

        # Clean up temporary charts
        self._cleanup_charts(chart_paths)

        return output_path

    def _cleanup_charts(self, chart_paths: Dict[str, str]):
        """Delete temporary generated Matplotlib images."""
        for p in chart_paths.values():
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
