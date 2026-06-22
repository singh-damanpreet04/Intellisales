"""
PDF Report Generator Module
Compiles validated payload metrics, dynamic matplotlib charts, and narrative text into a board-ready ReportLab PDF.
"""
import os
from typing import Dict, List
from datetime import datetime

# Guard reportlab import – the module can always be loaded even if reportlab is not
# on the active Python path.  The error is raised at generate_report() call-time.
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.pdfgen import canvas
    _REPORTLAB_OK = True
except ImportError:
    _REPORTLAB_OK = False
    # Provide stub so class body (NumberedCanvas) doesn't raise NameError at import time
    class _StubCanvas:
        Canvas = object
    class canvas:  # type: ignore
        Canvas = object

from src.nlg.transformer_payload_builder import TransformerPayloadBuilder


class NumberedCanvas(canvas.Canvas):
    """Canvas that performs a two-pass render to display total pages in the footer."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int):
        self.saveState()
        
        # Don't draw headers/footers on the cover page (Page 1)
        if self._pageNumber > 1:
            # Header
            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(colors.HexColor("#2C3E50"))
            self.drawString(54, 750, "INTELLISALES - EXECUTIVE PERFORMANCE REPORT")
            self.setStrokeColor(colors.HexColor("#BDC3C7"))
            self.setLineWidth(0.5)
            self.line(54, 742, 558, 742)

            # Footer
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#7F8C8D"))
            self.line(54, 50, 558, 50)
            self.drawString(54, 38, f"Confidential | Generated on: {datetime.now().strftime('%Y-%m-%d')}")
            self.drawRightString(558, 38, f"Page {self._pageNumber} of {page_count}")
            
        self.restoreState()


class PDFReportGenerator:
    """Payload-driven ReportLab PDF executive board report generator."""

    def __init__(self):
        pass

    def generate_report(self, payload: Dict, narrative: str, output_path: str) -> str:
        """Generate a complete publication-quality PDF report with rich, styled tables.
        
        Args:
            payload: Compressed payload dictionary.
            narrative: LLM-generated narrative text.
            output_path: Destination absolute path for the PDF report.
            
        Returns:
            The output path of the successfully generated PDF.
        """
        if not _REPORTLAB_OK:
            raise RuntimeError(
                "reportlab is not installed in this Python environment. "
                "Please run: pip install reportlab"
            )
        # Ensure directories exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        scratch_dir = os.path.join(os.path.dirname(output_path), "temp_pdf_charts")
        os.makedirs(scratch_dir, exist_ok=True)

        # 1. Programmatically plot the 9 high-resolution charts
        chart_paths = TransformerPayloadBuilder.generate_board_charts(payload, scratch_dir)

        # 2. Build the ReportLab Flowable list
        doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            rightMargin=54,
            leftMargin=54,
            topMargin=54,
            bottomMargin=54
        )

        styles = getSampleStyleSheet()
        
        # Custom premium palette
        primary_color = colors.HexColor("#2C3E50")
        accent_color = colors.HexColor("#16A085")
        text_color = colors.HexColor("#34495E")
        bg_light = colors.HexColor("#F8F9F9")

        # Premium paragraph styles
        styles.add(ParagraphStyle(
            'CoverTitle',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=28,
            leading=34,
            textColor=primary_color,
            alignment=0, # Left aligned
            spaceAfter=15
        ))
        styles.add(ParagraphStyle(
            'CoverSubtitle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=14,
            leading=18,
            textColor=accent_color,
            alignment=0,
            spaceAfter=30
        ))
        styles.add(ParagraphStyle(
            'H1',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=15,
            leading=19,
            textColor=primary_color,
            spaceBefore=16,
            spaceAfter=8,
            keepWithNext=True
        ))
        styles.add(ParagraphStyle(
            'H2',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=11,
            leading=14,
            textColor=accent_color,
            spaceBefore=10,
            spaceAfter=5,
            keepWithNext=True
        ))
        styles.add(ParagraphStyle(
            'Body',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=9.0,
            leading=13.0,
            textColor=text_color,
            spaceAfter=6
        ))
        styles.add(ParagraphStyle(
            'CustomBullet',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=8.5,
            leading=12.0,
            textColor=text_color,
            leftIndent=15,
            firstLineIndent=-10,
            spaceAfter=4
        ))

        story = []

        # Read gating flags
        flags = payload.get("metadata", {}).get("gating_flags", {})
        has_age = flags.get("has_age", True)
        has_gender = flags.get("has_gender", True)
        has_state = flags.get("has_state", True)
        has_category = flags.get("has_category", True)
        has_forecast = flags.get("has_forecast", True)

        # --- COVER PAGE ---
        story.append(Spacer(1, 40))
        story.append(Paragraph("IntelliSales Executive Report", styles['CoverTitle']))
        story.append(Paragraph("Downstream Grounded Performance Narrative & Projections", styles['CoverSubtitle']))
        
        # Horizontal accent bar
        bar_data = [[""]]
        bar_table = Table(bar_data, colWidths=[504], rowHeights=[4])
        bar_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), accent_color),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
        ]))
        story.append(bar_table)
        story.append(Spacer(1, 40))

        # KPI Summary Grid Table
        kpis = payload.get("executive_dashboard", payload.get("business_kpis", {}))
        meta = payload.get("metadata", {})
        unit = meta.get("unit", "INR")
        
        kpi_data = [
            [
                Paragraph("<b>TOTAL REVENUE</b>", styles['Body']),
                Paragraph("<b>AVERAGE BASKET (AOV)</b>", styles['Body']),
                Paragraph("<b>FORECAST GROWTH</b>", styles['Body'])
            ],
            [
                Paragraph(f"<font size=14 color='#2C3E50'><b>{kpis.get('total_revenue', kpis.get('total_target_value', 0.0)):,.2f} {unit}</b></font>", styles['Body']),
                Paragraph(f"<font size=14 color='#2C3E50'><b>{kpis.get('average_order_value', 0.0):,.2f} {unit}</b></font>", styles['Body']),
                Paragraph(f"<font size=14 color='#2C3E50'><b>{kpis.get('forecast_growth', 0.0):+.2f}%</b></font>", styles['Body'])
            ]
        ]
        kpi_table = Table(kpi_data, colWidths=[168, 168, 168])
        kpi_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), bg_light),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#BDC3C7")),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#ECF0F1")),
            ('PADDING', (0,0), (-1,-1), 12),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        story.append(kpi_table)
        story.append(Spacer(1, 60))

        # Administration info
        info_text = f"""
        <b>Prepared For:</b> Board of Directors<br/>
        <b>Date:</b> {datetime.now().strftime('%B %d, %Y')}<br/>
        <b>Data Integrity Status:</b> Grounded and Validated Payload<br/>
        <b>Top Region:</b> {kpis.get('top_region', 'N/A')}<br/>
        <b>Top Category:</b> {kpis.get('top_category', 'N/A')}<br/>
        <b>Largest Segment:</b> {kpis.get('top_customer_persona', 'N/A')}
        """
        story.append(Paragraph(info_text, styles['Body']))
        story.append(PageBreak())

        # Parse narrative into sections by looking for headings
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
                story.append(Paragraph(matching_key, styles['H2']))
                content = sections_dict[matching_key]
                for line in content.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("-") or line.startswith("*"):
                        line_clean = line.replace("-", "", 1).replace("*", "", 1).strip()
                        story.append(Paragraph(f"• {line_clean}", styles['CustomBullet']))
                    else:
                        story.append(Paragraph(line, styles['Body']))
                story.append(Spacer(1, 4))

        # Helper to score color rating
        def get_score_color(score):
            if score >= 80:
                return "#16A085"  # Teal
            elif score >= 60:
                return "#E67E22"  # Orange
            else:
                return "#C0392B"  # Red

        # --- FIRST CONTENT PAGE: snap shot view ---
        # 1. TOP EXECUTIVE FINDINGS
        story.append(Paragraph("1. Top Executive Findings", styles['H1']))
        append_section_narrative("Section One")
        
        # Styled Findings Callout box
        findings_table_data = []
        for finding in payload.get("top_executive_findings", []):
            findings_table_data.append([
                Paragraph(f"<b>🔍 {finding}</b>", styles['Body'])
            ])
        if findings_table_data:
            findings_table = Table(findings_table_data, colWidths=[504])
            findings_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), bg_light),
                ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                ('LINEBEFORE', (0,0), (0,-1), 3.5, accent_color),
                ('PADDING', (0,0), (-1,-1), 6),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ]))
            story.append(findings_table)
            story.append(Spacer(1, 10))

        # 2. EXECUTIVE HEALTH SCORECARD
        story.append(Paragraph("2. Executive Health Scorecard", styles['H1']))
        append_section_narrative("Section Two")
        
        sc_data = payload.get("executive_health_scorecard", {})
        overall_score = sc_data.get("overall_score", 0.0)
        overall_rating = sc_data.get("overall_rating", "N/A")
        ind_scores = sc_data.get("individual_scores", {})
        
        overall_callout_data = [
            [
                Paragraph("<b>OVERALL BUSINESS HEALTH SCORE</b>", styles['Body']),
                Paragraph("<b>OVERALL STRATEGIC RATING</b>", styles['Body'])
            ],
            [
                Paragraph(f"<font size=16 color='#2C3E50'><b>{overall_score:.1f} / 100</b></font>", styles['Body']),
                Paragraph(f"<font size=16 color='{get_score_color(overall_score)}'><b>{overall_rating.upper()}</b></font>", styles['Body'])
            ]
        ]
        overall_callout_table = Table(overall_callout_data, colWidths=[252, 252])
        overall_callout_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#EAEDED")),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#BDC3C7")),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
            ('PADDING', (0,0), (-1,-1), 8),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        story.append(overall_callout_table)
        story.append(Spacer(1, 8))

        grid_data = [
            [
                Paragraph(f"<b>Revenue Health</b><br/><font size=12 color='{get_score_color(ind_scores.get('revenue_health', 0.0))}'><b>{ind_scores.get('revenue_health', 0.0):.1f}</b></font>", styles['Body']),
                Paragraph(f"<b>Growth Momentum</b><br/><font size=12 color='{get_score_color(ind_scores.get('growth_momentum', 0.0))}'><b>{ind_scores.get('growth_momentum', 0.0):.1f}</b></font>", styles['Body']),
                Paragraph(f"<b>Forecast Health</b><br/><font size=12 color='{get_score_color(ind_scores.get('forecast_health', 0.0))}'><b>{ind_scores.get('forecast_health', 0.0):.1f}</b></font>", styles['Body'])
            ],
            [
                Paragraph(f"<b>Forecast Confidence</b><br/><font size=12 color='{get_score_color(ind_scores.get('forecast_confidence', 0.0))}'><b>{ind_scores.get('forecast_confidence', 0.0):.1f}</b></font>", styles['Body']),
                Paragraph(f"<b>Customer Divers.</b><br/><font size=12 color='{get_score_color(ind_scores.get('customer_diversification', 0.0))}'><b>{ind_scores.get('customer_diversification', 0.0):.1f}</b></font>", styles['Body']),
                Paragraph(f"<b>Geographic Divers.</b><br/><font size=12 color='{get_score_color(ind_scores.get('geographic_diversification', 0.0))}'><b>{ind_scores.get('geographic_diversification', 0.0):.1f}</b></font>", styles['Body'])
            ],
            [
                Paragraph(f"<b>Category Divers.</b><br/><font size=12 color='{get_score_color(ind_scores.get('category_diversification', 0.0))}'><b>{ind_scores.get('category_diversification', 0.0):.1f}</b></font>", styles['Body']),
                Paragraph(f"<b>Concentration Risk</b><br/><font size=12 color='{get_score_color(ind_scores.get('concentration_risk', 0.0))}'><b>{ind_scores.get('concentration_risk', 0.0):.1f}</b></font>", styles['Body']),
                Paragraph(f"<b>Operational Stability</b><br/><font size=12 color='{get_score_color(ind_scores.get('operational_stability', 0.0))}'><b>{ind_scores.get('operational_stability', 0.0):.1f}</b></font>", styles['Body'])
            ]
        ]
        grid_table = Table(grid_data, colWidths=[168, 168, 168])
        grid_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), bg_light),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#BDC3C7")),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#ECF0F1")),
            ('PADDING', (0,0), (-1,-1), 8),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        story.append(grid_table)
        
        # Snapshot end, force PageBreak to segregate Remaining Sections
        story.append(PageBreak())

        # --- PAGE 3: REMAINING SECTIONS ---
        # 3. EXECUTIVE PERFORMANCE DASHBOARD
        story.append(Paragraph("3. Executive Performance Dashboard", styles['H1']))
        append_section_narrative("Section Three")
        
        dash_rows = [
            ["Business Metric", "Ledger Value", "Key Operational Context"],
            ["Total Summed Revenue", f"{kpis.get('total_revenue', kpis.get('total_target_value', 0.0)):,.2f} {unit}", "Aggregated transaction values over full history."],
            ["Average Basket (AOV)", f"{kpis.get('average_order_value', 0.0):,.2f} {unit}", "Average gross value generated per unique order."],
            ["Forecast Growth Trend", f"{kpis.get('forecast_growth', 0.0):+.2f}%", "Extrapolated growth rate over the upcoming forecast horizon."],
            ["Historical Volatility (CV)", f"{kpis.get('volatility', 0.0):.2f}%", "Revenue coefficient of variation representing stability risk."],
            ["Top-Performing Region", str(kpis.get('top_region', 'N/A')), "Highest contributing regional geography by total revenue."],
            ["Top-Performing Category", str(kpis.get('top_category', 'N/A')), "Primary category driver by transaction volumes."],
            ["Largest Customer Demographic", str(kpis.get('top_customer_persona', 'N/A')), "Demographic segment representing the largest consumer bracket."]
        ]
        dash_table = Table(dash_rows, colWidths=[150, 120, 234])
        dash_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), primary_color),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
            ('PADDING', (0,0), (-1,-1), 5),
            ('BACKGROUND', (0,1), (-1,-1), bg_light),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,0), 9),
            ('FONTSIZE', (0,1), (-1,-1), 8.5),
        ]))
        story.append(dash_table)
        story.append(Spacer(1, 10))

        # 4. FINANCIAL PERFORMANCE REVIEW
        story.append(Paragraph("4. Financial Performance Review", styles['H1']))
        append_section_narrative("Section Four")
        story.append(PageBreak())

        # 5. REGIONAL PERFORMANCE ANALYSIS
        if has_state:
            story.append(Paragraph("5. Regional Performance Analysis", styles['H1']))
            append_section_narrative("Section Five")
            
            if "top_states_revenue" in chart_paths:
                story.append(Image(chart_paths["top_states_revenue"], width=5.5*inch, height=2.8*inch))
                story.append(Spacer(1, 8))

            reg_data = payload.get("regional_intelligence", {})
            top_sts = reg_data.get("top_states", [])
            if top_sts:
                reg_rows = [["State/Region", "Revenue", "Contribution %", "AOV", "Top Category (AOV)"]]
                for s in top_sts[:5]:
                    reg_rows.append([
                        s.get("state"),
                        f"{s.get('revenue'):,.2f} {unit}",
                        f"{s.get('contribution_pct'):.2f}%",
                        f"{s.get('aov'):,.2f} {unit}",
                        f"{s.get('top_category')} ({s.get('top_category_aov'):,.0f} {unit})"
                    ])
                t_reg = Table(reg_rows, colWidths=[110, 100, 80, 80, 134])
                t_reg.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), primary_color),
                    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                    ('PADDING', (0,0), (-1,-1), 5),
                    ('BACKGROUND', (0,1), (-1,-1), bg_light),
                ]))
                story.append(t_reg)
                story.append(Spacer(1, 8))

            # Underperforming regional opportunity sizing table (Enhancement A)
            opp_eng = payload.get("regional_opportunity_engine", {})
            opp_sizing = opp_eng.get("opportunity_sizing", [])
            if opp_sizing:
                story.append(Paragraph("<b>Underperforming Regional Opportunity Sizing</b>", styles['H2']))
                opp_rows = [["State", "Current Revenue", "Average Benchmark", "Revenue Gap", "Potential Opportunity"]]
                for o in opp_sizing[:5]:
                    opp_rows.append([
                        o.get("state"),
                        f"{o.get('current_revenue'):,.2f} {unit}",
                        f"{o.get('average_state_revenue'):,.2f} {unit}",
                        f"{o.get('revenue_gap'):,.2f} {unit}",
                        f"{o.get('potential_opportunity'):,.2f} {unit}"
                    ])
                t_opp = Table(opp_rows, colWidths=[100, 100, 100, 100, 104])
                t_opp.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#7F8C8D")),
                    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                    ('PADDING', (0,0), (-1,-1), 5),
                    ('BACKGROUND', (0,1), (-1,-1), bg_light),
                ]))
                story.append(t_opp)
                story.append(Spacer(1, 5))
            story.append(PageBreak())

        # 6. REGIONAL CATEGORY MATRIX
        rc_matrix_data = payload.get("regional_category_matrix", {})
        matrix_list = rc_matrix_data.get("matrix", [])
        if has_state and has_category and matrix_list:
            story.append(Paragraph("6. Regional Category Strategy Matrix", styles['H1']))
            append_section_narrative("Section Six")
            
            mat_rows = [["State/Region", "Dominant Category", "Category Revenue", "Revenue Share %", "Highest AOV Category", "Weakest Category"]]
            for row in matrix_list:
                mat_rows.append([
                    row.get("state"),
                    row.get("top_category"),
                    f"{row.get('top_category_revenue'):,.2f} {unit}",
                    f"{row.get('top_category_share_pct'):.2f}%",
                    row.get("highest_aov_category"),
                    row.get("weakest_category")
                ])
            t_mat = Table(mat_rows, colWidths=[100, 100, 80, 64, 80, 80])
            t_mat.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), primary_color),
                ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                ('PADDING', (0,0), (-1,-1), 5),
                ('BACKGROUND', (0,1), (-1,-1), bg_light),
            ]))
            story.append(t_mat)
            story.append(PageBreak())

        # 7. PRODUCT PORTFOLIO CLASSIFICATION
        if has_category:
            story.append(Paragraph("7. Product Portfolio Classification", styles['H1']))
            append_section_narrative("Section Seven")
            
            if "top_categories_revenue" in chart_paths:
                story.append(Image(chart_paths["top_categories_revenue"], width=5.5*inch, height=2.8*inch))
                story.append(Spacer(1, 8))

            p_analysis = payload.get("portfolio_analysis", {})
            story.append(Paragraph("<b>Category Classification Scorecard:</b>", styles['H2']))
            story.append(Paragraph(f"🌟 <b>Core Revenue Drivers (Share &gt;= 20%):</b> {', '.join(p_analysis.get('core_drivers', [])) or 'None'}", styles['Body']))
            story.append(Paragraph(f"💎 <b>Premium Categories (AOV &gt; 1.2x average):</b> {', '.join(p_analysis.get('premium_categories', [])) or 'None'}", styles['Body']))
            story.append(Paragraph(f"📉 <b>Underperforming Categories:</b> {', '.join(p_analysis.get('underperforming_categories', [])) or 'None'}", styles['Body']))
            if p_analysis.get('concentration_risks'):
                story.append(Paragraph(f"⚠️ <b>Concentration Risks (Share &gt;= 40%):</b> {', '.join(p_analysis.get('concentration_risks'))}", styles['Body']))
            story.append(PageBreak())

        # 8. CUSTOMER COHORT DEMOGRAPHICS
        if has_age:
            story.append(Paragraph("8. Customer Cohort Demographics", styles['H1']))
            append_section_narrative("Section Eight")
            
            if "age_segment_revenue" in chart_paths:
                story.append(Image(chart_paths["age_segment_revenue"], width=5.5*inch, height=2.8*inch))
                story.append(Spacer(1, 8))

            cust_data = payload.get("customer_intelligence", {})
            cohorts = cust_data.get("cohorts", [])
            if cohorts:
                cust_rows = [["Age Cohort Group", "Summed Revenue", "Revenue Share %", "AOV Value", "Transaction Count"]]
                for c in cohorts:
                    cust_rows.append([
                        c.get("cohort"),
                        f"{c.get('revenue'):,.2f} {unit}",
                        f"{c.get('share_pct'):.2f}%",
                        f"{c.get('aov'):,.2f} {unit}",
                        f"{c.get('transaction_count'):,}"
                    ])
                t_cust = Table(cust_rows, colWidths=[110, 100, 90, 100, 104])
                t_cust.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), primary_color),
                    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                    ('PADDING', (0,0), (-1,-1), 5),
                    ('BACKGROUND', (0,1), (-1,-1), bg_light),
                ]))
                story.append(t_cust)
            story.append(PageBreak())

        # 9. GENDER-CATEGORY INTERSECTIONS
        if has_gender:
            story.append(Paragraph("9. Gender-Category Intersections", styles['H1']))
            append_section_narrative("Section Nine")
            
            if "gender_revenue_distribution" in chart_paths:
                story.append(Image(chart_paths["gender_revenue_distribution"], width=5.5*inch, height=2.8*inch))
                story.append(Spacer(1, 8))

            g_data = payload.get("gender_category_analysis", {})
            g_cohorts = g_data.get("cohorts", [])
            if g_cohorts:
                g_rows = [["Gender Cohort", "Revenue Share %", "Average AOV", "Top Category by Volume (Revenue)"]]
                for gc in g_cohorts:
                    g_rows.append([
                        gc.get("gender"),
                        f"{gc.get('share_pct'):.2f}%",
                        f"{gc.get('aov'):,.2f} {unit}",
                        f"{gc.get('top_category_sum')} ({gc.get('top_category_sum_revenue'):,.0f} {unit})"
                    ])
                t_g = Table(g_rows, colWidths=[100, 100, 100, 204])
                t_g.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), primary_color),
                    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                    ('PADDING', (0,0), (-1,-1), 5),
                    ('BACKGROUND', (0,1), (-1,-1), bg_light),
                ]))
                story.append(t_g)
            story.append(PageBreak())

        # 10. EXECUTIVE BENCHMARKING SCORECARD
        bench = payload.get("benchmark_analysis", {})
        if bench and any(bench.values()):
            story.append(Paragraph("10. Executive Benchmarking Scorecard", styles['H1']))
            append_section_narrative("Section Ten")
            
            bench_rows = [["Benchmark Entity", "Entity AOV", "Co. Avg AOV", "AOV Diff %", "Revenue Diff %", "Strategic Interpretation"]]
            for s in bench.get("top_states", [])[:2]:
                bench_rows.append([
                    Paragraph(f"🌍 {s.get('entity')} (State)", styles['Body']),
                    Paragraph(f"{s.get('entity_aov'):,.2f}", styles['Body']),
                    Paragraph(f"{s.get('company_avg_aov'):,.2f}", styles['Body']),
                    Paragraph(f"{s.get('aov_diff_pct'):+.1f}%", styles['Body']),
                    Paragraph(f"{s.get('revenue_diff_pct'):+.1f}%", styles['Body']),
                    Paragraph(s.get("interpretation"), styles['Body'])
                ])
            for c in bench.get("top_categories", [])[:2]:
                bench_rows.append([
                    Paragraph(f"📦 {c.get('entity')} (Cat)", styles['Body']),
                    Paragraph(f"{c.get('entity_aov'):,.2f}", styles['Body']),
                    Paragraph(f"{c.get('company_avg_aov'):,.2f}", styles['Body']),
                    Paragraph(f"{c.get('aov_diff_pct'):+.1f}%", styles['Body']),
                    Paragraph(f"{c.get('revenue_diff_pct'):+.1f}%", styles['Body']),
                    Paragraph(c.get("interpretation"), styles['Body'])
                ])
            for a in bench.get("top_age_segments", [])[:2]:
                bench_rows.append([
                    Paragraph(f"👥 {a.get('entity')} (Age)", styles['Body']),
                    Paragraph(f"{a.get('entity_aov'):,.2f}", styles['Body']),
                    Paragraph(f"{a.get('company_avg_aov'):,.2f}", styles['Body']),
                    Paragraph(f"{a.get('aov_diff_pct'):+.1f}%", styles['Body']),
                    Paragraph(f"{a.get('revenue_diff_pct'):+.1f}%", styles['Body']),
                    Paragraph(a.get("interpretation"), styles['Body'])
                ])
            for g in bench.get("top_gender_segments", [])[:2]:
                bench_rows.append([
                    Paragraph(f"⚧ {g.get('entity')} (Gender)", styles['Body']),
                    Paragraph(f"{g.get('entity_aov'):,.2f}", styles['Body']),
                    Paragraph(f"{g.get('company_avg_aov'):,.2f}", styles['Body']),
                    Paragraph(f"{g.get('aov_diff_pct'):+.1f}%", styles['Body']),
                    Paragraph(f"{g.get('revenue_diff_pct'):+.1f}%", styles['Body']),
                    Paragraph(g.get("interpretation"), styles['Body'])
                ])
            t_bench = Table(bench_rows, colWidths=[100, 70, 70, 70, 70, 124])
            t_bench.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), primary_color),
                ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                ('PADDING', (0,0), (-1,-1), 6),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('BACKGROUND', (0,1), (-1,-1), bg_light),
            ]))
            story.append(t_bench)
            story.append(PageBreak())

        # 11. REVENUE CONCENTRATION & PARETO ANALYSIS
        story.append(Paragraph("11. Revenue Concentration & Pareto Analysis", styles['H1']))
        append_section_narrative("Section Eleven")
        
        if "revenue_concentration" in chart_paths:
            story.append(Image(chart_paths["revenue_concentration"], width=5.5*inch, height=2.8*inch))
            story.append(Spacer(1, 8))

        rc = payload.get("revenue_concentration", {})
        rc_rows = [
            ["Concentration Dimension", "Revenue Contribution Share %", "Risk Classification"],
            ["Top 3 States Share", f"{rc.get('top_3_states_contribution_pct'):.2f}%", rc.get("risk_classification")],
            ["Top 5 States Share", f"{rc.get('top_5_states_contribution_pct'):.2f}%", rc.get("risk_classification")],
            ["Top 3 Categories Share", f"{rc.get('top_3_categories_contribution_pct'):.2f}%", rc.get("risk_classification")],
            ["Top 5 Categories Share", f"{rc.get('top_5_categories_contribution_pct'):.2f}%", rc.get("risk_classification")],
            ["Pareto Index (Top 20% Segments)", f"{rc.get('pareto_top_20_segment_pairs_pct'):.2f}%", rc.get("risk_classification")]
        ]
        t_rc = Table(rc_rows, colWidths=[180, 140, 184])
        t_rc.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), primary_color),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
            ('PADDING', (0,0), (-1,-1), 6),
            ('BACKGROUND', (0,1), (-1,-1), bg_light),
        ]))
        story.append(t_rc)
        story.append(PageBreak())

        # 12. STRATEGIC & OPERATIONAL DRIVERS
        story.append(Paragraph("12. Strategic & Operational Drivers", styles['H1']))
        append_section_narrative("Section Twelve")
        
        if "driver_importance" in chart_paths:
            story.append(Image(chart_paths["driver_importance"], width=5.5*inch, height=2.8*inch))
            story.append(Spacer(1, 8))

        drivers_list = payload.get("drivers", [])
        if drivers_list:
            table_rows = [["Feature Name", "Relative Importance", "Business Explanation", "Recommended Action"]]
            for d in drivers_list[:4]:
                table_rows.append([
                    Paragraph(d.get("feature", "N/A"), styles['Body']),
                    Paragraph(f"{d.get('importance', 0.0):.2f}%", styles['Body']),
                    Paragraph(d.get("business_explanation", "N/A"), styles['Body']),
                    Paragraph(d.get("business_action", "N/A"), styles['Body'])
                ])
            t = Table(table_rows, colWidths=[100, 70, 160, 174])
            t.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), primary_color),
                ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                ('PADDING', (0,0), (-1,-1), 6),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('BACKGROUND', (0,1), (-1,-1), bg_light),
            ]))
            story.append(t)
        story.append(PageBreak())

        # 13. ENHANCED FORECAST SCENARIOS
        if has_forecast:
            story.append(Paragraph("13. Enhanced Forecast Scenarios", styles['H1']))
            append_section_narrative("Section Thirteen")
            
            if "forecast_trend" in chart_paths:
                story.append(Image(chart_paths["forecast_trend"], width=5.5*inch, height=2.8*inch))
                story.append(Spacer(1, 8))

            f_scenarios = payload.get("forecast_scenarios", {})
            fc = payload.get("forecast", {})
            sc_rows = [
                ["Forecast Scenario Horizon", "Projected Total Revenue Sum", "Confidence Score Index", "Risk Label Assessment"],
                ["Worst-Case (Lower CI Limit)", f"{f_scenarios.get('worst_case_total'):,.2f} {unit}", f"{fc.get('confidence_score'):.1f}/100", f_scenarios.get("risk_level")],
                ["Base-Case (Expected Mean)", f"{f_scenarios.get('base_case_total'):,.2f} {unit}", f"{fc.get('confidence_score'):.1f}/100", f_scenarios.get("risk_level")],
                ["Best-Case (Upper CI Limit)", f"{f_scenarios.get('best_case_total'):,.2f} {unit}", f"{fc.get('confidence_score'):.1f}/100", f_scenarios.get("risk_level")]
            ]
            t_sc = Table(sc_rows, colWidths=[150, 140, 100, 114])
            t_sc.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), primary_color),
                ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                ('PADDING', (0,0), (-1,-1), 6),
                ('BACKGROUND', (0,1), (-1,-1), bg_light),
            ]))
            story.append(t_sc)
            story.append(Spacer(1, 8))

            # Forecast Business Impact table (Task 6)
            f_impact = payload.get("forecast_business_impact", {})
            if f_impact:
                story.append(Paragraph("<b>Forecast Business Impact Assessment</b>", styles['H2']))
                imp_rows = [
                    ["Metric Parameter", "Projections / Limits", "Variance Impact %"],
                    ["Base-Case Projected Revenue", f"{f_impact.get('base_case_revenue'):,.2f} {unit}", "Base baseline reference"],
                    ["Best-Case Revenue Opportunity", f"{f_impact.get('best_case_revenue'):,.2f} {unit}", f"+{f_impact.get('upside_pct'):.1f}% (Upside Opportunity)"],
                    ["Worst-Case Downside Risk Limit", f"{f_impact.get('worst_case_revenue'):,.2f} {unit}", f"-{f_impact.get('downside_pct'):.1f}% (Downside Exposure)"],
                    ["Calculated Revenue Opportunity Upside", f"{f_impact.get('revenue_opportunity'):,.2f} {unit}", "Potential Planning Upside"],
                    ["Calculated Revenue At Risk Downside", f"{f_impact.get('revenue_at_risk'):,.2f} {unit}", "Maximum Risk Protection Required"]
                ]
                t_imp = Table(imp_rows, colWidths=[200, 154, 150])
                t_imp.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#34495E")),
                    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                    ('PADDING', (0,0), (-1,-1), 5),
                    ('BACKGROUND', (0,1), (-1,-1), bg_light),
                ]))
                story.append(t_imp)
            story.append(PageBreak())

        # 14. BOARD-LEVEL STRATEGIC RECOMMENDATIONS
        story.append(Paragraph("14. Board-Level Strategic Recommendations", styles['H1']))
        append_section_narrative("Section Fourteen")
        
        # Priority road map table (Task 4)
        prio_list = payload.get("executive_priorities", [])
        if prio_list:
            story.append(Paragraph("<b>Executive Priority road map & Actions Matrix</b>", styles['H2']))
            prio_rows = [["Timeline", "Priority", "Business Area", "Action Initiative", "Supporting Metric"]]
            for p in prio_list:
                prio_rows.append([
                    Paragraph(p.get("timeline"), styles['Body']),
                    Paragraph(f"<b>{p.get('priority')}</b>", styles['Body']),
                    Paragraph(p.get("business_area"), styles['Body']),
                    Paragraph(f"<b>{p.get('action')}</b><br/><font size=8>{p.get('expected_outcome')}</font>", styles['Body']),
                    Paragraph(p.get("supporting_metric"), styles['Body'])
                ])
            t_prio = Table(prio_rows, colWidths=[70, 50, 90, 200, 94])
            t_prio.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), primary_color),
                ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
                ('PADDING', (0,0), (-1,-1), 5),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('BACKGROUND', (0,1), (-1,-1), bg_light),
            ]))
            story.append(t_prio)
            story.append(Spacer(1, 8))

        recs = payload.get("recommendations", {})
        if recs:
            story.append(Paragraph("🚨 RISK ALERTS & CONTEXT", styles['H2']))
            for alert in recs.get("risk_alerts", []):
                txt = alert.get("text", "") if isinstance(alert, dict) else str(alert)
                story.append(Paragraph(f"• {txt}", styles['CustomBullet']))
            story.append(Spacer(1, 5))

            story.append(Paragraph("💡 PERFORMANCE OPPORTUNITIES", styles['H2']))
            for opp in recs.get("opportunities", []):
                txt = opp.get("text", "") if isinstance(opp, dict) else str(opp)
                story.append(Paragraph(f"• {txt}", styles['CustomBullet']))
            story.append(Spacer(1, 5))

            story.append(Paragraph("⚙️ OPERATIONAL ACTIONS", styles['H2']))
            for act in recs.get("strategic_actions", []) + recs.get("operational_actions", []):
                txt = act.get("text", "") if isinstance(act, dict) else str(act)
                story.append(Paragraph(f"• {txt}", styles['CustomBullet']))

        # Build PDF using NumberedCanvas
        doc.build(story, canvasmaker=NumberedCanvas)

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
