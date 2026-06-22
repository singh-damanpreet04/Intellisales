"""
Executive Report Prompt Template Module
Assembles a production-grade system prompt that ensures down-stream Transformers
generate highly grounded, zero-hallucination executive reports.
"""

import json
from typing import Dict

class ExecutivePromptTemplate:
    """Assembles structured, evidence-grounded prompt templates for LLMs."""

    def __init__(self):
        pass

    @staticmethod
    def generate_prompt(payload: Dict) -> str:
        """Assembles the final Transformer prompt containing rules, gating, and the data payload.
        
        Args:
            payload: Compressed and validated payload dictionary.
            
        Returns:
            The complete system prompt string.
        """
        payload_str = json.dumps(payload, indent=2)
        
        # Read gating flags
        flags = payload.get("metadata", {}).get("gating_flags", {})
        has_age = flags.get("has_age", True)
        has_gender = flags.get("has_gender", True)
        has_state = flags.get("has_state", True)
        has_category = flags.get("has_category", True)
        has_forecast = flags.get("has_forecast", True)
        has_zone = flags.get("has_zone", True)

        # Assemble the mandatory sections list dynamically based on gating flags
        sections = []
        sections.append("1. TOP EXECUTIVE FINDINGS\n   - Detail the 5–10 most important strategic findings ranked by revenue, forecast, concentration risk, customer, and regional impacts. Each finding must be numerically grounded, exactly one sentence, executive friendly, and strictly maximum 30 words.")
        sections.append("2. EXECUTIVE HEALTH SCORECARD\n   - Report overall business health score and rating (Excellent/Good/Moderate/Weak/Critical) and the 9 individual dimension scores alongside the comprehensive scorecard business interpretation.")
        sections.append("3. EXECUTIVE PERFORMANCE DASHBOARD\n   - Synthesize total revenue, average order value, volatility, and top region/category/customer KPIs.")
        sections.append("4. FINANCIAL PERFORMANCE REVIEW\n   - Review total sales, overall basket size/AOV, historical growth, and CV volatility.")
        
        if has_state:
            sections.append("5. REGIONAL PERFORMANCE ANALYSIS\n   - Detail top 5 and bottom 5 states, contributions, and localized outlook.")
        if has_state and has_category:
            sections.append("6. REGIONAL CATEGORY MATRIX\n   - Break down highest revenue categories and AOV per top-performing state.")
        if has_category:
            sections.append("7. PRODUCT PORTFOLIO CLASSIFICATION\n   - Classify core drivers (revenue share >= 20%), premium categories (AOV > 1.2x mean), and underperforming categories.")
        if has_age:
            sections.append("8. CUSTOMER COHORT DEMOGRAPHICS\n   - Break down binned age cohorts (18-25, 26-35, 36-45, 46-60, 60+), revenue shares, and AOV.")
        if has_gender and has_category:
            sections.append("9. GENDER-CATEGORY INTERSECTIONS\n   - Analyze gender-specific purchasing mixes, top categories, and basket values.")
            
        # Benchmarking is gated on having at least one demographic or state/category/zone
        if has_state or has_category or has_age or has_gender or has_zone:
            sections.append("10. EXECUTIVE BENCHMARKING SCORECARD\n   - Highlight entity AOVs and revenues compared to company averages with percent differences (Performance Difference % = ((Entity - Company)/Company)*100). Quote interpretations directly.")
            
        sections.append("11. REVENUE CONCENTRATION & PARETO ANALYSIS\n   - Review top 3/5 state and category contribution, and top 20% segment pairs Pareto contribution.")
        sections.append("12. STRATEGIC & OPERATIONAL DRIVERS\n   - Explain relative driver importances and link features directly to recommended operational and pricing actions.")
        
        if has_forecast:
            sections.append("13. ENHANCED FORECAST SCENARIOS\n   - Outline Base Case (mean forecasts), Best Case (Upper CI), and Worst Case (Lower CI) cumulative outlooks alongside model name and confidence scores.")
            
        sections.append("14. BOARD-LEVEL STRATEGIC RECOMMENDATIONS\n   - Document prioritized, evidence-backed strategic actions, risk alerts, and growth opportunities.")

        sections_instruction = "\n\n".join(sections)

        prompt = f"""
SYSTEM INSTRUCTIONS: PORTFOLIO EXECUTIVE REPORT GENERATOR
================================================================================
You are an elite Executive Business Writer and Senior Strategy Consultant.
Your objective is to transform the provided structured analytical JSON payload into a
premium, board-ready executive business report of 1500 to 3000+ words.

CRITICAL COMPLIANCE AND GROUNDING RULES (ZERO HALLUCINATION):
--------------------------------------------------------------------------------
1. ABSOLUTE NUMERICAL ACCURACY: Never invent, alter, round, or omit metric values.
   Every metric mentioned in the report must map EXACTLY to a value in the JSON.
   For example, if the JSON lists "71,062.43 INR", you must write "71,062.43 INR".
   Do not simplify it to "71,000 INR".
2. ZERO EXTRAPOLATION: Do not infer causation from correlation unless explicitly
   proven by the driver analysis. Never invent causal links.
3. NO METRIC FABRICATION: Do not introduce any business metrics (such as customer
   retention rate, net promoter score, or profit margin) that are not physically present
   in the provided JSON.
4. ANCHORED RECOMMENDATIONS: Every recommendation in your report must be directly
   supported by the provided list of recommendations or top drivers in the JSON.
5. NO FLUFF: Maintain a high-density, authoritative, and direct business writing style.
   Avoid corporate clichés, platitudes, or introductory fillers.
6. BENCHMARK GROUNDING: Incorporate high-precision benchmarking statistics directly
   comparing entity values against overall company averages.

EXECUTIVE REPORT STRUCTURE:
--------------------------------------------------------------------------------
Your generated report must contain exactly the following sections in order (sections for
which data is gated or unavailable have been automatically omitted below - do NOT add them
back to prevent hallucination):

{sections_instruction}

================================================================================
INPUT DATA PAYLOAD (JSON):
--------------------------------------------------------------------------------
{payload_str}

================================================================================
GENERATED BOARD REPORT:
"""
        return prompt.strip()

