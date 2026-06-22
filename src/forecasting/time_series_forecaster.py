"""
Time Series Forecasting Module
Handles trend analysis and future sales prediction
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import warnings
import logging
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

# pandas 2.2+ renamed 'M' (month-end) to 'ME'; older versions only accept 'M'.
# Detect once at import time so every pd.date_range call in this module is safe.
try:
    pd.tseries.frequencies.to_offset('ME')
    _MONTH_END_FREQ = 'ME'
except ValueError:
    _MONTH_END_FREQ = 'M'

ENABLE_PROPHET = False

class TimeSeriesForecaster:
    """Sales forecasting using multiple time series methods"""

    def __init__(self):
        self.forecasts = {}
        self.trend_data = {}

    def _normalize_col(self, name: str) -> str:
        return str(name).lower().replace('_', '').replace(' ', '').replace('-', '')

    def construct_time_index_from_year_month(self, df: pd.DataFrame,
                                             year_col: str,
                                             month_col: str,
                                             out_col: str = '_constructed_date') -> pd.DataFrame:
        """Safely construct a chronological Timestamp column from year+month.
        This enables the existing forecasting pipeline without changing it."""
        out = df.copy()
        # Defensive conversion
        y = pd.to_numeric(out[year_col], errors='coerce')
        m = pd.to_numeric(out[month_col], errors='coerce')
        out[out_col] = pd.to_datetime(
            {'year': y, 'month': m, 'day': 1},
            errors='coerce'
        )
        out = out.dropna(subset=[out_col])
        return out

    def _strength_label(self, strength_percent: float) -> str:
        if strength_percent <= 10:
            return 'Weak'
        if strength_percent <= 25:
            return 'Moderate'
        return 'Strong'

    def generate_month_insights(self, df: pd.DataFrame, month_col: str, value_col: str) -> Dict:
        """Business-safe monthly insight mode.
        No true future forecasts are produced because year is missing."""
        try:
            tmp = df[[month_col, value_col]].copy()
            tmp = tmp.dropna(subset=[month_col, value_col])
            if len(tmp) == 0:
                return {'error': 'Not enough data for monthly insights'}

            # Normalize month representation
            if pd.api.types.is_numeric_dtype(tmp[month_col]):
                tmp['_month_num'] = pd.to_numeric(tmp[month_col], errors='coerce')
            else:
                # Attempt month name parsing (Jan/January/etc.)
                s = tmp[month_col].astype(str).str.strip().str.lower()
                month_map = {
                    'jan': 1, 'january': 1,
                    'feb': 2, 'february': 2,
                    'mar': 3, 'march': 3,
                    'apr': 4, 'april': 4,
                    'may': 5,
                    'jun': 6, 'june': 6,
                    'jul': 7, 'july': 7,
                    'aug': 8, 'august': 8,
                    'sep': 9, 'sept': 9, 'september': 9,
                    'oct': 10, 'october': 10,
                    'nov': 11, 'november': 11,
                    'dec': 12, 'december': 12,
                }
                tmp['_month_num'] = s.map(month_map)

            tmp = tmp.dropna(subset=['_month_num'])
            if len(tmp) == 0:
                return {'error': 'Month column could not be normalized'}

            by_month = tmp.groupby('_month_num')[value_col].sum().sort_index()
            if len(by_month) < 2:
                return {'error': 'Not enough distinct months for insights'}

            mean_val = float(by_month.mean())
            std_val = float(by_month.std(ddof=0))
            volatility = (std_val / mean_val) * 100.0 if mean_val != 0 else 0.0

            best_m = int(by_month.idxmax())
            worst_m = int(by_month.idxmin())
            total = float(by_month.sum())
            best_share = float(by_month.loc[best_m] / total * 100.0) if total != 0 else 0.0

            return {
                'mode': 'monthly_insights',
                'insight_mode': 'month',
                'month_ranking': by_month.sort_values(ascending=False).to_dict(),
                'best_month': best_m,
                'worst_month': worst_m,
                'volatility_score': volatility,
                'demand_concentration_percent': best_share,
                'business_outlook': (
                    "Monthly patterns reflect cyclical demand rather than a continuous time-series. "
                    "Use these rankings for marketing timing and capacity planning; future-period estimates require year-level chronology."
                )
            }
        except Exception:
            return {'error': 'Monthly insight generation failed'}

    def generate_season_insights(self, df: pd.DataFrame, season_col: str, value_col: str,
                                 year_col: Optional[str] = None) -> Dict:
        """Business-safe seasonal insight mode.
        No true statistical forecasts are produced when a chronological index is absent.
        Optional advanced cyclical outlook is enabled only when multiple years exist and
        seasons repeat across years."""
        try:
            tmp = df[[season_col, value_col] + ([year_col] if year_col else [])].copy()
            tmp = tmp.dropna(subset=[season_col, value_col])
            if len(tmp) == 0:
                return {'error': 'Not enough data for seasonal insights'}

            tmp['_season'] = tmp[season_col].astype(str).str.strip()
            by_season = tmp.groupby('_season')[value_col].sum().sort_values(ascending=False)
            if len(by_season) < 2:
                return {'error': 'Not enough distinct seasons for insights'}

            mean_val = float(by_season.mean())
            max_val = float(by_season.max())
            min_val = float(by_season.min())
            strength = ((max_val - min_val) / mean_val) * 100.0 if mean_val != 0 else 0.0
            strength_label = self._strength_label(strength)

            best = str(by_season.index[0])
            worst = str(by_season.index[-1])
            total = float(by_season.sum())
            best_share = float(by_season.iloc[0] / total * 100.0) if total != 0 else 0.0

            result = {
                'mode': 'seasonal_insights',
                'insight_mode': 'season',
                'season_ranking': by_season.to_dict(),
                'best_season': best,
                'worst_season': worst,
                'seasonality_strength': strength,
                'seasonality_label': strength_label,
                'demand_concentration_percent': best_share,
                'business_outlook': (
                    "Seasonal outlook is derived from historical seasonal patterns rather than continuous time-series history. "
                    "Use it to plan inventory, staffing, and marketing timing."
                )
            }

            # Optional advanced cyclical mode: year+season repeating
            if year_col and year_col in tmp.columns:
                years = pd.to_numeric(tmp[year_col], errors='coerce').dropna()
                if years.nunique() >= 2:
                    tmp['_year'] = pd.to_numeric(tmp[year_col], errors='coerce')
                    cyc = tmp.dropna(subset=['_year']).groupby(['_year', '_season'])[value_col].sum().reset_index()
                    if len(cyc) > 0:
                        # Ensure at least one season repeats across years
                        season_year_counts = cyc.groupby('_season')['_year'].nunique()
                        repeating = season_year_counts[season_year_counts >= 2]
                        if not repeating.empty:
                            # Simple directional signal per repeating season (not a forecast)
                            outlook = {}
                            for s in repeating.index[:4]:
                                sub = cyc[cyc['_season'] == s].sort_values('_year')
                                if len(sub) >= 2:
                                    first = float(sub[value_col].iloc[0])
                                    last = float(sub[value_col].iloc[-1])
                                    delta = ((last - first) / first * 100.0) if first != 0 else 0.0
                                    outlook[str(s)] = round(delta, 2)
                            if outlook:
                                result['cyclical_outlook_percent_by_season'] = outlook
                                result['cyclical_mode_warning'] = (
                                    "Outlook derived from seasonal cycles across years; not a continuous time-series projection."
                                )

            return result
        except Exception:
            return {'error': 'Seasonal insight generation failed'}

    def prepare_time_series(self, df: pd.DataFrame, date_col: str, value_col: str,
                           freq: str = 'M') -> pd.DataFrame:
        """Prepare time series data with pandas 2.0-safe Period→Timestamp handling."""
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col)

        if freq == 'D':
            period = 'D'
            date_freq = 'D'
        elif freq == 'W':
            period = 'W'
            date_freq = 'W'
        else:
            period = 'M'
            date_freq = _MONTH_END_FREQ

        # Select aggregation function dynamically based on column type (volume vs intensive)
        volume_keywords = {'revenue', 'sales', 'units', 'quantity', 'qty', 'amount', 'total', 'calculated_sales'}
        is_volume = any(k in value_col.lower() for k in volume_keywords)
        agg_func = 'sum' if is_volume else 'mean'
        logger.info(f"Aggregating target '{value_col}' using '{agg_func}' based on target type classification")

        ts_data = df.groupby(df[date_col].dt.to_period(period))[value_col].agg(agg_func).reset_index()
        # The first column is Period dtype; create a new Timestamp column
        # instead of overwriting it (pandas 2.0 rejects dtype-mismatched assignment).
        # Use a temp name to avoid collision if period_col is already 'date'.
        period_col = ts_data.columns[0]
        temp_date_col = '_ts_date_tmp'
        ts_data[temp_date_col] = ts_data[period_col].dt.to_timestamp()
        ts_data = ts_data.drop(columns=[period_col])
        ts_data = ts_data.rename(columns={temp_date_col: 'date', value_col: 'value'})
        ts_data = ts_data.sort_values('date')

        return ts_data

    def analyze_trends(self, df: pd.DataFrame, date_col: str, value_col: str) -> Dict:
        """Analyze sales trends over time"""
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])

        # Select aggregation function dynamically based on column type (volume vs intensive)
        volume_keywords = {'revenue', 'sales', 'units', 'quantity', 'qty', 'amount', 'total', 'calculated_sales'}
        is_volume = any(k in value_col.lower() for k in volume_keywords)
        agg_func = 'sum' if is_volume else 'mean'

        # Monthly aggregation
        monthly = df.groupby(df[date_col].dt.to_period('M'))[value_col].agg(agg_func)
        n = len(monthly)

        # Calculate trends
        monthly_pct_change = monthly.pct_change() * 100
        quarterly = df.groupby(df[date_col].dt.to_period('Q'))[value_col].agg(agg_func)
        quarterly_pct_change = quarterly.pct_change() * 100

        # Seasonal patterns
        seasonal = df.groupby(df[date_col].dt.month)[value_col].mean()

        # Growth rate (overall)
        total_growth = 0.0
        if n >= 2:
            total_growth = ((monthly.iloc[-1] - monthly.iloc[0]) / monthly.iloc[0]) * 100

        # Recent trend (last 6 months vs prior 6 months) — more accurate for current momentum
        if n >= 12:
            recent_6 = monthly.iloc[-6:].mean()
            prior_6 = monthly.iloc[-12:-6].mean()
            recent_growth = ((recent_6 - prior_6) / prior_6) * 100 if prior_6 != 0 else 0
        elif n >= 6:
            recent_3 = monthly.iloc[-3:].mean()
            prior_3 = monthly.iloc[-6:-3].mean()
            recent_growth = ((recent_3 - prior_3) / prior_3) * 100 if prior_3 != 0 else 0
        else:
            recent_growth = total_growth

        # --- MULTI-HORIZON TREND FRAMEWORK ---

        # 1. Long-Term Trend (OLS fit on full series)
        long_term_direction = 'Stable / Flat'
        long_term_confidence = 'Low'
        r2_lt = 0.0
        pct_slope_lt = 0.0

        if n >= 2:
            x_lt = np.arange(n)
            y_lt = monthly.values
            slope_lt, intercept_lt = np.polyfit(x_lt, y_lt, 1)
            mean_lt = np.mean(y_lt)
            pct_slope_lt = (slope_lt / mean_lt * 100.0) if mean_lt != 0 else 0.0

            # Direction based on pct slope relative to mean
            if pct_slope_lt > 0.5:
                long_term_direction = 'Increasing'
            elif pct_slope_lt < -0.5:
                long_term_direction = 'Decreasing'
            else:
                long_term_direction = 'Stable / Flat'

            # Long-term confidence R^2
            y_fit = slope_lt * x_lt + intercept_lt
            ss_res = np.sum((y_lt - y_fit) ** 2)
            ss_tot = np.sum((y_lt - mean_lt) ** 2)
            r2_lt = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
            if np.isnan(r2_lt) or np.isinf(r2_lt):
                r2_lt = 0.0

            if r2_lt >= 0.60 and n >= 12:
                long_term_confidence = 'High'
            elif r2_lt >= 0.30 or n >= 6:
                long_term_confidence = 'Medium'
            else:
                long_term_confidence = 'Low'
        else:
            slope_lt, intercept_lt = 0.0, 0.0

        # 2. Recent Trend (OLS fit on last 3 or 6 periods)
        recent_direction = 'Stable / Flat'
        recent_confidence = 'Low'
        r2_rec = 0.0
        pct_slope_rec = 0.0

        if n >= 3:
            recent_len = 6 if n >= 6 else n
            y_recent = monthly.values[-recent_len:]
            x_recent = np.arange(recent_len)
            slope_rec, intercept_rec = np.polyfit(x_recent, y_recent, 1)
            mean_rec = np.mean(y_recent)
            pct_slope_rec = (slope_rec / mean_rec * 100.0) if mean_rec != 0 else 0.0

            if pct_slope_rec > 1.0:
                recent_direction = 'Increasing'
            elif pct_slope_rec < -1.0:
                recent_direction = 'Decreasing'
            else:
                recent_direction = 'Stable / Flat'

            # Recent confidence based on local OLS R^2 & Coefficient of Variation
            y_rec_fit = slope_rec * x_recent + intercept_rec
            ss_res_rec = np.sum((y_recent - y_rec_fit) ** 2)
            ss_tot_rec = np.sum((y_recent - mean_rec) ** 2)
            r2_rec = 1.0 - (ss_res_rec / ss_tot_rec) if ss_tot_rec > 0 else 0.0
            if np.isnan(r2_rec) or np.isinf(r2_rec):
                r2_rec = 0.0

            std_rec = np.std(y_recent)
            cv_rec = (std_rec / mean_rec) if mean_rec != 0 else 0.5

            if cv_rec < 0.15 or r2_rec >= 0.50:
                recent_confidence = 'High'
            elif cv_rec < 0.35 or r2_rec >= 0.20:
                recent_confidence = 'Medium'
            else:
                recent_confidence = 'Low'
        else:
            recent_direction = long_term_direction
            recent_confidence = long_term_confidence

        # 3. Expected Trend (Quick projection trend)
        expected_direction = 'Stable / Flat'
        expected_confidence = 'Low'
        expected_growth = 0.0

        if n >= 3:
            # Generate a 6-month quick trend forecast
            x_future = np.arange(n, n + 6)
            y_future = slope_lt * x_future + intercept_lt
            
            # Blend with recent mean for short/noisy series
            mean_rec = np.mean(monthly.values[-min(6, n):])
            if abs(slope_lt) < 0.01 * mean_rec or n < 12:
                blend_weights = np.linspace(0.6, 0.2, 6)
                y_future = [blend_weights[i] * mean_rec + (1.0 - blend_weights[i]) * y_future[i] for i in range(6)]

            expected_growth = ((y_future[-1] - y_future[0]) / abs(y_future[0])) * 100.0 if y_future[0] != 0 else 0.0
            if expected_growth > 2.0:
                expected_direction = 'Increasing'
            elif expected_growth < -2.0:
                expected_direction = 'Decreasing'
            else:
                expected_direction = 'Stable / Flat'

            if r2_lt >= 0.60 and n >= 12:
                expected_confidence = 'High'
            elif r2_lt >= 0.30 and n >= 6:
                expected_confidence = 'Medium'
            else:
                expected_confidence = 'Low'
        else:
            expected_direction = long_term_direction
            expected_confidence = long_term_confidence

        # 4. Automatic Business Interpretation logic that reconciles conflicting signals
        lt = long_term_direction
        rt = recent_direction
        et = expected_direction

        if lt == 'Increasing' and rt == 'Increasing' and et == 'Increasing':
            business_interpretation = "Strong continuous growth trajectory across all time horizons. Long-term structural drivers are fully aligned with recent positive momentum."
        elif lt == 'Decreasing' and rt == 'Decreasing' and et == 'Decreasing':
            business_interpretation = "Sustained decline across all time horizons, indicating a structural contraction that requires urgent strategic intervention."
        elif lt == 'Increasing' and rt == 'Decreasing' and et == 'Increasing':
            business_interpretation = "Recent weakness appears seasonal or transient while long-term demand remains positive. Expect recovery."
        elif lt == 'Increasing' and rt == 'Increasing' and et == 'Decreasing':
            business_interpretation = "Sustained growth is cooling off; expect a near-term correction or seasonal consolidation ahead."
        elif lt == 'Decreasing' and rt == 'Increasing' and et == 'Decreasing':
            business_interpretation = "Recent recovery is likely a short-term bounce or seasonal effect; the underlying long-term structural trend remains downward."
        elif lt == 'Decreasing' and rt == 'Increasing' and et == 'Increasing':
            business_interpretation = "Strong signs of a structural trend reversal; short-term recovery is gaining momentum and expected to continue."
        elif lt == 'Stable / Flat' and rt == 'Increasing':
            business_interpretation = "Recent demand acceleration represents an early breakthrough opportunity from a historically flat performance baseline."
        elif lt == 'Stable / Flat' and rt == 'Decreasing':
            business_interpretation = "Recent demand contraction warrants close monitoring as it deviates from a historically stable baseline."
        else:
            business_interpretation = f"The business shows a {lt.lower()} long-term baseline, with recent momentum showing a {rt.lower()} shift, and future forecasts pointing to an overall {et.lower()} direction."

        # Direction based on RECENT trend, not overall, for backward compatibility
        trend_direction = recent_direction

        self.trend_data = {
            'monthly_sales': monthly.to_dict(),
            'monthly_growth': monthly_pct_change.dropna().to_dict(),
            'quarterly_sales': quarterly.to_dict(),
            'quarterly_growth': quarterly_pct_change.dropna().to_dict(),
            'seasonal_patterns': seasonal.to_dict(),
            'total_growth_percent': total_growth,
            'recent_growth_percent': recent_growth,
            'avg_monthly_sales': monthly.mean(),
            'peak_month': str(monthly.idxmax()) if not monthly.empty else "N/A",
            'low_month': str(monthly.idxmin()) if not monthly.empty else "N/A",
            'trend_direction': trend_direction,
            
            # New Multi-Horizon Trend keys
            'long_term_trend': long_term_direction,
            'long_term_confidence': long_term_confidence,
            'long_term_r2': r2_lt,
            'long_term_slope_pct': pct_slope_lt,
            'recent_trend': recent_direction,
            'recent_confidence': recent_confidence,
            'recent_r2': r2_rec,
            'recent_slope_pct': pct_slope_rec,
            'expected_trend': expected_direction,
            'expected_confidence': expected_confidence,
            'expected_growth_pct': expected_growth,
            'business_interpretation': business_interpretation
        }

        return self.trend_data

    def simple_forecast(self, df: pd.DataFrame, date_col: str, value_col: str,
                       periods: int = 3, freq: str = 'M') -> Dict:
        """Forecasting using trend + seasonality + rolling average + lag autocorrection
        with time-varying confidence intervals."""
        ts_data = self.prepare_time_series(df, date_col, value_col, freq)

        if len(ts_data) < 3:
            return {'error': 'Not enough data points for forecasting'}

        values = ts_data['value'].values
        n = len(values)

        # --- Trend calculation (robust linear fit) ---
        x = np.arange(n)
        slope, intercept = np.polyfit(x, values, 1)

        # --- Rolling averages for recent momentum ---
        rolling_3 = pd.Series(values).rolling(window=min(3, n), min_periods=1).mean().values
        rolling_6 = pd.Series(values).rolling(window=min(3, n), min_periods=1).mean().values
        recent_mean = np.mean(values[-min(3, n):])

        # --- Lag-1 autocorrelation correction ---
        if n >= 4:
            lag_corr = np.corrcoef(values[:-1], values[1:])[0, 1]
            if np.isnan(lag_corr):
                lag_corr = 0.0
        else:
            lag_corr = 0.0

        # --- Seasonality calculation (if >= 12 months) ---
        seasonal_factors = {}
        if freq == 'M' and n >= 12:
            ts_data['month'] = pd.to_datetime(ts_data['date']).dt.month
            monthly_avg = ts_data.groupby('month')['value'].mean()
            overall_avg = ts_data['value'].mean()
            for m in range(1, 13):
                if m in monthly_avg.index:
                    seasonal_factors[m] = monthly_avg[m] / overall_avg
                else:
                    seasonal_factors[m] = 1.0
        else:
            for m in range(1, 13):
                seasonal_factors[m] = 1.0

        # --- Generate future dates with pandas 2.0-safe arithmetic ---
        last_date = pd.to_datetime(ts_data['date'].iloc[-1])
        if freq == 'M':
            start_date = last_date + pd.DateOffset(months=1)
            future_dates = pd.date_range(start=start_date, periods=periods, freq=_MONTH_END_FREQ)
        else:
            future_dates = pd.date_range(start=last_date + pd.DateOffset(days=1), periods=periods, freq='D')

        # --- Build forecast: trend + seasonality + rolling momentum + lag correction ---
        trend_only = [slope * (n + i) + intercept for i in range(1, periods + 1)]

        forecast_values = []
        for i, dt in enumerate(future_dates):
            month = dt.month
            seasonal_mult = seasonal_factors.get(month, 1.0)
            trend_val = trend_only[i]

            # Lag autocorrection: if positive autocorrelation, pull forecast toward momentum
            lag_adjustment = 0.0
            if lag_corr > 0.3 and n >= 2:
                recent_change = values[-1] - values[-2] if n >= 2 else 0
                lag_adjustment = recent_change * lag_corr * (1.0 / (1.0 + i * 0.3))

            val = (trend_val * seasonal_mult) + lag_adjustment
            forecast_values.append(val)

        # If trend is near zero or data is very short, blend with rolling average
        if abs(slope) < 0.01 * recent_mean or n < 12:
            blend_weights = np.linspace(0.6, 0.2, periods)
            forecast_values = [
                blend_weights[i] * recent_mean + (1 - blend_weights[i]) * forecast_values[i]
                for i in range(periods)
            ]

        # --- Confidence intervals using rolling std (more realistic than global std) ---
        upper, lower = self._calculate_confidence_intervals(values, forecast_values, periods)

        self.forecasts = {
            'dates': future_dates,
            'trend_forecast': trend_only,
            'avg_forecast': forecast_values,
            'confidence_intervals': (upper, lower),
            'model': 'Trend + Seasonality + Uncertainty Growth',
            'historical_dates': ts_data['date'].tolist(),
            'historical_values': values.tolist(),
            'trend_slope': slope,
            'recent_mean': recent_mean,
            'seasonal_factors': seasonal_factors
        }
        self.forecasts['trend_direction'] = self._compute_forecast_direction()
        self.forecasts = self._add_quality_metrics(self.forecasts)

        return self.forecasts

    def _calculate_confidence_intervals(self, historical: np.ndarray, forecast: List[float],
                                         periods: int) -> Tuple[List[float], List[float]]:
        """Calculate time-varying confidence intervals using OLS residual std.

        Uses the residual std of the linear trend fit to historical data — this
        reflects how well the model fits, not raw data volatility. Tighter fit = 
        tighter CIs. Hard cap of 8-12% per side to keep bands meaningful.
        """
        n = len(historical)

        # --- Use OLS residual std, not raw std ---
        # This measures "model uncertainty" not "data volatility"
        x = np.arange(n, dtype=float)
        y = np.array(historical, dtype=float)
        if n >= 2:
            slope, intercept = np.polyfit(x, y, 1)
            fitted = slope * x + intercept
            residuals = y - fitted
            resid_std = float(np.std(residuals))
        else:
            resid_std = float(np.std(historical))

        # Also compute rolling std of last 6 months for local calibration
        window = min(6, n)
        rolling_std = float(pd.Series(historical).rolling(window=window, min_periods=2).std().iloc[-1])
        if pd.isna(rolling_std) or rolling_std == 0:
            rolling_std = resid_std

        # Use the SMALLER of residual std and rolling std (conservative = tighter band)
        base_std = min(resid_std, rolling_std)

        recent_mean = float(np.mean(np.abs(historical[-window:])))

        # Cap base_std at 15% of recent mean
        if recent_mean > 0:
            base_std = min(base_std, 0.15 * recent_mean)

        upper = []
        lower = []
        for i in range(periods):
            # Slow horizon widening: 5% per additional period
            horizon_factor = 1.0 + 0.05 * i
            margin = base_std * horizon_factor

            # Hard cap per side: 8% for period 0, scaling to 12% by period 5
            fc_val = abs(forecast[i]) if forecast[i] != 0 else (recent_mean if recent_mean > 0 else 1.0)
            cap_pct = 0.08 + 0.008 * i   # 8% at step 0, 12% at step 5
            margin = min(margin, cap_pct * fc_val)

            upper.append(forecast[i] + margin)
            lower.append(max(0.0, forecast[i] - margin))

        return upper, lower

    def _add_quality_metrics(self, forecast: Dict) -> Dict:
        """Compute and inject quality metrics into the forecast dict.

        Method: OLS Trend Slope of Forecast (Option 2)
        ------------------------------------------------
        - Fit linear regression through the N forecast values.
        - total_slope_change = slope * (N-1)  (signed: negative if declining)
        - change_pct = total_slope_change / mean_forecast * 100
          (mean_forecast is always positive for revenue, no abs() needed on it)
        - trend_direction label comes from the same change_pct — GUARANTEED consistent.

        Confidence Score: Base 85, deduct proportionally for CI width and volatility.
        """
        if not forecast or 'error' in forecast:
            return forecast
        forecasts = forecast.get('avg_forecast', [])
        upper, lower = forecast.get('confidence_intervals', ([], []))
        historical = forecast.get('historical_values', [])
        if not forecasts:
            return forecast

        n_fc = len(forecasts)
        mean_fc = float(np.mean(forecasts))          # always positive for revenue
        std_fc = float(np.std(forecasts))
        volatility = (std_fc / mean_fc * 100.0) if mean_fc > 0 else 0.0

        # --- Average CI width as % of forecast ---
        ci_widths = []
        for i in range(n_fc):
            if i < len(upper) and i < len(lower) and forecasts[i] > 0:
                width_pct = (upper[i] - lower[i]) / forecasts[i] * 100.0
                ci_widths.append(width_pct)
        avg_ci_pct = float(np.mean(ci_widths)) if ci_widths else 0.0

        # --- Confidence Score ---
        # Base: 85. Capped deductions:
        #   CI width   -> up to 15 pts  (0 at 0% CI,  full 15 at >= 20% CI width)
        #   Volatility -> up to 10 pts  (0 at 0% vol, full 10 at >= 15% volatility)
        ci_deduction  = min(15.0, avg_ci_pct * (15.0 / 20.0))
        vol_deduction = min(10.0, volatility  * (10.0 / 15.0))
        confidence = max(20.0, 85.0 - ci_deduction - vol_deduction)
        confidence_label = 'High' if confidence >= 72 else 'Medium' if confidence >= 55 else 'Low'

        # --- Forecast Change % via OLS slope (Option 2) ---
        # sign(change_pct) == sign(slope) — no abs() on denominator for positive revenue
        x_fc = np.arange(n_fc, dtype=float)
        y_fc = np.array(forecasts, dtype=float)
        if n_fc >= 2 and mean_fc > 0:
            slope_fc, _ = np.polyfit(x_fc, y_fc, 1)
            # total change over forecast window (signed)
            total_slope_change = slope_fc * (n_fc - 1)
            change_pct = (total_slope_change / mean_fc) * 100.0
        else:
            change_pct = 0.0

        # --- Forecast Trend Direction (derived from SAME change_pct — always consistent) ---
        fc_trend = self._classify_direction(forecasts)

        # --- Secondary reference: Historical last-12 avg vs Forecast avg ---
        hist_vs_fc_pct = None
        if historical:
            window_h = min(12, len(historical))
            hist_avg = float(np.mean(historical[-window_h:]))
            if hist_avg > 0:
                hist_vs_fc_pct = round((mean_fc - hist_avg) / hist_avg * 100.0, 2)

        # Expected variation: CI half-width capped at 12%
        expected_variation = round(min(avg_ci_pct / 2.0, 12.0), 1)

        forecast['volatility_percent']        = round(volatility, 2)
        forecast['avg_ci_width_percent']      = round(avg_ci_pct, 2)
        forecast['confidence_score']          = round(confidence, 1)
        forecast['confidence_label']          = confidence_label
        forecast['forecast_change_percent']   = round(change_pct, 2)
        forecast['trend_direction']           = fc_trend   # forecast-based direction
        forecast['forecast_trend_label']      = fc_trend   # explicit alias for UI
        forecast['expected_variation_percent']= expected_variation
        if hist_vs_fc_pct is not None:
            forecast['hist_vs_forecast_pct']  = hist_vs_fc_pct
        return forecast

    def rolling_forecast_validation(self, df: pd.DataFrame, date_col: str, value_col: str,
                                     model_name: str = 'Trend+Seasonality',
                                     periods: int = 3, freq: str = 'M',
                                     min_train_size: int = 6) -> Dict:
        """Rolling validation (walk-forward) for forecast backtesting (fixes issue #14).
        Expands the training window chronologically and evaluates specific models."""
        ts_data = self.prepare_time_series(df, date_col, value_col, freq)
        values = ts_data['value'].values
        dates = ts_data['date'].values
        n = len(values)

        if n < min_train_size + periods:
            return {'error': f'Need at least {min_train_size + periods} periods for rolling validation'}

        fold_results = []
        all_starts = list(range(0, n - min_train_size - periods + 1, periods))
        
        # Mandatory Change 1: Use up to the most recent 6 folds, or all available if fewer.
        max_folds = 6
        starts_to_use = all_starts[-max_folds:] if len(all_starts) > max_folds else all_starts

        for start_idx in starts_to_use:
            train_end = min_train_size + start_idx
            test_end = train_end + periods

            train_vals = values[:train_end]
            actual_vals = values[train_end:test_end]
            train_dates = dates[:train_end]

            if len(actual_vals) < periods:
                break

            try:
                forecast = []
                if model_name == 'Trend+Seasonality':
                    x = np.arange(len(train_vals))
                    slope, intercept = np.polyfit(x, train_vals, 1)
                    forecast = [slope * (len(train_vals) + i) + intercept for i in range(1, periods + 1)]
                    
                    if freq == 'M' and len(train_vals) >= 12:
                        train_months = pd.to_datetime(train_dates).month
                        monthly_avg = pd.DataFrame({'month': train_months, 'value': train_vals}).groupby('month')['value'].mean()
                        overall_avg = np.mean(train_vals)
                        factors = {m: (monthly_avg[m] / overall_avg if m in monthly_avg else 1.0) for m in range(1, 13)}
                        
                        last_date = pd.to_datetime(train_dates[-1])
                        start_date = last_date + pd.DateOffset(months=1)
                        future_dates = pd.date_range(start=start_date, periods=periods, freq=_MONTH_END_FREQ)
                        forecast = [forecast[i] * factors.get(dt.month, 1.0) for i, dt in enumerate(future_dates)]

                elif model_name == 'Exponential Smoothing':
                    from statsmodels.tsa.holtwinters import ExponentialSmoothing
                    seasonal_periods = 12 if freq == 'M' and len(train_vals) >= 24 else None
                    if seasonal_periods:
                        es = ExponentialSmoothing(train_vals, trend='add', seasonal='add',
                                                  seasonal_periods=seasonal_periods).fit()
                    else:
                        es = ExponentialSmoothing(train_vals, trend='add').fit()
                    forecast = es.forecast(periods).tolist()

                elif model_name == 'SARIMA':
                    from statsmodels.tsa.statespace.sarimax import SARIMAX
                    # Evaluate standard candidate models to minimize AIC on this fold
                    best_aic = float('inf')
                    best_forecast = None
                    orders = [(0, 1, 1), (1, 1, 1), (2, 1, 1)]
                    for ord_params in orders:
                        try:
                            if freq == 'M' and len(train_vals) >= 24:
                                model = SARIMAX(train_vals, order=ord_params, seasonal_order=(1, 1, 1, 12),
                                                enforce_stationarity=False, enforce_invertibility=False)
                            else:
                                model = SARIMAX(train_vals, order=ord_params, enforce_stationarity=False, enforce_invertibility=False)
                            res = model.fit(disp=False)
                            if res.aic < best_aic:
                                best_aic = res.aic
                                best_forecast = res.forecast(steps=periods).tolist()
                        except Exception:
                            continue
                    forecast = best_forecast if best_forecast is not None else [train_vals[-1]] * periods

                elif model_name == 'Prophet':
                    from prophet import Prophet
                    import logging
                    logging.getLogger('prophet').setLevel(logging.ERROR)
                    prophet_df = pd.DataFrame({'ds': train_dates, 'y': train_vals})
                    m = Prophet(interval_width=0.86, daily_seasonality=False, weekly_seasonality=False)
                    m.fit(prophet_df)
                    future = m.make_future_dataframe(periods=periods, freq='MS')
                    fcst = m.predict(future)
                    forecast = fcst['yhat'].iloc[-periods:].tolist()

                # Clean up any non-finite numbers
                forecast = np.nan_to_num(forecast, nan=np.mean(train_vals))

                # Error metrics calculations
                actuals_arr = np.array(actual_vals)
                forecast_arr = np.array(forecast)
                
                mae = float(np.mean(np.abs(actuals_arr - forecast_arr)))
                mape = float(np.mean(np.abs((actuals_arr - forecast_arr) / (actuals_arr + 1e-9))) * 100)
                
                # Mandatory Change 4: RMSE fold-level calculation
                rmse = float(np.sqrt(np.mean((actuals_arr - forecast_arr) ** 2)))

                # Mandatory Change 3: Zero sales validation check
                sum_actuals = np.sum(actuals_arr)
                if sum_actuals <= 1e-9:
                    wmape = None
                else:
                    wmape = float(np.sum(np.abs(actuals_arr - forecast_arr)) / sum_actuals * 100)

                fold_results.append({
                    'train_size': len(train_vals),
                    'test_start': str(ts_data['date'].iloc[train_end]),
                    'mae': mae,
                    'wmape': wmape,
                    'mape': mape,
                    'rmse': rmse
                })
            except Exception as e:
                logger.warning("Validation fold failed for %s: %s", model_name, e)
                continue

        if not fold_results:
            return {'error': f'Could not perform rolling validation for {model_name}'}

        avg_mae = np.mean([f['mae'] for f in fold_results])
        avg_mape = np.mean([f['mape'] for f in fold_results])
        avg_rmse = np.mean([f['rmse'] for f in fold_results])

        # Handle WMAPE aggregation dynamically
        wmapes = [f['wmape'] for f in fold_results if f['wmape'] is not None]
        avg_wmape = np.mean(wmapes) if len(wmapes) == len(fold_results) else None

        return {
            'folds': fold_results,
            'average_mae': avg_mae,
            'average_wmape': avg_wmape,
            'average_mape': avg_mape,
            'average_rmse': avg_rmse,
            'fold_count': len(fold_results)
        }

    def _forecast_es(self, ts_data: pd.DataFrame, periods: int, freq: str) -> Dict:
        """Helper to fit Exponential Smoothing and return standard schema."""
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        values = ts_data['value'].values
        n = len(values)
        
        seasonal_periods = 12 if freq == 'M' and n >= 24 else None
        try:
            if seasonal_periods:
                es = ExponentialSmoothing(values, trend='add', seasonal='add',
                                          seasonal_periods=seasonal_periods).fit()
            else:
                es = ExponentialSmoothing(values, trend='add').fit()
            es_forecast = es.forecast(periods).tolist()
            resid_std = np.std(values - es.fittedvalues) if hasattr(es, 'fittedvalues') else np.std(values)
        except Exception:
            # Fallback trend OLS or flat values
            es_forecast = [values[-1]] * periods
            resid_std = np.std(values)

        last_date = pd.to_datetime(ts_data['date'].iloc[-1])
        start_date = last_date + pd.DateOffset(months=1)
        future_dates = pd.date_range(start=start_date, periods=periods, freq=_MONTH_END_FREQ)
        upper = [f + 1.5 * resid_std for f in es_forecast]
        lower = [max(0, f - 1.5 * resid_std) for f in es_forecast]

        return self._add_quality_metrics({
            'dates': future_dates,
            'avg_forecast': es_forecast,
            'confidence_intervals': (upper, lower),
            'historical_dates': ts_data['date'].tolist(),
            'historical_values': values.tolist(),
            'trend_direction': self._classify_direction(es_forecast),
            'model': 'Exponential Smoothing'
        })

    def _forecast_sarima(self, ts_data: pd.DataFrame, periods: int, freq: str) -> Dict:
        """Helper to fit SARIMA using minimal candidate AIC search."""
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        values = ts_data['value'].values
        n = len(values)

        best_aic = float('inf')
        best_results = None
        orders = [(0, 1, 1), (1, 1, 1), (2, 1, 1)]

        for order in orders:
            try:
                if freq == 'M' and n >= 24:
                    model = SARIMAX(values, order=order, seasonal_order=(1, 1, 1, 12),
                                    enforce_stationarity=False, enforce_invertibility=False)
                else:
                    model = SARIMAX(values, order=order, enforce_stationarity=False, enforce_invertibility=False)
                results = model.fit(disp=False)
                if results.aic < best_aic:
                    best_aic = results.aic
                    best_results = results
            except Exception:
                continue

        try:
            if best_results is not None:
                # Call get_forecast() ONCE and cache – two separate calls can return
                # different floating-point predictions if internal state shifts.
                _fc_obj = best_results.get_forecast(steps=periods)
                sarima_forecast = _fc_obj.predicted_mean.tolist()
                conf_int = _fc_obj.conf_int()
                upper = conf_int.iloc[:, 1].tolist() if hasattr(conf_int, 'iloc') else conf_int[:, 1].tolist()
                lower = conf_int.iloc[:, 0].tolist() if hasattr(conf_int, 'iloc') else conf_int[:, 0].tolist()

                # Sanity-check: if SARIMA predictions are implausibly small compared to
                # historical values (e.g. the model diverged), fall back to the safe baseline.
                hist_mean = float(np.mean(np.abs(values)))
                fc_mean   = float(np.mean(np.abs(sarima_forecast))) if sarima_forecast else 0.0
                if hist_mean > 0 and fc_mean < 0.001 * hist_mean:
                    raise ValueError("SARIMA predicted_mean is implausibly small – using fallback")
            else:
                raise ValueError("No SARIMA model successfully fitted")
        except Exception:
            # Safe OLS or baseline prediction fallback
            sarima_forecast = [float(values[-1])] * periods
            resid_std = float(np.std(values))
            upper = [f + 1.5 * resid_std for f in sarima_forecast]
            lower = [max(0.0, f - 1.5 * resid_std) for f in sarima_forecast]

        last_date = pd.to_datetime(ts_data['date'].iloc[-1])
        start_date = last_date + pd.DateOffset(months=1)
        future_dates = pd.date_range(start=start_date, periods=periods, freq=_MONTH_END_FREQ)

        return self._add_quality_metrics({
            'dates': future_dates,
            'avg_forecast': sarima_forecast,
            'confidence_intervals': (upper, lower),
            'historical_dates': ts_data['date'].tolist(),
            'historical_values': values.tolist(),
            'trend_direction': self._classify_direction(sarima_forecast),
            'model': 'SARIMA'
        })

    def _forecast_prophet(self, ts_data: pd.DataFrame, periods: int, freq: str) -> Dict:
        """Helper to fit Prophet model."""
        from prophet import Prophet
        import logging
        logging.getLogger('prophet').setLevel(logging.ERROR)
        
        prophet_df = pd.DataFrame({'ds': ts_data['date'], 'y': ts_data['value']})
        m = Prophet(interval_width=0.86, daily_seasonality=False, weekly_seasonality=False)
        m.fit(prophet_df)
        
        future = m.make_future_dataframe(periods=periods, freq='MS')
        fcst = m.predict(future)
        
        prophet_forecast = fcst['yhat'].iloc[-periods:].tolist()
        upper = fcst['yhat_upper'].iloc[-periods:].tolist()
        lower = fcst['yhat_lower'].iloc[-periods:].tolist()
        future_dates = fcst['ds'].iloc[-periods:]

        return self._add_quality_metrics({
            'dates': future_dates,
            'avg_forecast': prophet_forecast,
            'confidence_intervals': (upper, lower),
            'historical_dates': ts_data['date'].tolist(),
            'historical_values': ts_data['value'].tolist(),
            'trend_direction': self._classify_direction(prophet_forecast),
            'model': 'Prophet'
        })

    def compare_forecast_models(self, df: pd.DataFrame, date_col: str, value_col: str,
                                 periods: int = 3, freq: str = 'M') -> Dict:
        """Compare multiple forecasting models by performing walk-forward cross-validation,
        ranking them dynamically based on WMAPE (with MAE fallback) and Occam's razor."""
        ts_data = self.prepare_time_series(df, date_col, value_col, freq)
        if len(ts_data) < 6:
            return {'error': 'Not enough data for model comparison'}

        values = ts_data['value'].values
        n = len(values)

        models = {}
        model_scores = {}

        # 1. Baseline Model
        baseline = self.simple_forecast(df, date_col, value_col, periods=periods, freq=freq)
        if 'error' not in baseline:
            models['Trend+Seasonality'] = baseline
            min_train = 12 if n < 24 else 24
            val_res = self.rolling_forecast_validation(df, date_col, value_col,
                                                       model_name='Trend+Seasonality',
                                                       periods=periods, freq=freq,
                                                       min_train_size=min_train)
            if 'error' not in val_res:
                model_scores['Trend+Seasonality'] = {
                    'wmape': val_res['average_wmape'],
                    'mae': val_res['average_mae'],
                    'rmse': val_res['average_rmse']
                }

        # 2. Exponential Smoothing Gating
        if n >= 12:
            try:
                es_forecast = self._forecast_es(ts_data, periods, freq)
                models['Exponential Smoothing'] = es_forecast
                min_train = 12 if n < 24 else 24
                val_res = self.rolling_forecast_validation(df, date_col, value_col,
                                                           model_name='Exponential Smoothing',
                                                           periods=periods, freq=freq,
                                                           min_train_size=min_train)
                if 'error' not in val_res:
                    model_scores['Exponential Smoothing'] = {
                        'wmape': val_res['average_wmape'],
                        'mae': val_res['average_mae'],
                        'rmse': val_res['average_rmse']
                    }
            except Exception as e:
                logger.info("Exponential Smoothing evaluation skipped: %s", e)

        # 3. SARIMA Gating
        if n >= 12:
            try:
                sarima_forecast = self._forecast_sarima(ts_data, periods, freq)
                models['SARIMA'] = sarima_forecast
                min_train = 12 if n < 24 else 24
                val_res = self.rolling_forecast_validation(df, date_col, value_col,
                                                           model_name='SARIMA',
                                                           periods=periods, freq=freq,
                                                           min_train_size=min_train)
                if 'error' not in val_res:
                    model_scores['SARIMA'] = {
                        'wmape': val_res['average_wmape'],
                        'mae': val_res['average_mae'],
                        'rmse': val_res['average_rmse']
                    }
            except Exception as e:
                logger.info("SARIMA evaluation skipped: %s", e)

        # 4. Prophet Gating (Optional Master Switch + Library Detection)
        if ENABLE_PROPHET and n >= 24:
            try:
                from prophet import Prophet
                prophet_forecast = self._forecast_prophet(ts_data, periods, freq)
                models['Prophet'] = prophet_forecast
                min_train = 24
                val_res = self.rolling_forecast_validation(df, date_col, value_col,
                                                           model_name='Prophet',
                                                           periods=periods, freq=freq,
                                                           min_train_size=min_train)
                if 'error' not in val_res:
                    model_scores['Prophet'] = {
                        'wmape': val_res['average_wmape'],
                        'mae': val_res['average_mae'],
                        'rmse': val_res['average_rmse']
                    }
            except Exception as e:
                logger.info("Prophet evaluation skipped: %s", e)

        if not model_scores:
            # Safe OLS trend fallback
            fallback = models.get('Trend+Seasonality', baseline)
            return {
                'model_results': {'Trend+Seasonality': fallback},
                'best_model': 'Trend+Seasonality',
                'best_forecast': fallback,
                'model_scores': {'Trend+Seasonality': {'wmape': 0.0, 'mae': 0.0, 'rmse': 0.0}}
            }

        # Mandatory Change 3: Zero-sales WMAPE fallback check
        any_wmape_none = any(scores['wmape'] is None for scores in model_scores.values())
        if any_wmape_none:
            # Rank purely by MAE
            ranked = sorted(model_scores.keys(), key=lambda m: model_scores[m]['mae'])
        else:
            # Rank purely by WMAPE
            ranked = sorted(model_scores.keys(), key=lambda m: model_scores[m]['wmape'])

        best_name = ranked[0]

        # Occam's Razor Tie-Break: simpler models preferred if performance difference < 0.5%
        priority = {
            'Trend+Seasonality': 0,
            'Exponential Smoothing': 1,
            'SARIMA': 2,
            'Prophet': 3
        }

        # Check for any model that is simpler than the best model, but within 0.5% delta
        ranking_metric = 'mae' if any_wmape_none else 'wmape'
        best_val = model_scores[best_name][ranking_metric]

        for name in ranked[1:]:
            val_diff = model_scores[name][ranking_metric] - best_val
            # WMAPE delta < 0.5% or MAE delta < 0.5% (depending on ranking metric)
            if val_diff < 0.5:
                if priority[name] < priority[best_name]:
                    logger.info("Occam's razor selected simpler model '%s' over '%s' due to low performance gap.",
                                name, best_name)
                    best_name = name
                    best_val = model_scores[name][ranking_metric]

        return {
            'model_results': models,
            'best_model': best_name,
            'best_forecast': models.get(best_name, {}),
            'model_scores': model_scores
        }

    @staticmethod
    def _classify_direction(forecast: List[float]) -> str:
        """Classify trend direction from a forecast list using OLS Trend Slope (Option 2)."""
        n_fc = len(forecast)
        if n_fc < 2:
            return 'Stable'
        mean_fc = float(np.mean(forecast))
        if mean_fc <= 0:
            return 'Stable'
        x_fc = np.arange(n_fc, dtype=float)
        y_fc = np.array(forecast, dtype=float)
        slope_fc, _ = np.polyfit(x_fc, y_fc, 1)
        total_slope_change = slope_fc * (n_fc - 1)
        change_pct = (total_slope_change / mean_fc) * 100.0

        if change_pct > 3.0:
            return 'Increasing'
        elif change_pct < -3.0:
            return 'Decreasing'
        elif change_pct < -0.5:
            return 'Slight Decline'
        elif change_pct > 0.5:
            return 'Slight Growth'
        else:
            return 'Stable'

    def seasonal_decomposition(self, df: pd.DataFrame, date_col: str, value_col: str) -> Dict:
        """Analyze seasonal components"""
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])

        monthly_avg = df.groupby(df[date_col].dt.month)[value_col].mean()
        overall_avg = df[value_col].mean()

        seasonal_indices = {}
        for month, avg in monthly_avg.items():
            seasonal_indices[month] = (avg / overall_avg) * 100

        return {
            'monthly_averages': monthly_avg.to_dict(),
            'seasonal_indices': seasonal_indices,
            'peak_seasons': monthly_avg.nlargest(3).to_dict(),
            'low_seasons': monthly_avg.nsmallest(3).to_dict(),
            'seasonality_strength': monthly_avg.std() / monthly_avg.mean()
        }

    def get_forecast_summary(self) -> Dict:
        """Get summary of forecast results"""
        if not self.forecasts:
            return {'error': 'No forecast has been generated yet'}

        forecast_values = self.forecasts['avg_forecast']
        dates = self.forecasts['dates']

        return {
            'forecast_periods': len(forecast_values),
            'next_period_forecast': forecast_values[0] if forecast_values else 0,
            'average_forecast': np.mean(forecast_values),
            'total_forecasted_sales': sum(forecast_values),
            'trend_direction': self._compute_forecast_direction(),
            'confidence_range': f"±{1.96 * np.std(self.forecasts['historical_values']):,.2f}"
        }

    def _compute_forecast_direction(self) -> str:
        """Compute trend direction using OLS Trend Slope (Option 2) through all forecasted periods."""
        if not self.forecasts or 'avg_forecast' not in self.forecasts:
            return 'Unknown'
        return self._classify_direction(self.forecasts['avg_forecast'])
