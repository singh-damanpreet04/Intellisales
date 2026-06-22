"""
Automated Exploratory Data Analysis
Generates comprehensive statistical analysis and insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class AutomatedEDA:     
    """Automated EDA with statistical analysis and visualization"""

    def __init__(self):
        self.analysis_results = {}
        plt.style.use('default')

    def perform_complete_eda(self, df: pd.DataFrame, target_column: Optional[str] = None) -> Dict:
        """
        Perform comprehensive EDA analysis

        Args:
            df: Input dataframe
            target_column: Target variable for analysis

        Returns:
            Dictionary containing all EDA results and insights
        """
        print("🔍 Performing Automated Exploratory Data Analysis...")

        self.analysis_results = {
            'basic_stats': self._basic_statistics(df),
            'data_quality': self._data_quality_analysis(df),
            'univariate_analysis': self._univariate_analysis(df),
            'bivariate_analysis': self._bivariate_analysis(df, target_column),
            'correlation_analysis': self._correlation_analysis(df),
            'time_series_analysis': self._time_series_analysis(df, target_column),
            'categorical_analysis': self._categorical_analysis(df),
            'outlier_analysis': self._outlier_analysis(df),
            'key_insights': self._generate_insights(df, target_column)
        }

        return self.analysis_results

    def _basic_statistics(self, df: pd.DataFrame) -> Dict:
        """Basic statistical summary"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns

        stats = {
            'dataset_shape': df.shape,
            'numeric_summary': df[numeric_cols].describe().to_dict() if len(numeric_cols) > 0 else {},
            'categorical_summary': {col: df[col].value_counts().head(10).to_dict() for col in categorical_cols},
            'missing_values_percent': (df.isnull().sum() / len(df) * 100).to_dict(),
            'data_types': df.dtypes.to_dict()
        }

        return stats

    def _data_quality_analysis(self, df: pd.DataFrame) -> Dict:
        """Analyze data quality issues"""
        quality = {
            'duplicate_rows': df.duplicated().sum(),
            'duplicate_percentage': (df.duplicated().sum() / len(df)) * 100,
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'zero_values': (df == 0).sum().to_dict(),
            'negative_values': (df.select_dtypes(include=[np.number]) < 0).sum().to_dict()
        }

        # Detect potential data issues
        issues = []
        for col in df.columns:
            if df[col].isnull().sum() > len(df) * 0.5:
                issues.append(f"High missing values in {col}: {df[col].isnull().sum()/len(df)*100:.1f}%")
            if pd.api.types.is_numeric_dtype(df[col]) and (df[col] < 0).any():
                issues.append(f"Negative values found in {col}")

        quality['data_issues'] = issues
        return quality

    def _univariate_analysis(self, df: pd.DataFrame) -> Dict:
        """Univariate analysis for individual variables"""
        results = {}

        # Numeric variables
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            results[col] = {
                'distribution': self._analyze_distribution(df[col]),
                'outliers': self._detect_outliers(df[col]),
                'skewness': df[col].skew(),
                'kurtosis': df[col].kurtosis()
            }

        # Categorical variables
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            results[col] = {
                'unique_values': df[col].nunique(),
                'top_categories': df[col].value_counts().head(5).to_dict(),
                'category_distribution': (df[col].value_counts() / len(df) * 100).head(10).to_dict()
            }

        return results

    def _bivariate_analysis(self, df: pd.DataFrame, target: Optional[str] = None) -> Dict:
        """Bivariate analysis between variables"""
        results = {}

        if target and target in df.columns:
            # Task 5E: Filter out identifiers and high cardinality fields
            id_keywords = {
                'customerid', 'orderid', 'billno', 'invoiceno', 'transactionid', 
                'invoiceid', 'receiptid', 'purchaseid', 'billid', 'transactionno', 
                'customer_id', 'order_id', 'bill_no', 'invoice_no', 'transaction_id'
            }
            filtered_cols = []
            for col in df.columns:
                col_norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
                is_id = any(k in col_norm for k in id_keywords)
                is_high_card = df[col].nunique() / len(df) > 0.95 and len(df) > 5
                if not is_id and not is_high_card:
                    filtered_cols.append(col)
            
            if target not in filtered_cols:
                filtered_cols.append(target)
                
            df_filtered = df[filtered_cols]
            target_data = df_filtered[target]

            # Correlation with target
            numeric_cols = df_filtered.select_dtypes(include=[np.number]).columns
            correlations = {}
            for col in numeric_cols:
                if col != target:
                    corr = df_filtered[col].corr(target_data)
                    correlations[col] = corr

            results['target_correlations'] = dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True))

            # Categorical vs Target analysis
            categorical_cols = df_filtered.select_dtypes(include=['object', 'category']).columns
            cat_analysis = {}
            for col in categorical_cols:
                if df_filtered[col].nunique() < 20:  # Only analyze low-cardinality categoricals
                    means = df_filtered.groupby(col)[target].mean().sort_values(ascending=False)
                    cat_analysis[col] = means.to_dict()

            results['categorical_vs_target'] = cat_analysis

        return results

    def _correlation_analysis(self, df: pd.DataFrame) -> Dict:
        """Correlation analysis between numeric variables"""
        # Task 5E: Filter out identifiers and high cardinality fields
        id_keywords = {
            'customerid', 'orderid', 'billno', 'invoiceno', 'transactionid', 
            'invoiceid', 'receiptid', 'purchaseid', 'billid', 'transactionno', 
            'customer_id', 'order_id', 'bill_no', 'invoice_no', 'transaction_id'
        }
        filtered_cols = []
        for col in df.columns:
            col_norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            is_id = any(k in col_norm for k in id_keywords)
            is_high_card = df[col].nunique() / len(df) > 0.95 and len(df) > 5
            if not is_id and not is_high_card:
                filtered_cols.append(col)
                
        df_filtered = df[filtered_cols]
        numeric_df = df_filtered.select_dtypes(include=[np.number])

        if len(numeric_df.columns) > 1:
            corr_matrix = numeric_df.corr()

            # Find highly correlated pairs
            high_corr = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) > 0.7:
                        high_corr.append({
                            'var1': corr_matrix.columns[i],
                            'var2': corr_matrix.columns[j],
                            'correlation': corr_val
                        })

            return {
                'correlation_matrix': corr_matrix.to_dict(),
                'highly_correlated_pairs': high_corr,
                'strongest_correlations': self._get_top_correlations(corr_matrix)
            }

        return {}

    TIME_COLUMNS = {'year', 'month', 'day', 'weekday', 'quarter'}

    def _find_sales_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find the sales/revenue/amount column dynamically using robust numeric detection."""
        keywords = ['sales', 'revenue', 'amount', 'total', 'final_price', 'calculated_sales']
        for col in df.columns:
            norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            for kw in keywords:
                if kw.replace('_', '') in norm:
                    if pd.api.types.is_numeric_dtype(df[col]):
                        return col
        # Fall back to first numeric column that isn't a time feature
        for col in df.select_dtypes(include=[np.number]).columns:
            if col not in self.TIME_COLUMNS:
                return col
        return None

    def _time_series_analysis(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Dict:
        """Time series specific analysis with dynamic sales column detection"""
        results = {}

        # Find date columns
        date_cols = []
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]) or 'date' in col.lower():
                date_cols.append(col)

        if not date_cols:
            return results

        date_col = date_cols[0]
        df_sorted = df.sort_values(date_col)

        # Basic time series stats
        results['date_range'] = {
            'start': df_sorted[date_col].min(),
            'end': df_sorted[date_col].max(),
            'total_periods': len(df_sorted)
        }

        # Find sales column dynamically
        sales_col = target_col if target_col and target_col in df.columns else self._find_sales_column(df)
        if not sales_col:
            return results

        # Select aggregation function dynamically based on column type (volume vs intensive)
        volume_keywords = {'revenue', 'sales', 'units', 'quantity', 'qty', 'amount', 'total', 'calculated_sales'}
        is_volume = any(k in sales_col.lower() for k in volume_keywords)
        agg_func = 'sum' if is_volume else 'mean'

        # Monthly aggregation
        monthly = df_sorted.groupby(df_sorted[date_col].dt.to_period('M'))[sales_col].agg(agg_func)
        quarterly = df_sorted.groupby(df_sorted[date_col].dt.to_period('Q'))[sales_col].agg(agg_func)
        seasonal = df_sorted.groupby(df_sorted[date_col].dt.month)[sales_col].mean()

        # Peak and low periods
        if len(monthly) > 0:
            results['peak_month'] = str(monthly.idxmax())
            results['low_month'] = str(monthly.idxmin())
            results['peak_month_value'] = float(monthly.max())
            results['low_month_value'] = float(monthly.min())

        if len(quarterly) > 0:
            results['peak_quarter'] = str(quarterly.idxmax())
            results['low_quarter'] = str(quarterly.idxmin())
            results['peak_quarter_value'] = float(quarterly.max())
            results['low_quarter_value'] = float(quarterly.min())

        if len(seasonal) > 0:
            results['seasonal_patterns'] = seasonal.to_dict()

        # Growth rate (overall)
        total_growth = ((monthly.iloc[-1] - monthly.iloc[0]) / monthly.iloc[0]) * 100 if len(monthly) > 1 and monthly.iloc[0] != 0 else 0

        # Recent trend (last 6 months vs prior 6 months)
        n = len(monthly)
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

        # Trend direction from RECENT data
        trend_direction = (
            'Upward' if recent_growth > 2 else
            'Downward' if recent_growth < -2 else
            'Stable / Flat'
        )

        results['monthly_trends'] = monthly.to_dict()
        results['total_growth_percent'] = total_growth
        results['recent_growth_percent'] = recent_growth
        results['trend_direction'] = trend_direction
        results['avg_monthly_sales'] = float(monthly.mean()) if len(monthly) > 0 else 0

        return results

    def _categorical_analysis(self, df: pd.DataFrame) -> Dict:
        """Analysis of categorical variables"""
        results = {}
        id_keywords = {
            'customerid', 'orderid', 'billno', 'invoiceno', 'transactionid', 
            'invoiceid', 'receiptid', 'purchaseid', 'billid', 'transactionno', 
            'customer_id', 'order_id', 'bill_no', 'invoice_no', 'transaction_id'
        }
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns

        for col in categorical_cols:
            col_norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            is_id = any(k in col_norm for k in id_keywords)
            is_high_card = df[col].nunique() / len(df) > 0.95 and len(df) > 5
            if is_id or is_high_card:
                continue

            if df[col].nunique() < 20:  # Only analyze low-cardinality categoricals
                value_counts = df[col].value_counts()
                results[col] = {
                    'distribution': (value_counts / len(df) * 100).to_dict(),
                    'unique_count': df[col].nunique(),
                    'mode': value_counts.index[0],
                    'mode_percentage': (value_counts.iloc[0] / len(df) * 100)
                }

        return results

    def _outlier_analysis(self, df: pd.DataFrame) -> Dict:
        """Detect and analyze outliers (excludes time/calendar columns)"""
        results = {}
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                        if c not in self.TIME_COLUMNS]

        for col in numeric_cols:
            outliers = self._detect_outliers(df[col])
            if outliers:
                results[col] = {
                    'outlier_count': len(outliers),
                    'outlier_percentage': len(outliers) / len(df) * 100,
                    'outlier_values': outliers[:10]  # First 10 outliers
                }

        return results

    def _analyze_distribution(self, series: pd.Series) -> Dict:
        """Analyze distribution of a numeric variable"""
        return {
            'mean': series.mean(),
            'median': series.median(),
            'std': series.std(),
            'min': series.min(),
            'max': series.max(),
            'q25': series.quantile(0.25),
            'q75': series.quantile(0.75),
            'iqr': series.quantile(0.75) - series.quantile(0.25)
        }

    def _detect_outliers(self, series: pd.Series) -> List:
        """Detect outliers using IQR method"""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = series[(series < lower_bound) | (series > upper_bound)].tolist()
        return outliers

    def _get_top_correlations(self, corr_matrix: pd.DataFrame, top_n: int = 10) -> List[Dict]:
        """Get top N correlations"""
        correlations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                correlations.append({
                    'var1': corr_matrix.columns[i],
                    'var2': corr_matrix.columns[j],
                    'correlation': corr_val
                })

        # Sort by absolute correlation
        correlations.sort(key=lambda x: abs(x['correlation']), reverse=True)
        return correlations[:top_n]

    def _generate_insights(self, df: pd.DataFrame, target: Optional[str] = None) -> List[str]:
        """Generate key insights from the analysis"""
        insights = []

        id_keywords = {
            'customerid', 'orderid', 'billno', 'invoiceno', 'transactionid', 
            'invoiceid', 'receiptid', 'purchaseid', 'billid', 'transactionno', 
            'customer_id', 'order_id', 'bill_no', 'invoice_no', 'transaction_id'
        }

        def is_excluded_col(col_name):
            col_norm = col_name.lower().replace('_', '').replace(' ', '').replace('-', '')
            is_id = any(k in col_norm for k in id_keywords)
            is_high_card = df[col_name].nunique() / len(df) > 0.95 and len(df) > 5
            return is_id or is_high_card

        # Basic insights
        insights.append(f"Dataset contains {len(df)} rows and {len(df.columns)} columns")

        # Missing values insight
        missing_pct = (df.isnull().sum() / len(df) * 100).mean()
        if missing_pct > 5:
            insights.append(f"⚠️ High missing data: {missing_pct:.1f}% average missing values across columns")

        # Target analysis
        if target and target in df.columns:
            if pd.api.types.is_numeric_dtype(df[target]):
                insights.append(f"🎯 Target variable '{target}' ranges from {df[target].min():.2f} to {df[target].max():.2f}")

                # Find top correlated variables (cleansed of identifiers/high cardinality)
                all_numeric = df.select_dtypes(include=[np.number]).columns
                numeric_cols = [c for c in all_numeric if not is_excluded_col(c)]
                
                if len(numeric_cols) > 1 and target in numeric_cols:
                    correlations = df[numeric_cols].corr()[target].abs().sort_values(ascending=False)
                    # Filter out target itself from correlations list
                    valid_correlations = correlations[correlations.index != target]
                    if not valid_correlations.empty:
                        top_corr = valid_correlations.index[0]
                        corr_val = valid_correlations.iloc[0]
                        if corr_val >= 0.30:
                            classification = (
                                'Strong' if corr_val >= 0.70 else
                                'Moderate' if corr_val >= 0.50 else
                                'Weak'
                            )
                            insights.append(f"📈 {classification} correlation: '{top_corr}' correlates with {target} (r={corr_val:.2f})")
                        else:
                            insights.append("No statistically meaningful correlations detected.")
                    else:
                        insights.append("No statistically meaningful correlations detected.")
                else:
                    insights.append("No statistically meaningful correlations detected.")

        # Categorical insights
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if is_excluded_col(col):
                continue
            if df[col].nunique() < 10:
                top_cat = df[col].value_counts().index[0]
                top_pct = df[col].value_counts().iloc[0] / len(df) * 100
                if top_pct > 50:
                    insights.append(f"📊 '{col}' is dominated by '{top_cat}' ({top_pct:.1f}%)")

        # Outlier insights (exclude time columns + identifiers + high cardinality)
        all_numeric = df.select_dtypes(include=[np.number]).columns
        numeric_cols = [c for c in all_numeric if c not in self.TIME_COLUMNS and not is_excluded_col(c)]
        outlier_cols = []
        for col in numeric_cols:
            outliers = self._detect_outliers(df[col])
            if len(outliers) > len(df) * 0.05:  # More than 5% outliers
                outlier_cols.append(col)

        if outlier_cols:
            insights.append(f"⚠️ Outliers detected in: {', '.join(outlier_cols)}")

        return insights

    def generate_visualizations(self, df: pd.DataFrame, target: Optional[str] = None) -> Dict:
        """Generate key visualizations for the dashboard"""
        plots = {}

        # Correlation heatmap
        numeric_df = df.select_dtypes(include=[np.number])
        if len(numeric_df.columns) > 1:
            corr_matrix = numeric_df.corr()
            fig = px.imshow(corr_matrix,
                          title="Correlation Heatmap",
                          color_continuous_scale="RdBu_r")
            plots['correlation_heatmap'] = fig

        # Distribution plots for key numeric variables
        key_numeric_cols = []
        if target and target in df.columns:
            key_numeric_cols.append(target)

        # Add other important numeric columns
        for col in numeric_df.columns:
            if col not in key_numeric_cols and df[col].nunique() > 10:
                key_numeric_cols.append(col)

        for col in key_numeric_cols[:5]:  # Limit to 5 plots
            fig = px.histogram(df, x=col, title=f"Distribution of {col}",
                             marginal="box", nbins=50)
            plots[f'distribution_{col}'] = fig

        # Categorical plots
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if df[col].nunique() < 10:
                fig = px.bar(df[col].value_counts().head(10),
                           title=f"Top Categories in {col}",
                           labels={'value': 'Count', 'index': col})
                plots[f'categorical_{col}'] = fig
                break  # Only one categorical plot

        # Time series plot if date column exists
        date_cols = [col for col in df.columns if df[col].dtype == 'datetime64[ns]' or 'date' in col.lower()]
        if date_cols and target and target in df.columns:
            date_col = date_cols[0]
            df_sorted = df.sort_values(date_col)
            fig = px.line(df_sorted, x=date_col, y=target,
                         title=f"{target} Over Time")
            plots['time_series'] = fig

        return plots
