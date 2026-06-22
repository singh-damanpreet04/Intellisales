"""
Data Type Detection and Schema Analysis
Automatically detects dataset structure and categorizes data types
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class DataTypeDetector:
    """Detects and categorizes different dataset types for sales analysis"""

    def __init__(self):
        self.dataset_types = {
            'datetime_columns': ['date', 'time', 'datetime', 'order_date', 'transaction_date'],
            'sales_columns': ['sales', 'revenue', 'amount', 'total', 'final_price'],
            'price_columns': ['price', 'base_price', 'unit_price', 'cost'],
            'quantity_columns': ['quantity', 'units', 'units_sold', 'qty'],
            'seasonal_columns': ['season', 'month', 'quarter', 'period'],
            'categorical_columns': ['category', 'brand', 'state', 'region', 'zone', 'gender', 'type']
        }

    def _normalize(self, text: str) -> str:
        """Normalize text for flexible matching (remove underscores, spaces)"""
        return text.lower().replace('_', '').replace(' ', '').replace('-', '')

    def _is_valid_date_column(self, series: pd.Series) -> bool:
        """
        Check if a column contains real dates (not numeric values misinterpreted as Unix timestamps).
        Requires >50% of non-null values to parse as dates within a reasonable year range (1990-2035).
        """
        sample = series.dropna().head(100)
        if len(sample) == 0:
            return False

        # Skip columns that are purely numeric - they are almost never actual date columns
        if pd.api.types.is_numeric_dtype(series):
            return False

        try:
            parsed = pd.to_datetime(sample, errors='coerce', dayfirst=True)
            valid = parsed.notna()
            if valid.sum() <= len(sample) * 0.5:
                return False

            # Check that dates are in a reasonable business range (not Unix epoch 1970)
            years = parsed[valid].dt.year
            reasonable = ((years >= 1990) & (years <= 2035))
            return reasonable.sum() >= valid.sum() * 0.5
        except:
            return False

    def _find_matching_columns(self, df: pd.DataFrame, keywords: List[str]) -> List[str]:
        """Find columns matching keywords with flexible normalization"""
        matched = []
        normalized_cols = {col: self._normalize(col) for col in df.columns}
        for keyword in keywords:
            norm_kw = self._normalize(keyword)
            for col, norm_col in normalized_cols.items():
                if norm_kw in norm_col or norm_col in norm_kw:
                    if col not in matched:
                        matched.append(col)
        return matched

    def detect_dataset_type(self, df: pd.DataFrame) -> str:
        """
        Detect the type of dataset based on available columns

        Returns:
            'type1': Has direct sales/revenue + date columns
            'type2': Has sales + seasonal columns
            'type3': Has price + quantity (needs sales calculation)
        """
        sales_cols = self._find_matching_columns(df, self.dataset_types['sales_columns'])
        date_cols = self._find_matching_columns(df, self.dataset_types['datetime_columns'])
        seasonal_cols = self._find_matching_columns(df, self.dataset_types['seasonal_columns'])
        price_cols = self._find_matching_columns(df, self.dataset_types['price_columns'])
        qty_cols = self._find_matching_columns(df, self.dataset_types['quantity_columns'])

        has_sales = len(sales_cols) > 0
        has_date = len(date_cols) > 0
        has_seasonal = len(seasonal_cols) > 0
        has_price = len(price_cols) > 0
        has_quantity = len(qty_cols) > 0

        if has_sales and has_date:
            return 'type1'  # Direct sales with dates
        elif has_sales and has_seasonal:
            return 'type2'  # Sales with seasonal data
        elif has_price and has_quantity:
            return 'type3'  # Price and quantity (calculate sales)
        else:
            return 'unknown'

    def get_column_mappings(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """Map columns to their types based on names and data types"""
        mappings = {}

        for col_type, keywords in self.dataset_types.items():
            # Flexible name-based matching
            matched_cols = self._find_matching_columns(df, keywords)

            # Additional type-based detection for datetime columns
            if col_type == 'datetime_columns':
                for col in df.columns:
                    if col not in matched_cols:
                        if self._is_valid_date_column(df[col]):
                            matched_cols.append(col)

            mappings[col_type] = list(set(matched_cols))

        return mappings

    def analyze_schema(self, df: pd.DataFrame) -> Dict:
        """Comprehensive schema analysis"""
        analysis = {
            'dataset_type': self.detect_dataset_type(df),
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'column_mappings': self.get_column_mappings(df),
            'data_types': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'datetime_columns': [],
            'duplicate_rows': df.duplicated().sum()
        }

        # Detect datetime columns (only real date columns, not numeric masquerading as dates)
        for col in df.columns:
            if self._is_valid_date_column(df[col]):
                analysis['datetime_columns'].append(col)

        return analysis
