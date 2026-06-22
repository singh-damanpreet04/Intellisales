"""
Data Preprocessing Pipeline for Multiple Dataset Types
Handles cleaning, transformation, and feature engineering
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Preprocesses different types of sales datasets.
    NOTE: Categorical encoding is now handled by the ML pipeline's
    ColumnTransformer (OneHotEncoder) to avoid manual _encoded columns
    and mismatch between preprocessing and model feature names."""

    # Time/calendar columns to exclude from outlier analysis
    TIME_COLUMNS = {'year', 'month', 'day', 'weekday', 'quarter'}

    def __init__(self):
        self.dataset_info = {}

    def preprocess_dataset(self, df: pd.DataFrame, dataset_type: str, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict]:
        """
        Main preprocessing pipeline based on dataset type

        Args:
            df: Input dataframe
            dataset_type: 'type1', 'type2', or 'type3'

        Returns:
            Processed dataframe and preprocessing metadata
        """
        logger.info(f"Preprocessing dataset of type: {dataset_type}")

        # Basic cleaning
        df = self._basic_cleaning(df)

        # Type-specific preprocessing
        if dataset_type == 'type1':
            df, metadata = self._preprocess_type1(df)
        elif dataset_type == 'type2':
            df, metadata = self._preprocess_type2(df)
        elif dataset_type == 'type3':
            df, metadata = self._preprocess_type3(df)
        else:
            df, metadata = self._preprocess_unknown(df)

        # Override target_column in metadata if explicitly passed by user
        if target_col:
            metadata['target_column'] = target_col

        # Common preprocessing (shield active target column from outlier capping)
        active_target = metadata.get('target_column')
        df = self._common_preprocessing(df, active_target)

        metadata.update({
            'original_shape': df.shape,
            'processed_shape': df.shape,
            'columns_added': [],
            'columns_removed': []
        })

        return df, metadata

    def _basic_cleaning(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic data cleaning operations"""
        # Remove duplicate rows
        df = df.drop_duplicates()

        # Handle missing values
        df = self._handle_missing_values(df)

        # Convert data types
        df = self._convert_data_types(df)

        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values appropriately using robust dtype detection."""
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if pd.api.types.is_numeric_dtype(df[col]):
                    # Numeric: fill with median
                    df[col] = df[col].fillna(df[col].median())
                else:
                    # Categorical: fill with mode
                    mode_val = df[col].mode()
                    fill_val = mode_val.iloc[0] if not mode_val.empty else 'Unknown'
                    df[col] = df[col].fillna(fill_val)

        return df

    def _convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert columns to appropriate data types using robust detection."""
        for col in df.columns:
            # Try to convert to datetime
            if pd.api.types.is_object_dtype(df[col]):
                try:
                    # Defensive: avoid parsing every object column (e.g., names, free-text)
                    # which can be slow and cause the app to appear stuck.
                    norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
                    looks_datetime = ('date' in norm) or ('time' in norm) or ('datetime' in norm)

                    if looks_datetime:
                        df[col] = pd.to_datetime(df[col], errors='coerce', dayfirst=True)
                    else:
                        # Only convert if a small sample parses cleanly.
                        sample = df[col].dropna().astype(str).head(50)
                        if len(sample) > 0:
                            parsed = pd.to_datetime(sample, errors='coerce', dayfirst=True)
                            if parsed.notna().sum() >= len(sample) * 0.8:
                                df[col] = pd.to_datetime(df[col], errors='coerce', dayfirst=True)
                except Exception as e:
                    logger.debug("Could not convert %s to datetime: %s", col, e)

            # Convert numeric strings to numbers
            if pd.api.types.is_object_dtype(df[col]):
                try:
                    parsed = pd.to_numeric(df[col], errors='coerce')
                    if parsed.notna().sum() > len(df) * 0.8:
                        df[col] = parsed
                except Exception as e:
                    logger.debug("Could not convert %s to numeric: %s", col, e)

        return df

    def _find_sales_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find the sales/revenue/amount column dynamically using robust numeric detection."""
        keywords = ['sales', 'revenue', 'amount', 'total', 'final_price']
        for kw in keywords:
            norm_kw = kw.replace('_', '')
            for col in df.columns:
                norm_col = col.lower().replace('_', '').replace(' ', '').replace('-', '')
                if norm_kw in norm_col:
                    if pd.api.types.is_numeric_dtype(df[col]):
                        return col
        return None

    def _find_date_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find the date column with flexible matching"""
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col
            norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            if 'date' in norm or 'time' in norm or 'datetime' in norm:
                return col
        return None

    def _preprocess_type1(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Process datasets with direct sales and date columns"""
        metadata = {'type': 'type1', 'description': 'Direct sales with datetime'}

        # Ensure date column exists and is datetime
        date_col = self._find_date_column(df)
        if date_col:
            metadata['date_column'] = date_col
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce', dayfirst=True)
            df = df.dropna(subset=[date_col])
            df = df.sort_values(date_col)

            # Add time-based features
            df['year'] = df[date_col].dt.year
            df['month'] = df[date_col].dt.month
            df['day'] = df[date_col].dt.day
            df['weekday'] = df[date_col].dt.weekday
            df['quarter'] = df[date_col].dt.quarter

        # Identify sales column flexibly
        sales_col = self._find_sales_column(df)
        if sales_col:
            metadata['target_column'] = sales_col

        return df, metadata

    def _preprocess_type2(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Process datasets with sales and seasonal columns"""
        metadata = {'type': 'type2', 'description': 'Sales with seasonal data'}

        # Seasonal columns are kept as-is (object/category) so the ML pipeline's
        # OneHotEncoder can handle them robustly (fixes issue #7).

        # Identify sales column flexibly
        sales_col = self._find_sales_column(df)
        if sales_col:
            metadata['target_column'] = sales_col

        return df, metadata

    def _find_price_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find price column with flexible matching"""
        keywords = ['price', 'baseprice', 'unitprice', 'cost', 'unit_price', 'base_price']
        for col in df.columns:
            norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            for kw in keywords:
                if kw.replace('_', '') in norm:
                    return col
        return None

    def _find_quantity_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find quantity column with flexible matching"""
        keywords = ['quantity', 'units', 'unitssold', 'qty', 'units_sold']
        for col in df.columns:
            norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            for kw in keywords:
                if kw.replace('_', '') in norm:
                    return col
        return None

    def _preprocess_type3(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Process datasets with price and quantity (calculate sales)"""
        metadata = {'type': 'type3', 'description': 'Price and quantity data'}

        # Find price and quantity columns flexibly
        price_col = self._find_price_column(df)
        qty_col = self._find_quantity_column(df)

        if price_col and qty_col:
            # Calculate sales/revenue
            df['calculated_sales'] = df[price_col] * df[qty_col]
            metadata['target_column'] = 'calculated_sales'
            metadata['calculation'] = f'{price_col} * {qty_col}'
            # Store source columns so the trainer can exclude them from the feature
            # matrix — calculated_sales = price_col × qty_col, so both inputs
            # are direct algebraic components of the target  (Phase 1 — Change 2).
            metadata['leakage_source_columns'] = [price_col, qty_col]

            # Add date column if it exists
            date_col = self._find_date_column(df)
            if date_col:
                metadata['date_column'] = date_col
                df[date_col] = pd.to_datetime(df[date_col], errors='coerce', dayfirst=True)
                df = df.dropna(subset=[date_col])
                df = df.sort_values(date_col)

                # Add time features
                df['year'] = df[date_col].dt.year
                df['month'] = df[date_col].dt.month
                df['day'] = df[date_col].dt.day
                df['weekday'] = df[date_col].dt.weekday
                df['quarter'] = df[date_col].dt.quarter

        return df, metadata

    def _preprocess_unknown(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Handle unknown dataset types"""
        metadata = {'type': 'unknown', 'description': 'Unknown dataset structure'}

        # Try to find a sales-like column first
        sales_col = self._find_sales_column(df)
        if sales_col:
            metadata['target_column'] = sales_col
        else:
            # Try to compute sales from price * quantity
            price_col = self._find_price_column(df)
            qty_col = self._find_quantity_column(df)
            if price_col and qty_col:
                df['calculated_sales'] = df[price_col] * df[qty_col]
                metadata['target_column'] = 'calculated_sales'
                metadata['calculation'] = f'{price_col} * {qty_col}'
                # Store source columns so the trainer can exclude them  (Phase 1 — Change 2).
                metadata['leakage_source_columns'] = [price_col, qty_col]
            else:
                # Target column could not be automatically identified.
                # Do not silently fall back to customer demographic columns.
                logger.warning("No sales-like column or price/quantity columns matched in unknown dataset type. Leaving target_column empty to trigger streamlit validation guard.")

        # Try to find and parse date column
        date_col = self._find_date_column(df)
        if date_col:
            metadata['date_column'] = date_col
            try:
                df[date_col] = pd.to_datetime(df[date_col], errors='coerce', dayfirst=True)
                df = df.dropna(subset=[date_col])
                df = df.sort_values(date_col)
                df['year'] = df[date_col].dt.year
                df['month'] = df[date_col].dt.month
                df['day'] = df[date_col].dt.day
                df['weekday'] = df[date_col].dt.weekday
                df['quarter'] = df[date_col].dt.quarter
            except Exception as e:
                logger.warning("Date parsing failed in unknown preprocessing: %s", e)

        return df, metadata

    def _common_preprocessing(self, df: pd.DataFrame, target_col: Optional[str] = None) -> pd.DataFrame:
        """Common preprocessing steps for all dataset types.
        NOTE: Categorical encoding is handled by the ML pipeline's ColumnTransformer
        (OneHotEncoder) to avoid manual _encoded columns and zero-variance bugs."""

        # Handle outliers (exclude time/calendar columns and active target)
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                        if c not in self.TIME_COLUMNS and c != target_col]
        for col in numeric_cols:
            df = self._handle_outliers(df, col)

        return df

    def _handle_outliers(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """Handle outliers using IQR method"""
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Cap outliers
        df[column] = np.where(df[column] < lower_bound, lower_bound, df[column])
        df[column] = np.where(df[column] > upper_bound, upper_bound, df[column])

        return df

    def get_feature_importance_ready_data(self, df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare data for feature importance analysis.
        Keeps categorical columns as-is so the pipeline can encode them."""
        feature_cols = [col for col in df.columns if col != target_col]

        X = df[feature_cols]
        y = df[target_col]

        return X, y
