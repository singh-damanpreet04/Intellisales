"""
Utility helper functions for IntelliSales
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import base64
from io import BytesIO

def load_data(file) -> pd.DataFrame:
    """Load data from various file formats"""
    try:
        if file.name.endswith('.csv'):
            return pd.read_csv(file)
        elif file.name.endswith(('.xls', '.xlsx')):
            return pd.read_excel(file)
        else:
            raise ValueError("Unsupported file format. Please upload CSV or Excel file.")
    except Exception as e:
        raise ValueError(f"Error loading file: {str(e)}")

def get_download_link(df: pd.DataFrame, filename: str = "data.csv") -> str:
    """Generate download link for dataframe"""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="{filename}">Download CSV File</a>'

def format_number(num: float, prefix: str = "") -> str:
    """Format large numbers for display"""
    if abs(num) >= 1_000_000_000:
        return f"{prefix}{num/1_000_000_000:.2f}B"
    elif abs(num) >= 1_000_000:
        return f"{prefix}{num/1_000_000:.2f}M"
    elif abs(num) >= 1_000:
        return f"{prefix}{num/1_000:.2f}K"
    else:
        return f"{prefix}{num:.2f}"
