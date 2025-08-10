"""Data loading utilities"""

import pandas as pd
import streamlit as st
from typing import Optional
import os


class DataLoader:
    """Handle data loading operations"""

    @staticmethod
    @st.cache_data
    def load_data(file_path: str) -> Optional[pd.DataFrame]:
        """Load data from CSV file"""
        try:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                return df
            else:
                st.error(f"File not found: {file_path}")
                return None
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return None

    @staticmethod
    def validate_data(df: pd.DataFrame, required_columns: list) -> bool:
        """Validate if required columns exist in the dataframe"""
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            st.error(f"Missing required columns: {missing_columns}")
            return False
        return True

    @staticmethod
    def get_data_info(df: pd.DataFrame) -> dict:
        """Get basic information about the dataset"""
        return {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_columns': df.select_dtypes(include=['int64', 'float64']).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist()
        }