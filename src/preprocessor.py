"""Data preprocessing pipeline"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os
from typing import Tuple, Dict
import streamlit as st


class DataPreprocessor:
    """Handle all data preprocessing operations"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset"""
        df_processed = df.copy()

        # Numeric columns: fill with median
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df_processed[col].isnull().any():
                df_processed[col].fillna(df_processed[col].median(), inplace=True)

        # Categorical columns: fill with mode
        categorical_columns = df_processed.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if df_processed[col].isnull().any():
                mode_value = df_processed[col].mode()[0] if not df_processed[col].mode().empty else 'Unknown'
                df_processed[col].fillna(mode_value, inplace=True)

        return df_processed

    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical features"""
        df_encoded = df.copy()
        categorical_columns = df_encoded.select_dtypes(include=['object']).columns

        for col in categorical_columns:
            if col != 'Churn':  # Skip target column for now
                if fit:
                    le = LabelEncoder()
                    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories
                        le = self.label_encoders[col]
                        df_encoded[col] = df_encoded[col].apply(
                            lambda x: le.transform([x])[0] if x in le.classes_ else -1
                        )

        return df_encoded

    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """Scale numerical features"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        return X_scaled

    def preprocess_data(self, df: pd.DataFrame, target_column: str = 'Churn',
                        fit: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Complete preprocessing pipeline"""
        # Handle missing values
        df_processed = self.handle_missing_values(df)

        # Encode categorical features
        df_encoded = self.encode_categorical_features(df_processed, fit=fit)

        # Encode target variable if it exists and is categorical
        if target_column in df_encoded.columns:
            if df_encoded[target_column].dtype == 'object':
                if fit:
                    le_target = LabelEncoder()
                    y = le_target.fit_transform(df_encoded[target_column])
                    self.label_encoders[target_column] = le_target
                else:
                    y = self.label_encoders[target_column].transform(df_encoded[target_column])
            else:
                y = df_encoded[target_column].values

            # Separate features and target
            X = df_encoded.drop(target_column, axis=1)
        else:
            X = df_encoded
            y = None

        # Store feature columns
        if fit:
            self.feature_columns = X.columns.tolist()

        # Scale features
        X_scaled = self.scale_features(X, fit=fit)

        return X_scaled, y

    def preprocess_new_data(self, input_data: dict) -> np.ndarray:
        """Preprocess new customer data for prediction"""
        # Create DataFrame from input
        df = pd.DataFrame([input_data])

        # Ensure all expected columns are present
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0  # Default value for missing columns

        # Select only the columns used during training
        df = df[self.feature_columns]

        # Encode categorical features
        df_encoded = self.encode_categorical_features(df, fit=False)

        # Scale features
        X_scaled = self.scale_features(df_encoded, fit=False)

        return X_scaled

    def save_preprocessor(self, path: str):
        """Save preprocessor object"""
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns
        }, path)

    def load_preprocessor(self, path: str):
        """Load preprocessor object"""
        preprocessor_dict = joblib.load(path)
        self.scaler = preprocessor_dict['scaler']
        self.label_encoders = preprocessor_dict['label_encoders']
        self.feature_columns = preprocessor_dict['feature_columns']