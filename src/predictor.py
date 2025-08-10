"""Prediction utilities"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
import streamlit as st


class ChurnPredictor:
    """Handle churn predictions"""

    def __init__(self, model, preprocessor):
        self.model = model
        self.preprocessor = preprocessor

    def predict_single(self, customer_data: dict) -> Tuple[int, np.ndarray]:
        """Predict churn for a single customer"""
        # Preprocess the input data
        X_processed = self.preprocessor.preprocess_new_data(customer_data)

        # Make prediction
        prediction = self.model.predict(X_processed)[0]
        probability = self.model.predict_proba(X_processed)[0]

        return prediction, probability

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict churn for multiple customers"""
        # Remove target column if present
        if 'Churn' in df.columns:
            df_features = df.drop('Churn', axis=1)
        else:
            df_features = df

        # Preprocess the data
        X_processed, _ = self.preprocessor.preprocess_data(df_features, fit=False)

        # Make predictions
        predictions = self.model.predict(X_processed)
        probabilities = self.model.predict_proba(X_processed)

        # Add predictions to dataframe
        result_df = df.copy()
        result_df['Predicted_Churn'] = predictions
        result_df['Churn_Probability'] = probabilities[:, 1]
        result_df['No_Churn_Probability'] = probabilities[:, 0]

        return result_df

    def get_prediction_explanation(self, customer_data: dict,
                                   feature_importance: dict) -> List[str]:
        """Get explanation for the prediction"""
        explanations = []

        # Get top 5 important features
        top_features = list(feature_importance.keys())[:5]

        for feature in top_features:
            if feature in customer_data:
                value = customer_data[feature]
                importance = feature_importance[feature]
                explanations.append(
                    f"• {feature}: {value} (importance: {importance:.3f})"
                )

        return explanations