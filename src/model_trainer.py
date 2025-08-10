"""Model training utilities"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os
from typing import Tuple, Dict, Any
import streamlit as st


class ModelTrainer:
    """Handle model training operations"""

    def __init__(self, model_type: str = 'random_forest'):
        self.model_type = model_type
        self.model = None
        self.metrics = {}

    def initialize_model(self, model_params: dict = None):
        """Initialize the model with given parameters"""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(**(model_params or {}))
        elif self.model_type == 'logistic_regression':
            self.model = LogisticRegression(**(model_params or {}))
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Train the model and return metrics"""
        # Train the model
        self.model.fit(X_train, y_train)

        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)

        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='binary'),
            'recall': recall_score(y_test, y_pred, average='binary'),
            'f1_score': f1_score(y_test, y_pred, average='binary')
        }

        # Cross-validation score
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5)
        self.metrics['cv_mean'] = cv_scores.mean()
        self.metrics['cv_std'] = cv_scores.std()

        return self.metrics, y_pred, y_pred_proba

    def get_feature_importance(self, feature_names: list) -> Dict[str, float]:
        """Get feature importance for tree-based models"""
        if hasattr(self.model, 'feature_importances_'):
            importance_dict = dict(zip(feature_names, self.model.feature_importances_))
            return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        return {}

    def save_model(self, path: str):
        """Save the trained model"""
        joblib.dump(self.model, path)

    def load_model(self, path: str):
        """Load a trained model"""
        self.model = joblib.load(path)