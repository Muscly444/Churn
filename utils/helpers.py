"""Helper functions"""

import streamlit as st
import pandas as pd
import os
from datetime import datetime


def create_directories():
    """Create necessary directories if they don't exist"""
    directories = ['data/raw', 'data/processed', 'models', 'logs']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def get_timestamp():
    """Get current timestamp for file naming"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def display_metrics(metrics: dict):
    """Display model metrics in Streamlit"""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    with col2:
        st.metric("Precision", f"{metrics['precision']:.2%}")
    with col3:
        st.metric("Recall", f"{metrics['recall']:.2%}")
    with col4:
        st.metric("F1 Score", f"{metrics['f1_score']:.2%}")


def validate_input_data(data: dict, required_fields: list) -> bool:
    """Validate if all required fields are present in input data"""
    missing_fields = set(required_fields) - set(data.keys())
    if missing_fields:
        st.error(f"Missing required fields: {missing_fields}")
        return False
    return True


def format_prediction_result(prediction: int, probability: list) -> dict:
    """Format prediction results for display"""
    return {
        'prediction': 'Churn' if prediction == 1 else 'No Churn',
        'churn_probability': probability[1],
        'no_churn_probability': probability[0],
        'confidence': max(probability)
    }