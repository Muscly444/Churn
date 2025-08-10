"""Configuration settings for the Customer Churn Prediction App"""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
RAW_DATA_PATH = os.path.join(DATA_DIR, 'raw', 'customer_churn.csv')

# Create directories if they don't exist
os.makedirs(os.path.join(DATA_DIR, 'raw'), exist_ok=True)
os.makedirs(os.path.join(DATA_DIR, 'processed'), exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Model settings
MODEL_CONFIGS = {
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 5,
        'random_state': 42
    },
    'logistic_regression': {
        'max_iter': 1000,
        'random_state': 42
    }
}

# Feature columns (update based on your dataset)
NUMERIC_FEATURES = ['tenure', 'MonthlyCharges', 'TotalCharges']
CATEGORICAL_FEATURES = ['gender', 'Partner', 'Dependents', 'PhoneService',
                       'MultipleLines', 'InternetService', 'OnlineSecurity',
                       'OnlineBackup', 'DeviceProtection', 'TechSupport',
                       'StreamingTV', 'StreamingMovies', 'Contract',
                       'PaperlessBilling', 'PaymentMethod']
TARGET_COLUMN = 'Churn'

# App settings
APP_TITLE = "🔮 Customer Churn Prediction System"
APP_ICON = "📊"