"""
Customer Churn Prediction Web Application
A comprehensive tool for predicting customer churn using machine learning
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import joblib
import warnings

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🔮 Customer Churn Prediction System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
def initialize_session_state():
    """Initialize all session state variables"""
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'scaler' not in st.session_state:
        st.session_state.scaler = None
    if 'label_encoders' not in st.session_state:
        st.session_state.label_encoders = {}
    if 'feature_columns' not in st.session_state:
        st.session_state.feature_columns = []
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    if 'metrics' not in st.session_state:
        st.session_state.metrics = {}
    if 'feature_importance' not in st.session_state:
        st.session_state.feature_importance = {}
    if 'test_results' not in st.session_state:
        st.session_state.test_results = {}


# Helper Functions
def create_sample_data():
    """Create sample customer churn data for demonstration"""
    np.random.seed(42)
    n_samples = 1000

    data = {
        'customerID': [f'CUST{i:04d}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples),
        'tenure': np.random.randint(0, 73, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'],
                                          n_samples),
        'MonthlyCharges': np.round(np.random.uniform(18.0, 120.0, n_samples), 2),
        'TotalCharges': np.round(np.random.uniform(18.0, 8000.0, n_samples), 2),
        'Churn': np.random.choice(['Yes', 'No'], n_samples, p=[0.27, 0.73])
    }

    df = pd.DataFrame(data)

    # Add some realistic patterns
    for i in range(len(df)):
        if df.loc[i, 'tenure'] > 48:
            df.loc[i, 'Churn'] = np.random.choice(['Yes', 'No'], p=[0.1, 0.9])
        elif df.loc[i, 'tenure'] < 12:
            df.loc[i, 'Churn'] = np.random.choice(['Yes', 'No'], p=[0.5, 0.5])

    return df


@st.cache_data
def load_data():
    """Load customer churn data"""
    try:
        # Try to load from file
        if os.path.exists('customer_churn.csv'):
            df = pd.read_csv('customer_churn.csv')
            # st.info("📁 Loaded existing data file: customer_churn.csv")
        else:
            # Create sample data if file doesn't exist
            df = create_sample_data()
            df.to_csv('customer_churn.csv', index=False)
            st.info("📁 Created sample data file: customer_churn.csv")
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return create_sample_data()  # Return sample data as fallback


def preprocess_data(df, is_training=True):
    """Preprocess the data for model training or prediction"""
    try:
        df_processed = df.copy()

        # Remove customerID if present
        if 'customerID' in df_processed.columns:
            df_processed = df_processed.drop('customerID', axis=1)

        # Handle TotalCharges conversion
        if 'TotalCharges' in df_processed.columns:
            df_processed['TotalCharges'] = pd.to_numeric(df_processed['TotalCharges'], errors='coerce')
            df_processed['TotalCharges'].fillna(df_processed['TotalCharges'].median(), inplace=True)

        # Separate features and target
        if 'Churn' in df_processed.columns:
            X = df_processed.drop('Churn', axis=1)
            y = df_processed['Churn']
        else:
            X = df_processed
            y = None

        # Get categorical columns (excluding numeric ones)
        categorical_columns = X.select_dtypes(include=['object']).columns.tolist()

        # Encode categorical variables
        X_encoded = X.copy()

        for col in categorical_columns:
            if is_training:
                le = LabelEncoder()
                X_encoded[col] = le.fit_transform(X[col].astype(str))
                st.session_state.label_encoders[col] = le
            else:
                if col in st.session_state.label_encoders:
                    le = st.session_state.label_encoders[col]
                    # Handle unseen categories
                    try:
                        X_encoded[col] = X[col].apply(
                            lambda x: le.transform([str(x)])[0] if str(x) in le.classes_ else 0
                        )
                    except Exception:
                        X_encoded[col] = 0  # Default value for unknown categories

        # Store feature columns
        if is_training:
            st.session_state.feature_columns = X_encoded.columns.tolist()

        # Ensure we have the right columns for prediction
        if not is_training:
            # Add missing columns with default values
            for col in st.session_state.feature_columns:
                if col not in X_encoded.columns:
                    X_encoded[col] = 0
            # Select only the columns used during training
            X_encoded = X_encoded[st.session_state.feature_columns]

        # Scale features
        if is_training:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_encoded)
            st.session_state.scaler = scaler
        else:
            if st.session_state.scaler is not None:
                X_scaled = st.session_state.scaler.transform(X_encoded)
            else:
                raise ValueError("Scaler not found. Please train the model first.")

        # Encode target variable
        if y is not None:
            y_encoded = (y == 'Yes').astype(int)
            return X_scaled, y_encoded

        return X_scaled, None

    except Exception as e:
        st.error(f"Error in preprocessing: {str(e)}")
        return None, None


def train_model(model_type, test_size):
    """Train the selected model"""
    with st.spinner("🔄 Training model..."):
        try:
            # Load data
            df = load_data()
            if df is None or df.empty:
                st.error("No data available for training")
                return

            # Check if Churn column exists
            if 'Churn' not in df.columns:
                st.error("Target column 'Churn' not found in the data")
                return

            # Preprocess data
            X, y = preprocess_data(df, is_training=True)

            if X is None or y is None:
                st.error("Error in data preprocessing")
                return

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )

            # Initialize model
            if model_type == "Random Forest":
                model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42
                )
            else:  # Logistic Regression
                model = LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )

            # Train model
            model.fit(X_train, y_train)

            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)

            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1_score': f1_score(y_test, y_pred, zero_division=0)
            }

            # Get feature importance for Random Forest
            if model_type == "Random Forest":
                feature_importance = dict(zip(
                    st.session_state.feature_columns,
                    model.feature_importances_
                ))
                st.session_state.feature_importance = dict(
                    sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
                )

            # Store in session state
            st.session_state.model = model
            st.session_state.model_trained = True
            st.session_state.metrics = metrics
            st.session_state.test_results = {
                'y_test': y_test,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }

            st.success("✅ Model trained successfully!")

            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
            with col2:
                st.metric("Precision", f"{metrics['precision']:.2%}")
            with col3:
                st.metric("Recall", f"{metrics['recall']:.2%}")
            with col4:
                st.metric("F1 Score", f"{metrics['f1_score']:.2%}")

        except Exception as e:
            st.error(f"❌ Error training model: {str(e)}")


def predict_single_customer(customer_data):
    """Make prediction for a single customer"""
    try:
        # Check if model is trained
        if not st.session_state.model_trained or st.session_state.model is None:
            st.error("Model not trained. Please train a model first.")
            return None, None

        # Create DataFrame from input
        input_df = pd.DataFrame([customer_data])

        # Preprocess
        X_scaled, _ = preprocess_data(input_df, is_training=False)

        if X_scaled is None:
            return None, None

        # Make prediction
        prediction = st.session_state.model.predict(X_scaled)[0]
        probability = st.session_state.model.predict_proba(X_scaled)[0]

        return prediction, probability

    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None, None


def display_data_overview():
    """Display data overview and exploration"""
    st.header("📊 Data Overview")

    df = load_data()
    if df is None or df.empty:
        st.error("No data available")
        return

    # Basic statistics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Records", len(df))
    with col2:
        st.metric("Total Features", len(df.columns))
    with col3:
        numeric_cols = df.select_dtypes(include=[np.number]).shape[1]
        st.metric("Numeric Features", numeric_cols)
    with col4:
        categorical_cols = df.select_dtypes(include=['object']).shape[1]
        st.metric("Categorical Features", categorical_cols)

    # Data preview
    st.subheader("Data Preview")
    st.dataframe(df.head(10))

    # Churn distribution
    if 'Churn' in df.columns:
        st.subheader("Churn Distribution")

        col1, col2 = st.columns(2)

        with col1:
            churn_counts = df['Churn'].value_counts()
            fig = px.pie(
                values=churn_counts.values,
                names=churn_counts.index,
                title='Customer Churn Distribution',
                color_discrete_map={'Yes': '#FF6B6B', 'No': '#4ECDC4'}
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("### Churn Statistics")
            total = len(df)
            churned = (df['Churn'] == 'Yes').sum()
            retained = (df['Churn'] == 'No').sum()
            churn_rate = (churned / total) * 100 if total > 0 else 0

            st.metric("Total Customers", f"{total:,}")
            st.metric("Churned Customers", f"{churned:,}")
            st.metric("Retained Customers", f"{retained:,}")
            st.metric("Churn Rate", f"{churn_rate:.1f}%")


def predict_new_customer():
    """Interface for predicting churn for a new customer"""
    st.header("🎯 New Customer Churn Prediction")

    if not st.session_state.model_trained:
        st.info("👈 Please train a model first using the sidebar")
        return

    st.subheader("Enter Customer Information")

    # Create input form
    col1, col2, col3 = st.columns(3)

    customer_data = {}

    with col1:
        st.markdown("**Demographics**")
        customer_data['gender'] = st.selectbox("Gender", ['Male', 'Female'])
        customer_data['SeniorCitizen'] = st.selectbox("Senior Citizen", [0, 1],
                                                      format_func=lambda x: 'Yes' if x == 1 else 'No')
        customer_data['Partner'] = st.selectbox("Partner", ['Yes', 'No'])
        customer_data['Dependents'] = st.selectbox("Dependents", ['Yes', 'No'])

    with col2:
        st.markdown("**Services**")
        customer_data['PhoneService'] = st.selectbox("Phone Service", ['Yes', 'No'])
        customer_data['MultipleLines'] = st.selectbox("Multiple Lines", ['Yes', 'No', 'No phone service'])
        customer_data['InternetService'] = st.selectbox("Internet Service", ['DSL', 'Fiber optic', 'No'])
        customer_data['OnlineSecurity'] = st.selectbox("Online Security", ['Yes', 'No', 'No internet service'])

    with col3:
        st.markdown("**Account Information**")
        customer_data['tenure'] = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
        customer_data['Contract'] = st.selectbox("Contract", ['Month-to-month', 'One year', 'Two year'])
        customer_data['PaperlessBilling'] = st.selectbox("Paperless Billing", ['Yes', 'No'])
        customer_data['PaymentMethod'] = st.selectbox("Payment Method",
                                                      ['Electronic check', 'Mailed check', 'Bank transfer',
                                                       'Credit card'])

    # Additional services
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Additional Services**")
        customer_data['OnlineBackup'] = st.selectbox("Online Backup", ['Yes', 'No', 'No internet service'])
        customer_data['DeviceProtection'] = st.selectbox("Device Protection", ['Yes', 'No', 'No internet service'])
        customer_data['TechSupport'] = st.selectbox("Tech Support", ['Yes', 'No', 'No internet service'])

    with col2:
        st.markdown("**Entertainment**")
        customer_data['StreamingTV'] = st.selectbox("Streaming TV", ['Yes', 'No', 'No internet service'])
        customer_data['StreamingMovies'] = st.selectbox("Streaming Movies", ['Yes', 'No', 'No internet service'])

    # Charges
    st.markdown("**Charges**")
    col1, col2 = st.columns(2)

    with col1:
        customer_data['MonthlyCharges'] = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=50.0,
            step=0.01
        )

    with col2:
        customer_data['TotalCharges'] = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=1000.0,
            step=0.01
        )

    # Prediction button
    if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
        with st.spinner("Making prediction..."):
            prediction, probability = predict_single_customer(customer_data)

            if prediction is not None:
                st.markdown("---")
                st.subheader("Prediction Results")

                col1, col2, col3 = st.columns([1, 2, 1])

                with col2:
                    if prediction == 1:
                        st.error("🚨 **High Churn Risk**")
                        st.markdown(f"### Churn Probability: {probability[1]:.1%}")
                        st.markdown("This customer is likely to churn. Consider retention strategies.")
                    else:
                        st.success("✅ **Low Churn Risk**")
                        st.markdown(f"### Retention Probability: {probability[0]:.1%}")
                        st.markdown("This customer is likely to stay.")

                    # Probability gauge
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=probability[1] * 100,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Churn Risk (%)"},
                        delta={'reference': 50},
                        gauge={
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "darkred" if probability[1] > 0.5 else "darkgreen"},
                            'steps': [
                                {'range': [0, 25], 'color': "lightgreen"},
                                {'range': [25, 50], 'color': "lightyellow"},
                                {'range': [50, 75], 'color': "orange"},
                                {'range': [75, 100], 'color': "lightcoral"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 90
                            }
                        }
                    ))
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)

                # Show feature importance if available
                if st.session_state.feature_importance:
                    st.markdown("---")
                    st.subheader("Key Factors")

                    # Get top 5 features
                    top_features = list(st.session_state.feature_importance.items())[:5]

                    for feature, importance in top_features:
                        if feature in customer_data:
                            value = customer_data[feature]
                            st.markdown(f"• **{feature}**: {value} (Importance: {importance:.3f})")


def batch_prediction():
    """Handle batch predictions from uploaded file"""
    st.header("📋 Batch Prediction")

    if not st.session_state.model_trained:
        st.info("👈 Please train a model first using the sidebar")
        return

    st.markdown("Upload a CSV file with customer data for batch predictions")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="File should contain the same columns as the training data (excluding 'Churn')"
    )

    if uploaded_file is not None:
        try:
            # Load the file
            batch_df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(batch_df)} records")

            # Preview data
            with st.expander("Preview uploaded data"):
                st.dataframe(batch_df.head())

            if st.button("🚀 Generate Predictions", type="primary"):
                with st.spinner("Processing predictions..."):
                    # Make predictions for each row
                    predictions = []
                    probabilities = []

                    for _, row in batch_df.iterrows():
                        pred, prob = predict_single_customer(row.to_dict())
                        if pred is not None:
                            predictions.append(pred)
                            probabilities.append(prob[1])
                        else:
                            predictions.append(None)
                            probabilities.append(None)

                    # Add predictions to dataframe
                    batch_df['Predicted_Churn'] = ['Yes' if p == 1 else 'No' if p == 0 else 'Error' for p in
                                                   predictions]
                    batch_df['Churn_Probability'] = probabilities

                    # Create risk categories, handling None values
                    valid_probs = [p for p in probabilities if p is not None]
                    if valid_probs:
                        batch_df['Risk_Category'] = batch_df['Churn_Probability'].apply(
                            lambda x: 'High Risk' if x is not None and x > 0.7
                                     else 'Medium Risk' if x is not None and x > 0.3
                                     else 'Low Risk' if x is not None
                                     else 'Error'
                        )

                        # Display results
                        st.markdown("---")
                        st.subheader("Prediction Summary")

                        col1, col2, col3, col4 = st.columns(4)

                        with col1:
                            total = len(batch_df)
                            st.metric("Total Customers", total)

                        with col2:
                            high_risk = (batch_df['Predicted_Churn'] == 'Yes').sum()
                            st.metric("High Risk Customers", high_risk)

                        with col3:
                            low_risk = (batch_df['Predicted_Churn'] == 'No').sum()
                            st.metric("Low Risk Customers", low_risk)

                        with col4:
                            avg_risk = np.mean([p for p in probabilities if p is not None]) * 100
                            st.metric("Average Risk", f"{avg_risk:.1f}%")

                        # Risk distribution
                        st.subheader("Risk Distribution")

                        col1, col2 = st.columns(2)

                        with col1:
                            risk_counts = batch_df['Risk_Category'].value_counts()
                            if len(risk_counts) > 0:
                                fig = px.pie(
                                    values=risk_counts.values,
                                    names=risk_counts.index,
                                    title="Customer Risk Distribution",
                                    color_discrete_map={
                                        'Low Risk': '#2ecc71',
                                        'Medium Risk': '#f39c12',
                                        'High Risk': '#e74c3c'
                                    }
                                )
                                st.plotly_chart(fig, use_container_width=True)

                        with col2:
                            valid_probs_df = batch_df[batch_df['Churn_Probability'].notna()]
                            if not valid_probs_df.empty:
                                fig = px.histogram(
                                    valid_probs_df,
                                    x='Churn_Probability',
                                    nbins=20,
                                    title='Churn Probability Distribution',
                                    labels={'Churn_Probability': 'Churn Probability', 'count': 'Number of Customers'}
                                )
                                st.plotly_chart(fig, use_container_width=True)

                        # Show detailed results
                        st.subheader("Detailed Results")
                        result_columns = ['Predicted_Churn', 'Churn_Probability', 'Risk_Category']
                        st.dataframe(batch_df[result_columns], use_container_width=True)

                        # Download results
                        csv = batch_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results",
                            data=csv,
                            file_name=f"churn_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )

        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")


def display_model_performance():
    """Display model performance metrics and visualizations"""
    st.header("📈 Model Performance")

    if not st.session_state.model_trained:
        st.info("👈 Please train a model first using the sidebar")
        return

    # Performance metrics
    st.subheader("Performance Metrics")

    metrics = st.session_state.metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    with col2:
        st.metric("Precision", f"{metrics['precision']:.2%}")
    with col3:
        st.metric("Recall", f"{metrics['recall']:.2%}")
    with col4:
        st.metric("F1 Score", f"{metrics['f1_score']:.2%}")

    # Visualizations
    st.subheader("Model Evaluation")

    test_results = st.session_state.test_results

    col1, col2 = st.columns(2)

    with col1:
        # Confusion Matrix
        cm = confusion_matrix(test_results['y_test'], test_results['y_pred'])
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['No Churn', 'Churn'],
            y=['No Churn', 'Churn'],
            text=cm,
            texttemplate="%{text}",
            colorscale='Blues'
        ))
        fig.update_layout(
            title='Confusion Matrix',
            xaxis_title='Predicted',
            yaxis_title='Actual'
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # ROC Curve
        fpr, tpr, _ = roc_curve(test_results['y_test'], test_results['y_pred_proba'][:, 1])
        roc_auc = auc(fpr, tpr)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'ROC curve (AUC = {roc_auc:.2f})',
            line=dict(color='darkorange', width=2)
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random',
            line=dict(color='navy', width=2, dash='dash')
        ))
        fig.update_layout(
            title='ROC Curve',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate'
        )
        st.plotly_chart(fig, use_container_width=True)

    # Feature Importance (for Random Forest)
    if st.session_state.feature_importance:
        st.subheader("Feature Importance")

        # Get top 10 features
        top_features = dict(list(st.session_state.feature_importance.items())[:10])

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=list(top_features.values()),
            y=list(top_features.keys()),
            orientation='h',
            marker_color='lightblue'
        ))
        fig.update_layout(
            title='Top 10 Most Important Features',
            xaxis_title='Importance',
            yaxis_title='Features',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)


def main():
    """Main application function"""

    # Initialize session state
    initialize_session_state()

    # Title and description
    st.title("🔮 Customer Churn Prediction System")
    st.markdown("Predict customer churn using machine learning to improve retention strategies")
    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.header("🎛️ Model Configuration")

        # Model selection
        model_type = st.selectbox(
            "Select Model",
            ["Random Forest", "Logistic Regression"],
            help="Choose the machine learning algorithm"
        )

        # Test size
        test_size = st.slider(
            "Test Set Size (%)",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            help="Percentage of data to use for testing"
        ) / 100

        # Train button
        if st.button("🚀 Train Model", type="primary", use_container_width=True):
            train_model(model_type, test_size)

        # Model info
        if st.session_state.model_trained:
            st.markdown("---")
            st.success("✅ Model is trained and ready!")

            # Save model option
            if st.button("💾 Save Model", use_container_width=True):
                try:
                    # Create models directory if it doesn't exist
                    os.makedirs('models', exist_ok=True)

                    # Save model and preprocessing objects
                    joblib.dump(st.session_state.model, 'models/churn_model.pkl')
                    joblib.dump(st.session_state.scaler, 'models/scaler.pkl')
                    joblib.dump(st.session_state.label_encoders, 'models/label_encoders.pkl')
                    joblib.dump(st.session_state.feature_columns, 'models/feature_columns.pkl')

                    st.success("Model saved successfully!")
                except Exception as e:
                    st.error(f"Error saving model: {str(e)}")

        st.markdown("---")

        # Load model option
        st.subheader("Load Existing Model")
        if st.button("📂 Load Model", use_container_width=True):
            try:
                if os.path.exists('models/churn_model.pkl'):
                    st.session_state.model = joblib.load('models/churn_model.pkl')
                    st.session_state.scaler = joblib.load('models/scaler.pkl')
                    st.session_state.label_encoders = joblib.load('models/label_encoders.pkl')
                    st.session_state.feature_columns = joblib.load('models/feature_columns.pkl')
                    st.session_state.model_trained = True
                    st.success("Model loaded successfully!")
                else:
                    st.error("No saved model found. Please train a model first.")
            except Exception as e:
                st.error(f"Error loading model: {str(e)}")

    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Data Overview",
        "🎯 Single Prediction",
        "📋 Batch Prediction",
        "📈 Model Performance"
    ])

    with tab1:
        display_data_overview()

    with tab2:
        predict_new_customer()

    with tab3:
        batch_prediction()

    with tab4:
        display_model_performance()

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center'>
            <p>Built with ❤️ using Streamlit | Customer Churn Prediction System</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# Run the application
if __name__ == "__main__":
    main()