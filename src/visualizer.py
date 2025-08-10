"""Visualization utilities"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc
import streamlit as st


class Visualizer:
    """Handle all visualization operations"""

    @staticmethod
    def plot_feature_importance(feature_importance: dict, top_n: int = 10):
        """Plot feature importance"""
        # Get top N features
        top_features = dict(list(feature_importance.items())[:top_n])

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=list(top_features.values()),
            y=list(top_features.keys()),
            orientation='h',
            marker_color='lightblue'
        ))
        fig.update_layout(
            title=f'Top {top_n} Feature Importances',
            xaxis_title='Importance',
            yaxis_title='Features',
            height=400,
            showlegend=False
        )
        return fig

    @staticmethod
    def plot_confusion_matrix(y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)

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
            yaxis_title='Actual',
            height=400
        )
        return fig

    @staticmethod
    def plot_roc_curve(y_true, y_pred_proba):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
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
            yaxis_title='True Positive Rate',
            height=400,
            showlegend=True
        )
        return fig

    @staticmethod
    def plot_prediction_probability(probability):
        """Plot prediction probability as a gauge chart"""
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=probability[1] * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Churn Probability (%)"},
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
        fig.update_layout(height=300)
        return fig

    @staticmethod
    def plot_data_distribution(df, column, target_column='Churn'):
        """Plot distribution of a column by target"""
        if df[column].dtype in ['int64', 'float64']:
            fig = px.histogram(df, x=column, color=target_column,
                               title=f'Distribution of {column} by Churn Status',
                               marginal='box')
        else:
            # For categorical columns
            churn_counts = df.groupby([column, target_column]).size().reset_index(name='count')
            fig = px.bar(churn_counts, x=column, y='count', color=target_column,
                         title=f'Distribution of {column} by Churn Status')

        return fig