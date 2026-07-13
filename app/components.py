import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import matplotlib.pyplot as plt
import streamlit as st

import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@st.cache_resource
def load_model():
    return joblib.load(os.path.join(BASE_DIR, 'models', 'best_xgb_model.joblib'))

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE_DIR, 'data', 'processed', 'train_ready.csv'))

def get_engine_data(df, engine_id):
    return df[df['engine_id'] == engine_id].copy()

def plot_rul_trajectory(engine_data, model):
    # Prepare features
    drop_cols = ['engine_id', 'cycle', 'RUL', 'Piecewise_RUL']
    features = [col for col in engine_data.columns if col not in drop_cols]
    
    X = engine_data[features]
    preds = model.predict(X)
    
    # Create a DataFrame for charting
    chart_df = pd.DataFrame({
        'Cycle': engine_data['cycle'].values,
        'True RUL (Capped)': engine_data['Piecewise_RUL'].values,
        'Predicted RUL': preds
    }).set_index('Cycle')
    
    return chart_df

def get_health_status(predicted_rul):
    if predicted_rul > 50:
        return "🟢 Healthy"
    elif predicted_rul > 20:
        return "🟡 Monitoring Required"
    else:
        return "🔴 CRITICAL INTERVENTION"

def plot_local_shap(model, engine_data):
    # Take the very last row (most recent cycle)
    last_row = engine_data.iloc[[-1]]
    
    drop_cols = ['engine_id', 'cycle', 'RUL', 'Piecewise_RUL']
    features = [col for col in engine_data.columns if col not in drop_cols]
    X_last = last_row[features]
    
    # Native XGBoost SHAP
    booster = model.get_booster()
    dmatrix = xgb.DMatrix(X_last)
    contributions = booster.predict(dmatrix, pred_contribs=True)[0]
    
    feature_shap = contributions[:-1]
    
    # Map to df
    shap_df = pd.DataFrame({
        'Feature': features,
        'Contribution': feature_shap
    })
    
    shap_df['Abs_Contrib'] = shap_df['Contribution'].abs()
    shap_df = shap_df.sort_values(by='Abs_Contrib', ascending=False).head(10)
    
    # Plotting
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_alpha(0.0) # Transparent background for dark mode support
    ax.set_facecolor("none")
    
    colors = ['#ff4b4b' if x < 0 else '#00cc96' for x in shap_df['Contribution']]
    ax.barh(shap_df['Feature'][::-1], shap_df['Contribution'][::-1], color=colors[::-1])
    ax.set_title("Top Factors Driving Current Health Status", color="white", pad=15)
    ax.set_xlabel("Impact on Remaining Cycles (Negative = Degrading)", color="white")
    ax.tick_params(colors='white')
    
    for spine in ax.spines.values():
        spine.set_edgecolor('#555555')
        
    return fig
