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
def load_data(dataset_type="train"):
    filename = 'train_ready.csv' if dataset_type == "train" else 'test_ready.csv'
    return pd.read_csv(os.path.join(BASE_DIR, 'data', 'processed', filename))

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

SENSOR_NAMES = {
    's1': 'Fan Inlet Temp (T2)',
    's2': 'LPC Outlet Temp (T24)',
    's3': 'HPC Outlet Temp (T30)',
    's4': 'LPT Outlet Temp (T50)',
    's5': 'Fan Inlet Pressure (P2)',
    's6': 'Bypass-Duct Pressure (P15)',
    's7': 'HPC Outlet Pressure (P30)',
    's8': 'Physical Fan Speed (Nf)',
    's9': 'Physical Core Speed (Nc)',
    's10': 'Engine Pressure Ratio (EPR)',
    's11': 'HPC Static Pressure (Ps30)',
    's12': 'Fuel Flow Ratio (phi)',
    's13': 'Corrected Fan Speed (NRf)',
    's14': 'Corrected Core Speed (NRc)',
    's15': 'Bypass Ratio (BPR)',
    's16': 'Burner Fuel-Air Ratio (farB)',
    's17': 'Bleed Enthalpy (htBleed)',
    's18': 'Demanded Fan Speed',
    's19': 'Demanded Corr. Fan Speed',
    's20': 'HPT Coolant Bleed (W31)',
    's21': 'LPT Coolant Bleed (W32)',
    'op1': 'Operational Setting 1',
    'op2': 'Operational Setting 2',
    'op3': 'Operational Setting 3'
}

def format_feature_name(feature_str):
    parts = feature_str.split('_')
    if len(parts) == 2:
        sensor, stat = parts[0], parts[1]
        base_name = SENSOR_NAMES.get(sensor, sensor)
        stat_name = stat.title()
        return f"{base_name} [{stat_name}]"
    return feature_str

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
    shap_df['Feature_Formatted'] = shap_df['Feature'].apply(format_feature_name)
    
    # Plotting
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_alpha(0.0) # Transparent background for dark mode support
    ax.set_facecolor("none")
    
    colors = ['#ff4b4b' if x < 0 else '#00cc96' for x in shap_df['Contribution']]
    ax.barh(shap_df['Feature_Formatted'][::-1], shap_df['Contribution'][::-1], color=colors[::-1])
    ax.set_title("Top Factors Driving Current Health Status", color="white", pad=15)
    ax.set_xlabel("Impact on Remaining Cycles (Negative = Degrading)", color="white")
    ax.tick_params(colors='white')
    
    for spine in ax.spines.values():
        spine.set_edgecolor('#555555')
        
    return fig
