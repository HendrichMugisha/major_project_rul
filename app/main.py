import streamlit as st
import components as comp

st.set_page_config(page_title="Turbofan RUL Predictor", page_icon="✈️", layout="wide")

def main():
    st.title("✈️ Turbofan Engine Diagnostic Hub")
    st.markdown("Predictive Maintenance via Multivariate Thermodynamic Time-Series Analysis")
    st.markdown("---")
    
    # Sidebar Dataset Selection First
    with st.sidebar:
        st.header("📂 Dataset Mode")
        dataset_mode = st.radio("Select Operating Mode:", ["Deployment (Test Set)", "Diagnostics (Train Set)"])
        is_train = (dataset_mode == "Diagnostics (Train Set)")
    
    try:
        model = comp.load_model()
        df = comp.load_data("train" if is_train else "test")
    except Exception as e:
        st.error(f"Error loading data or model: {e}\n\nHave you run Notebook 5 to generate test_ready.csv?")
        st.stop()
        
    engine_ids = df['engine_id'].unique()
    
    # Sidebar Engine Selection
    with st.sidebar:
        st.header("⚙️ Fleet Control")
        selected_engine = st.selectbox("Select Engine ID:", engine_ids)
        st.markdown("---")
        st.markdown("**Model Specifications:**")
        st.markdown("- **Algorithm**: XGBoost Regressor")
        st.markdown("- **Optimization**: Bayesian (Optuna)")
        st.markdown("- **Features**: Rolling Physics Engine")
        st.markdown("- **Explainability**: Native C++ SHAP")
        
    # Get Data for selected engine
    engine_data = comp.get_engine_data(df, selected_engine)
    current_cycle = engine_data['cycle'].iloc[-1]
    
    # Predict for last cycle
    drop_cols = ['engine_id', 'cycle', 'RUL', 'Piecewise_RUL']
    X_last = engine_data.iloc[[-1]][[col for col in engine_data.columns if col not in drop_cols]]
    current_pred = model.predict(X_last)[0]
    
    status_text = comp.get_health_status(current_pred)
    
    # Top KPI Metrics Row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Current Flight Cycle", value=int(current_cycle))
    with col2:
        st.metric(label="Predicted Remaining Useful Life (RUL)", value=f"{current_pred:.1f} Cycles")
    with col3:
        st.markdown(f"### {status_text}")
        
    st.markdown("---")
    
    # Main Dashboard Area
    col_chart, col_diag = st.columns([3, 2])
    
    with col_chart:
        st.subheader("📈 RUL Degradation Trajectory")
        st.markdown("Tracking the engine's health over its operational lifespan.")
        chart_df = comp.plot_rul_trajectory(engine_data, model)
        # Using native Streamlit line chart for a premium, interactive feel
        st.line_chart(chart_df)
        
    with col_diag:
        st.subheader("🔎 XAI Diagnostic Panel")
        st.markdown("Native SHAP feature importance for the **Current Cycle**.")
        diag_fig = comp.plot_local_shap(model, engine_data)
        st.pyplot(diag_fig)

if __name__ == "__main__":
    main()
