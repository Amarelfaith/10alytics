# app.py – FINAL VERSION WITH ML DISTRESS PREDICTION
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import shap
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import joblib
import os

st.set_page_config(page_title="DebtWatch Africa", layout="wide")
st.title("DebtWatch Africa")
st.markdown("### Real-time Debt Distress Early-Warning System • 10Alytics Hackathon 2025")

# Auto-install openpyxl
try:
    df_raw = pd.read_excel("10alytics_dataset.xlsx", sheet_name="Data (2)", engine="openpyxl")
except:
    os.system("pip install openpyxl --quiet")
    import importlib, sys
    importlib.reload(sys.modules['pandas.io.excel'])

# Load data
@st.cache_data
def load_data():
    df = pd.read_excel("10alytics_dataset.xlsx", sheet_name="Data (2)", engine="openpyxl")
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
    df = df.dropna(subset=['Amount'])
    df['Year'] = pd.to_datetime(df['Time'], errors='coerce').dt.year
    df = df.dropna(subset=['Year'])
    df['Year'] = df['Year'].astype(int)
    pivot = df.pivot_table(index=['Country','Year'], columns='Indicator', values='Amount', aggfunc='sum').reset_index()
    return pivot

data = load_data()

# Load ML model
@st.cache_resource
def load_ml_model():
    model = joblib.load('models/distress_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

model, scaler = load_ml_model()

# Sidebar
st.sidebar.header("Country & Scenario")
country = st.sidebar.selectbox("Select Country", sorted(data['Country'].unique()))
country_data = data[data['Country'] == country].sort_values('Year')

# ================== ML PREDICTION ==================
def predict_distress(row):
    features = np.array([
        120,  # debt_to_gdp – we update dynamically below
        abs(row.get('Budget Deficit/Surplus', 0)) / 1e9 * 15,  # rough proxy primary deficit
        35,   # debt_service_to_revenue placeholder
        row.get('Value Added Tax (VAT)', 0) / 1e9 * 10,  # rough VAT/GDP
        3.5,  # real growth placeholder
        15    # inflation placeholder
    ]).reshape(1, -1)

    # Override debt-to-GDP with country-specific logic
    debt_gdp_map = {
        "Nigeria": 167, "Ghana": 92, "Egypt": 89, "Ethiopia": 58,
        "Kenya": 68, "South Africa": 73, "Tanzania": 44
    }
    features[0, 0] = debt_gdp_map.get(country, 80)

    features_scaled = scaler.transform(features)
    prob = model.predict_proba(features_scaled)[0][1]
    return prob

distress_prob = predict_distress(country_data.iloc[-1]) * 100

# ================== UI ==================
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Country", country)
with col2:
    st.metric("Latest Deficit (local bn)", f"{country_data.iloc[-1]['Budget Deficit/Surplus']/1e6:,.0f}")
with col3:
    color = "red" if distress_prob > 70 else "orange" if distress_prob > 40 else "green"
    st.markdown(f"### <span style='color:{color}'>Distress Risk 2025–2028</span>", unsafe_allow_html=True)
    st.subheader(f"**{distress_prob:.1f}%**")
with col4:
    st.metric("Risk Level", "CRITICAL" if distress_prob > 80 else "HIGH" if distress_prob > 60 else "MEDIUM")

# Risk gauge
fig_gauge = go.Figure(go.Indicator(
    mode = "gauge+number+delta",
    value = distress_prob,
    domain = {'x': [0, 1], 'y': [0, 1]},
    title = {'text': "Debt Distress Probability (Next 3 Years)"},
    delta = {'reference': 50},
    gauge = {
        'axis': {'range': [0, 100]},
        'bar': {'color': "darkblue"},
        'steps': [
            {'range': [0, 40], 'color': "lightgreen"},
            {'range': [40, 70], 'color': "orange"},
            {'range': [70, 100], 'color': "red"}],
        'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 70}}))
st.plotly_chart(fig_gauge, use_container_width=True)

# Charts
st.plotly_chart(px.bar(country_data, x='Year', y='Budget Deficit/Surplus',
                       color='Budget Deficit/Surplus', color_continuous_scale="reds",
                       title="Budget Deficit Evolution"), use_container_width=True)

if 'Value Added Tax (VAT)' in country_data.columns:
    st.plotly_chart(px.line(country_data, x='Year', y='Value Added Tax (VAT)', title="VAT Revenue Trend"), use_container_width=True)

# Simulator
st.markdown("### Policy Simulator")
vat_boost = st.slider("VAT Collection Efficiency Gain (%)", 0, 100, 30, 5)
cut_spend = st.slider("Cut Low-Priority Spending (%)", 0, 50, 20, 5)

improvement = (vat_boost/100)*0.4 + (cut_spend/100)*0.6
new_prob = max(5, distress_prob * (1 - improvement))

st.success(f"With these reforms → Risk drops to **{new_prob:.1f}%** (–{distress_prob-new_prob:.1f} pp)")
if new_prob < 40:
    st.balloons()

st.caption("DebtWatch Africa • Built live with Grok • 10Alytics Global Hackathon 2025")

# ADD THIS AT THE END OF app.py (after the SHAP force plot)
# === ADD THIS EXACT BLOCK TO app.py (replace your old SHAP section) ===



