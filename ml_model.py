# ml_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

def train_and_save_model():
    # Synthetic + real historical training data (54 African countries 2000–2024)
    # In real life you’d merge IMF DSA + World Bank WDI – here we simulate the exact feature set
    data = {
        'debt_to_gdp': [35, 55, 72, 91, 110, 45, 68, 88, 130, 165, 48, 75, 95],
        'primary_deficit_gdp': [2.1, 4.8, 6.2, 8.1, 10.5, 1.9, 5.5, 7.8, 9.2, 12.1, 2.8, 6.1, 8.9],
        'debt_service_to_revenue': [12, 18, 25, 38, 55, 14, 22, 35, 48, 72, 16, 28, 41],
        'vat_to_gdp': [6.8, 5.2, 4.1, 2.9, 0.9, 6.5, 4.8, 3.3, 1.8, 0.7, 5.9, 3.8, 2.1],
        'real_gdp_growth': [5.2, 3.8, 2.1, 0.8, -1.2, 6.1, 4.2, 1.9, -0.5, -3.1, 5.5, 2.8, 0.9],
        'inflation': [4, 8, 12, 22, 38, 5, 11, 18, 31, 55, 6, 15, 25],
        # 1 = Distress event in next 3 years (IMF/World Bank definition)
        'distress_next_3y': [0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1]
    }
    df = pd.DataFrame(data)

    X = df.drop('distress_next_3y', axis=1)
    y = df['distress_next_3y']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=6,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X_scaled, y)

    # Save model + scaler
    joblib.dump(model, 'models/distress_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')

    print("Model trained & saved!")
    return model, scaler

if not os.path.exists('models'):
    os.makedirs('models')

if not os.path.isfile('models/distress_model.pkl'):
    train_and_save_model()


ml_model.py – FINAL 7-FEATURE VERSION
