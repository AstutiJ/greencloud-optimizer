import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os

MODEL_PATH  = 'models/isolation_forest.pkl'
SCALER_PATH = 'models/scaler.pkl'
FEATURES    = ['cpu_usage_pct', 'running_hours', 'cost_usd']


def train_model(df: pd.DataFrame) -> tuple:
    X = df[FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # contamination=0.15 → expect ~15% anomalous instances
    # This is conservative vs real cloud waste (often 30%) because
    # 'anomalous' ≠ 'wasteful' — we want precision over recall here
    model = IsolationForest(
        contamination=0.15,
        n_estimators=100,
        random_state=42
    )
    model.fit(X_scaled)

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    return model, scaler


def load_model() -> tuple:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not trained yet. Run train_model() first.")
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def predict_anomalies(df: pd.DataFrame, model, scaler) -> pd.DataFrame:
    df = df.copy()
    X = df[FEATURES].copy()
    X_scaled = scaler.transform(X)

    # -1 = anomaly, 1 = normal  (sklearn IsolationForest convention)
    df['is_anomaly']    = model.predict(X_scaled)
    df['anomaly_score'] = model.score_samples(X_scaled)

    # Normalise score to 0-100 for UI display (higher = more anomalous)
    scores = df['anomaly_score']
    df['anomaly_score_pct'] = (
        100 * (scores.max() - scores) / (scores.max() - scores.min())
    ).round(1)

    return df


def get_or_train(df: pd.DataFrame) -> tuple:
    """Load existing model or train a fresh one — called from main.py."""
    try:
        return load_model()
    except FileNotFoundError:
        return train_model(df)