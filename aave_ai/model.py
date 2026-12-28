import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from .features import build_features

HORIZONS = {"1 hora": 1, "24 horas": 24, "7 dias": 168, "30 dias": 720}

FEATURES = [
    "ret_1h","ret_3h","ret_6h","ret_12h","ret_24h","ret_72h","ret_168h",
    "sma_ratio_12","sma_ratio_24","sma_ratio_72","sma_ratio_168",
    "volatility_12","volatility_24","volatility_72","volatility_168",
    "rsi_14","macd","macd_signal","volume_change","volume_z_24",
    "btc_ret_24h","eth_ret_24h","hour","dayofweek"
]

def train_and_predict(raw, horizon_hours):
    d = build_features(raw)
    d["future_return"] = d["close"].shift(-horizon_hours) / d["close"] - 1
    # Classe neutra evita tratar variações minúsculas como sinal operacional.
    threshold = 0.005 if horizon_hours <= 24 else 0.015
    d["target"] = np.where(d["future_return"] > threshold, 1,
                    np.where(d["future_return"] < -threshold, 0, np.nan))
    valid = d.dropna(subset=FEATURES + ["target"]).copy()
    if len(valid) < 120 or valid["target"].nunique() < 2:
        raise ValueError("Amostra insuficiente para treinar este horizonte. Colete mais histórico.")
    X = valid[FEATURES]
    y = valid["target"].astype(int)
    split = int(len(valid) * 0.8)
    if split < 50 or len(valid) - split < 20:
        raise ValueError("Amostra insuficiente para validação temporal.")
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model = RandomForestClassifier(
        n_estimators=250, max_depth=5, min_samples_leaf=8,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    probs_test = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    preds_test = (probs_test >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, preds_test),
        "balanced_accuracy": balanced_accuracy_score(y_test, preds_test),
        "test_samples": int(len(y_test)),
        "baseline_accuracy": float(max(y_test.mean(), 1-y_test.mean()))
    }
    latest = d.dropna(subset=FEATURES).iloc[[-1]]
    p_up = float(model.predict_proba(latest[FEATURES])[0, list(model.classes_).index(1)])
    current_price = float(latest["close"].iloc[0])
    # Estimativa de cenário, não alvo garantido: mediana histórica do retorno futuro por classe.
    historical = valid
    up_returns = historical.loc[historical["target"] == 1, "future_return"]
    down_returns = historical.loc[historical["target"] == 0, "future_return"]
    up_med = float(up_returns.median()) if len(up_returns) else 0.0
    down_med = float(down_returns.median()) if len(down_returns) else 0.0
    expected = p_up * up_med + (1-p_up) * down_med
    return {
        "prob_up": p_up, "prob_down": 1-p_up, "price": current_price,
        "scenario_return": expected, "scenario_price": current_price*(1+expected),
        "metrics": metrics, "rows": len(valid),
        "feature_importance": pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False).head(8)
    }
