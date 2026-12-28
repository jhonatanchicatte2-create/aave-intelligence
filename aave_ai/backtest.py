import math

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import brier_score_loss

from aave_ai.costs import cost_in_r
from aave_ai.forex_model import FEATURES, build_features


def walk_forward_diagnostic(
    raw, pair, horizon, confidence=0.66, cost_config=None,
    min_train=700, max_folds=12,
):
    """Expanding-window chronological diagnostic with purged training labels.

    Outcomes are measured after the requested number of hourly market candles.
    This is a directional forecast diagnostic, not a stop/target execution test.
    """
    d = build_features(raw)
    d["future_return"] = d.close.shift(-horizon) / d.close - 1
    d["label_end_time"] = d.time.shift(-horizon)
    vol = d.ret1.rolling(48).std()
    band = (vol * np.sqrt(horizon) * 0.35).clip(lower=0.00025, upper=0.02)
    d["target"] = np.where(
        d.future_return > band, 1,
        np.where(d.future_return < -band, 0, np.nan),
    )
    valid = d.dropna(
        subset=FEATURES + ["target", "label_end_time", "future_return", "atr"]
    ).reset_index(drop=True)
    if len(valid) < min_train + 10:
        raise ValueError(
            f"Histórico insuficiente para walk-forward: {len(valid)} amostras; "
            f"mínimo {min_train + 10}."
        )

    step = max(24, math.ceil((len(valid) - min_train) / max_folds))
    indexes = list(range(min_train, len(valid), step))[:max_folds]
    config = cost_config or {
        "spread_pips": 1.5, "slippage_pips_per_side": 0.2,
        "commission_pips": 0.0, "swap_pips_per_day": 0.0,
    }
    records = []

    for idx in indexes:
        test_row = valid.iloc[idx]
        train = valid.loc[valid.label_end_time < test_row.time]
        if len(train) < min_train or train.target.nunique() < 2:
            continue
        model = VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(
                    n_estimators=120, max_depth=7, min_samples_leaf=10,
                    class_weight="balanced_subsample", random_state=17, n_jobs=-1,
                )),
                ("et", ExtraTreesClassifier(
                    n_estimators=120, max_depth=8, min_samples_leaf=10,
                    class_weight="balanced", random_state=23, n_jobs=-1,
                )),
                ("hgb", HistGradientBoostingClassifier(
                    max_iter=100, max_leaf_nodes=15, l2_regularization=2,
                    learning_rate=0.06, random_state=31,
                )),
            ],
            voting="soft",
        )
        model.fit(train[FEATURES], train.target.astype(int))
        classes = list(model.classes_)
        prob_up = float(
            model.predict_proba(test_row[FEATURES].to_frame().T)[0, classes.index(1)]
        )
        direction = 1 if prob_up >= 0.5 else -1
        confidence_value = max(prob_up, 1 - prob_up)
        record = {
            "time": test_row.time,
            "prob_up": prob_up,
            "confidence": confidence_value,
            "actual_return": float(test_row.future_return),
            "taken": confidence_value >= confidence,
            "gross_R": None,
            "cost_R": None,
            "net_R": None,
        }
        if record["taken"]:
            risk_price = max(1.5 * float(test_row.atr), 1e-12)
            gross_R = direction * float(test_row.future_return) * float(test_row.close) / risk_price
            cost_R = cost_in_r(
                pair, risk_price, **config, holding_hours=float(horizon)
            )
            record["gross_R"] = gross_R
            record["cost_R"] = cost_R
            record["net_R"] = gross_R - cost_R
        records.append(record)

    if not records:
        raise ValueError("Nenhum fold válido após purge temporal.")
    frame = pd.DataFrame(records)
    traded = frame.loc[frame.taken].copy()
    brier = float(brier_score_loss(
        (frame.actual_return > 0).astype(int), frame.prob_up
    ))
    if traded.empty:
        return {
            "folds": len(frame), "trades": 0, "coverage": 0.0,
            "hit_rate": None, "avg_net_R": None, "total_net_R": 0.0,
            "profit_factor": None, "max_drawdown_R": 0.0,
            "brier": brier, "details": frame,
            "note": "Nenhuma previsão atingiu a confiança mínima.",
        }
    winners = traded.loc[traded.net_R > 0, "net_R"].sum()
    losers = abs(traded.loc[traded.net_R < 0, "net_R"].sum())
    equity = traded.net_R.cumsum()
    running_peak = equity.cummax().clip(lower=0.0)
    drawdown = equity - running_peak
    return {
        "folds": len(frame),
        "trades": len(traded),
        "coverage": float(len(traded) / len(frame)),
        "hit_rate": float((traded.net_R > 0).mean()),
        "avg_net_R": float(traded.net_R.mean()),
        "total_net_R": float(traded.net_R.sum()),
        "profit_factor": float(winners / losers) if losers > 0 else None,
        "max_drawdown_R": float(drawdown.min()),
        "brier": brier,
        "details": frame,
        "note": (
            "Diagnóstico direcional walk-forward: entrada teórica no candle de previsão "
            "e resultado após o horizonte; não simula gatilho, stop, alvos ou ordem intrabar."
        ),
    }
