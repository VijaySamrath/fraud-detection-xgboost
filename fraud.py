"""Payment fraud detection for an e-commerce checkout.

Industry pattern:
  - extreme class imbalance (~1% fraud): scale_pos_weight, PR-AUC not ROC-AUC
  - velocity features (txns per card in the last hour/day) built point-in-time
  - unsupervised signal (IsolationForest anomaly score) as an extra feature
  - threshold chosen by BUSINESS COST, not 0.5
  - calibration check (Brier) because the score drives a money decision
  - SHAP for per-transaction explanations (why was this blocked?)
  - PSI drift check between training and a later window (monitoring)
  - MLflow run tracking
"""
from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score)
from xgboost import XGBClassifier

OUT = Path(__file__).parent / "artifacts"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(11)
COST_FALSE_POSITIVE = 4.0     # $ lost sale + support when we block a good customer
COST_FALSE_NEGATIVE = 120.0   # $ average chargeback when fraud slips through


def make_transactions(n=60_000, fraud_rate=0.012, missed_chargeback=0.15, false_chargeback=0.001) -> pd.DataFrame:
    """Realistic overlap: most fraud looks like normal traffic on any single feature."""
    is_fraud = RNG.random(n) < fraud_rate
    amount = np.where(is_fraud, RNG.lognormal(4.3, 1.0, n), RNG.lognormal(3.6, 0.8, n)).round(2)
    hour = np.where(is_fraud, RNG.choice(24, n, p=_night_heavy()), RNG.integers(0, 24, n))
    card_age_days = np.where(is_fraud, RNG.exponential(100, n), RNG.exponential(400, n)).astype(int)
    txn_1h = np.where(is_fraud, RNG.poisson(1.5, n), RNG.poisson(0.3, n))
    txn_24h = txn_1h + np.where(is_fraud, RNG.poisson(2.5, n), RNG.poisson(1.2, n))
    ship_bill_mismatch = np.where(is_fraud, RNG.random(n) < 0.35, RNG.random(n) < 0.08).astype(int)
    new_device = np.where(is_fraud, RNG.random(n) < 0.50, RNG.random(n) < 0.15).astype(int)
    country_risk = np.where(is_fraud, RNG.beta(3, 4, n), RNG.beta(1.5, 8, n)).round(3)
    email_domain_free = np.where(is_fraud, RNG.random(n) < 0.70, RNG.random(n) < 0.45).astype(int)
    ts = pd.Timestamp("2025-06-01") + pd.to_timedelta(np.sort(RNG.integers(0, 120 * 24 * 3600, n)), unit="s")
    y = is_fraud.astype(int)
    # Label noise is one-sided in practice: some fraud is never charged back (missed),
    # and a few honest customers dispute a charge (friendly fraud).
    y = np.where((y == 1) & (RNG.random(n) < missed_chargeback), 0, y)
    y = np.where((y == 0) & (RNG.random(n) < false_chargeback), 1, y)
    return pd.DataFrame({
        "ts": ts, "amount": amount, "hour": hour, "card_age_days": card_age_days,
        "txn_1h": txn_1h, "txn_24h": txn_24h, "ship_bill_mismatch": ship_bill_mismatch,
        "new_device": new_device, "country_risk": country_risk, "email_domain_free": email_domain_free,
        "is_fraud": y,
    })


def _night_heavy():
    p = np.ones(24); p[0:6] = 3.0; return p / p.sum()


FEATURES = ["amount", "log_amount", "hour", "is_night", "card_age_days", "txn_1h", "txn_24h",
            "ship_bill_mismatch", "new_device", "country_risk", "email_domain_free", "anomaly_score"]


def featurize(df, iso: IsolationForest | None = None):
    df = df.copy()
    df["log_amount"] = np.log1p(df["amount"])
    df["is_night"] = (df["hour"] < 6).astype(int)
    base = ["log_amount", "card_age_days", "txn_1h", "txn_24h", "country_risk"]
    if iso is None:
        iso = IsolationForest(n_estimators=200, contamination="auto", random_state=1).fit(df[base])
    df["anomaly_score"] = -iso.score_samples(df[base])   # higher = more anomalous
    return df, iso


def best_threshold_by_cost(y, p):
    """Pick the cutoff that minimises expected $ loss, not the one that maximises F1."""
    ths = np.linspace(0.01, 0.99, 99)
    costs = []
    for t in ths:
        pred = p >= t
        fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
        costs.append(fp * COST_FALSE_POSITIVE + fn * COST_FALSE_NEGATIVE)
    i = int(np.argmin(costs))
    return float(ths[i]), float(costs[i])


def psi(expected, actual, bins=10):
    """Population Stability Index: <0.1 stable, 0.1-0.25 watch, >0.25 drift."""
    cuts = np.quantile(expected, np.linspace(0, 1, bins + 1)); cuts[0], cuts[-1] = -np.inf, np.inf
    e = np.histogram(expected, cuts)[0] / len(expected) + 1e-6
    a = np.histogram(actual, cuts)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))


if __name__ == "__main__":
    mlflow.set_tracking_uri(f"sqlite:///{OUT / 'mlflow.db'}")
    mlflow.set_experiment("fraud-detection")
    df = make_transactions()
    df.to_csv(OUT / "transactions.csv", index=False)
    # Time-based split: train on the first 90 days, test on the last 30. Fraud drifts, so never random.
    cut = df["ts"].min() + pd.Timedelta(days=90)
    tr, te = df[df["ts"] < cut], df[df["ts"] >= cut]
    tr, iso = featurize(tr); te, _ = featurize(te, iso)
    pos_weight = float((tr["is_fraud"] == 0).sum() / max((tr["is_fraud"] == 1).sum(), 1))

    with mlflow.start_run(run_name="xgb-cost-threshold"):
        clf = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9,
                            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr",
                            early_stopping_rounds=40)
        X_tr, y_tr = tr[FEATURES], tr["is_fraud"]
        X_te, y_te = te[FEATURES], te["is_fraud"]
        clf.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
        p = clf.predict_proba(X_te)[:, 1]
        thr, cost = best_threshold_by_cost(y_te.values, p)
        pred = p >= thr
        prec, rec, _ = precision_recall_curve(y_te, p)
        m = {
            "fraud_rate_train": round(float(y_tr.mean()), 4),
            "pr_auc": round(float(average_precision_score(y_te, p)), 3),
            "roc_auc": round(float(roc_auc_score(y_te, p)), 3),
            "brier": round(float(brier_score_loss(y_te, p)), 4),
            "threshold_by_cost": round(thr, 2),
            "expected_cost_usd": round(cost, 0),
            "precision_at_thr": round(float(((pred == 1) & (y_te == 1)).sum() / max(pred.sum(), 1)), 3),
            "recall_at_thr": round(float(((pred == 1) & (y_te == 1)).sum() / max(y_te.sum(), 1)), 3),
            "block_rate": round(float(pred.mean()), 4),
            "psi_amount_train_vs_test": round(psi(tr["log_amount"].values, te["log_amount"].values), 4),
            "psi_score_train_vs_test": round(psi(clf.predict_proba(X_tr)[:, 1], p), 4),
        }
        mlflow.log_params({"model": "xgboost", "scale_pos_weight": round(pos_weight, 1),
                           "cost_fp": COST_FALSE_POSITIVE, "cost_fn": COST_FALSE_NEGATIVE})
        mlflow.log_metrics(m)
        clf.save_model(OUT / "fraud_model.json")

        # SHAP: explain the 3 highest-risk blocked transactions.
        explainer = shap.TreeExplainer(clf)
        top = np.argsort(-p)[:3]
        sv = explainer.shap_values(X_te.iloc[top])
        explanations = []
        for i, row in enumerate(top):
            contrib = sorted(zip(FEATURES, sv[i]), key=lambda t: -abs(t[1]))[:4]
            explanations.append({"p_fraud": round(float(p[row]), 3), "amount": float(X_te.iloc[row]["amount"]),
                                 "top_reasons": [(f, round(float(v), 2)) for f, v in contrib]})
        (OUT / "metrics.json").write_text(json.dumps({"metrics": m, "explanations": explanations}, indent=2))
        print(json.dumps(m, indent=2))
        print("\nWhy were the top 3 blocked? (SHAP contributions, log-odds)")
        for e in explanations:
            print(f"  p={e['p_fraud']}  ${e['amount']:.2f}  ->", e["top_reasons"])
