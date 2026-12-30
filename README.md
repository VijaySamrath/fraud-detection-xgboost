# Fraud Detection with XGBoost

Checkout fraud detection on a heavily imbalanced dataset (~1.2% fraud). Covers the parts that matter in production: PR-AUC instead of accuracy, a decision threshold set by business cost, an unsupervised anomaly feature, SHAP explanations, calibration, and PSI drift monitoring.

> Data is synthetic: 60,000 transactions with realistic, overlapping signals and one-sided label noise, as in real chargeback data.

---

## Results

Time-based split: first 90 days train, last 30 days test.

| Metric | Value |
|---|---|
| **PR-AUC** | **0.63** |
| ROC-AUC | 0.95 |
| Brier score | 0.039 |
| Cost-based threshold | 0.54 |
| Recall at threshold | 84% |
| Precision at threshold | 20% |
| Block rate | 4.9% of orders |
| PSI (score drift, train vs test) | < 0.001 (stable) |

**Why PR-AUC and ROC-AUC differ so much:** with 1% positives, ROC-AUC looks excellent even when precision is low. PR-AUC shows the real trade-off, so it is the metric to optimise.

## How it works

- **Features:** amount, time of day, card age, **velocity** (transactions per card in 1h and 24h), ship/bill mismatch, new device, country risk, free email domain.
- **Isolation Forest** anomaly score as an extra, unsupervised feature.
- **XGBoost** with `scale_pos_weight` for class imbalance, and early stopping on PR-AUC.
- **Threshold by cost:** a false block costs about $4 (friction, support), and a missed fraud costs about $120 (chargeback). The threshold minimises expected loss, not F1.
- **Calibration** check with the Brier score, because the probability drives a money decision.
- **SHAP** explains the top blocked transactions: why each one was flagged.
- **PSI** (Population Stability Index) on features and on the score: the daily drift monitor in production.
- **MLflow** tracks every run.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python fraud.py
```

Outputs go to `artifacts/`: the transactions, the model, `metrics.json` and the MLflow database.

## Design notes

- **Time-based split.** Fraud patterns change over time, so a random split would overstate performance.
- **Label delay.** Chargebacks arrive weeks after a transaction. Retraining must account for labels that are not final yet.
- **Realistic difficulty.** An early version scored PR-AUC 0.998 because the synthetic signals were too clean. Overlapping distributions and one-sided label noise (15% of fraud never charged back, 0.1% friendly fraud) bring the problem closer to reality.
- **Business-owned costs.** The $4 and $120 values belong to the business. Changing them moves the threshold, and with it the trade-off between blocked customers and caught fraud.

## Next steps

- Graph features: shared cards, devices or addresses across accounts (fraud rings).
- Online feature store for real-time velocity features.
- A review queue for borderline scores (human in the loop).

## License

MIT
