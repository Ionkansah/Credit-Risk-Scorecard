"""Reproduce every number in the app, README and case study.

Run from the repository root:  python scripts/train_and_evaluate.py
Writes the files in reports/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import scorecard as sc  # noqa: E402

loans = sc.add_features(sc.load_data())
dev, test = sc.split_by_time(loans)
card = sc.fit_scorecard(dev)
s_dev, s_test = card.score(dev), card.score(test)
bad = test["defaulted"]


def summary(risk):
    lo, hi = sc.auc_range(bad, risk)
    auc = roc_auc_score(bad, risk)
    return {"auc": round(auc, 3), "auc_95_range": [round(lo, 3), round(hi, 3)],
            "gini": round(2 * auc - 1, 3), "ks": round(sc.ks(bad, risk), 3)}


# A flexible machine learning model on the same inputs, as a yardstick.
def matrix(df):
    X = df[sc.NUMERIC].astype(float).copy()
    for c in sc.CATEGORICAL:
        X[c] = pd.Categorical(df[c], categories=sorted(loans[c].unique())).codes
    return X


boost = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                                       l2_regularization=5, random_state=0).fit(matrix(dev), dev["defaulted"])
grade = test["lender_grade"].astype("category").cat.codes

el, loss = card.expected_loss(s_test, test["funded_amnt"]).sum(), sc.actual_loss(test).sum()
lost = test[bad == 1]
owed = (lost["funded_amnt"] - lost["total_rec_prncp"]).sum()
report = {
    "development": {"issued": "2010 to 2012", "loans": len(dev), "default_rate": round(dev["defaulted"].mean(), 4)},
    "test": {"issued": "2013", "loans": len(test), "default_rate": round(bad.mean(), 4),
             "predicted_default_rate": round(float(card.pd_from_score(s_test).mean()), 4),
             "lent": round(float(test["funded_amnt"].sum())),
             "expected_loss": round(float(el)), "actual_loss": round(float(loss)),
             "expected_vs_actual": round(float(el / loss - 1), 3)},
    "assumptions_from_development": {"ead_share_of_loan": round(card.ead_factor, 3), "lgd": round(card.lgd, 3)},
    "what_happened_in_test": {"ead_share_of_loan": round(float(owed / lost["funded_amnt"].sum()), 3),
                              "lgd": round(float(1 - (lost["recoveries"] - lost["collection_recovery_fee"]).sum() / owed), 3)},
    "score_shift_psi": round(sc.psi(s_dev, s_test), 3),
    "on_test_loans": {"scorecard": summary(-s_test),
                      "gradient_boosting_same_inputs": summary(boost.predict_proba(matrix(test))[:, 1]),
                      "lenders_own_grade": summary(grade)},
    "on_development_loans": {"scorecard_auc": round(roc_auc_score(dev["defaulted"], -s_dev), 3)},
}
out = ROOT / "reports"
out.mkdir(exist_ok=True)
(out / "metrics.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))

rows = [{"input": sc.LABELS[c], "answer": b, "loans": int(card.woe[c].loc[b, "loans"]),
         "default_rate": round(card.woe[c].loc[b, "default_rate"], 4), "woe": round(card.woe[c].loc[b, "woe"], 3),
         "points": card.points[c][b]} for c in card.iv.index for b in sc.bin_order(card, c)]
pd.DataFrame(rows).to_csv(out / "points_table.csv", index=False)
sc.band_table(test, s_test).round(4).to_csv(out / "score_bands_test.csv", index=False)
sc.cutoff_table(card, test, s_test).round(4).to_csv(out / "cutoffs_test.csv", index=False)
