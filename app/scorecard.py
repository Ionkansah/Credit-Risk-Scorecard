"""A credit risk scorecard, from application data to expected loss.

The chain, in the order a lender uses it:
  1. Bin each input and turn every bin into a weight of evidence (WOE).
  2. Fit a logistic regression on the WOE values.
  3. Rescale the result into points that add up to a score.
  4. Turn the score back into a probability of default (PD).
  5. Expected loss = PD x exposure at default (EAD) x loss given default (LGD).

Built on loans issued 2010 to 2012. Checked on loans issued in 2013, which were
never used to build it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "loans_36m_2010_2013.parquet"

# Score scale: 600 points means 10 borrowers repay for each one who defaults.
# Every 40 points more doubles those odds.
BASE_SCORE, BASE_ODDS, POINTS_TO_DOUBLE = 600, 10, 40
FACTOR = POINTS_TO_DOUBLE / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)

MIN_BIN_SHARE = 0.05  # no bin smaller than 5% of the development loans
MIN_RATE_STEP = 0.008  # neighbouring bins must differ by at least 0.8 points in default rate

LABELS = {
    "annual_inc": "Annual income",
    "loan_to_income": "Loan as a share of income",
    "dti": "Monthly debt as a share of income",
    "revol_util": "Card balance as a share of limit",
    "inq_last_6mths": "Credit applications in last 6 months",
    "credit_age_years": "Length of credit history",
    "delinq_2yrs": "Late payments in last 2 years",
    "purpose_group": "Loan purpose",
    "home": "Home",
    "employment": "Time in job",
}
NUMERIC = ["annual_inc", "loan_to_income", "dti", "revol_util", "inq_last_6mths",
           "credit_age_years", "delinq_2yrs"]
CATEGORICAL = ["purpose_group", "home", "employment"]
FEATURES = NUMERIC + CATEGORICAL

PURPOSE_GROUPS = {
    "credit_card": "Pay off credit cards",
    "debt_consolidation": "Combine debts",
    "car": "Car or major purchase",
    "major_purchase": "Car or major purchase",
    "home_improvement": "Home, wedding or holiday",
    "house": "Home, wedding or holiday",
    "wedding": "Home, wedding or holiday",
    "vacation": "Home, wedding or holiday",
    "small_business": "Small business",
}
JOB_GROUPS = {"10+ years": "10 years or more", "Not given": "Not given"}


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


def bin_order(card: "Scorecard", col: str) -> list[str]:
    """Bins from low to high for numbers, safest first for categories."""
    if col in NUMERIC:
        names = bin_labels(col, card.edges[col])
        return names + [b for b in card.points[col] if b not in names]
    return sorted(card.points[col], key=lambda b: -card.points[col][b])


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["loan_to_income"] = out["loan_amnt"] / out["annual_inc"].clip(lower=1)
    out["purpose_group"] = out["purpose"].map(PURPOSE_GROUPS).fillna("Medical, moving or other")
    out["home"] = out["home_ownership"].map({"MORTGAGE": "Mortgage", "OWN": "Owns outright"}).fillna("Rents or other")
    out["employment"] = out["emp_length"].map(JOB_GROUPS).fillna("Under 10 years")
    return out


def split_by_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Develop on 2010 to 2012, test on 2013."""
    year = df["issue_month"].str[:4].astype(int)
    return df[year <= 2012].copy(), df[year == 2013].copy()


# ── 1. Bins and weight of evidence ────────────────────────────────────────────
ROUND_TO = {"annual_inc": 5_000, "loan_to_income": 0.05, "dti": 1, "revol_util": 0.05,
            "inq_last_6mths": 1, "credit_age_years": 1, "delinq_2yrs": 1}


def _round_edge(col: str, x: float) -> float:
    """Round to a number a person would choose, so the scorecard is easy to read."""
    step = ROUND_TO[col]
    return round(round(x / step) * step, 4)


def find_edges(col: str, x: pd.Series, bad: pd.Series, start_bins: int = 20) -> list[float]:
    """Start with many small bins, then merge neighbours until every bin holds at
    least 5% of loans and the default rate moves clearly in one direction."""
    x = x.astype(float)
    edges = sorted({_round_edge(col, q) for q in x.quantile(np.linspace(0, 1, start_bins + 1)[1:-1])})
    edges = [e for e in edges if x.min() < e <= x.max()]
    sign = np.sign(np.corrcoef(x.rank(), bad)[0, 1])
    while edges:
        b = np.searchsorted(edges, x, side="right")
        n = np.bincount(b, minlength=len(edges) + 1)
        r = np.bincount(b, weights=bad, minlength=len(edges) + 1) / np.maximum(n, 1)
        small = np.flatnonzero(n < MIN_BIN_SHARE * len(x))
        if len(small):
            i = small[np.argmin(n[small])]
            left_gap = abs(r[i] - r[i - 1]) if i > 0 else np.inf
            right_gap = abs(r[i + 1] - r[i]) if i < len(edges) else np.inf
            edges.pop(i - 1 if left_gap <= right_gap else i)
            continue
        step = sign * np.diff(r)
        if (step >= MIN_RATE_STEP).all():
            break
        edges.pop(int(np.argmin(step)))
    return edges


def _fmt(col: str, v: float) -> str:
    if col == "annual_inc":
        return f"${v:,.0f}"
    if col in ("loan_to_income", "revol_util"):
        return f"{v:.0%}"
    if col == "dti":
        return f"{v:g}%"
    return f"{v:g}"


def bin_labels(col: str, edges: list[float]) -> list[str]:
    if col in ("inq_last_6mths", "delinq_2yrs"):  # whole-number counts
        bounds = [0] + [int(np.ceil(e)) for e in edges]
        out = [f"{a}" if b - a == 1 else f"{a} to {b - 1}" for a, b in zip(bounds, bounds[1:])]
        return ["None" if s == "0" else s for s in out] + [f"{bounds[-1]} or more"]
    f = [_fmt(col, e) for e in edges]
    unit = " years" if col == "credit_age_years" else ""
    return ([f"Under {f[0]}{unit}"] + [f"{a} to {b}{unit}" for a, b in zip(f, f[1:])]
            + [f"{f[-1]}{unit} or more"])


def assign_bins(df: pd.DataFrame, edges: dict[str, list[float]]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in NUMERIC:
        labels = np.array(bin_labels(c, edges[c]), dtype=object)
        idx = np.searchsorted(edges[c], df[c].astype(float).fillna(np.inf), side="right")
        out[c] = np.where(df[c].isna(), "Missing", labels[idx])
    for c in CATEGORICAL:
        out[c] = df[c]
    return out


def woe_table(bins: pd.Series, bad: pd.Series) -> pd.DataFrame:
    """WOE = ln(share of all good loans in this bin / share of all bad loans in it).
    Above zero means safer than average, below zero means riskier."""
    t = pd.DataFrame({"bin": bins, "bad": bad}).groupby("bin")["bad"].agg(["size", "sum"])
    t.columns = ["loans", "defaults"]
    good = t["loans"] - t["defaults"]
    t["default_rate"] = t["defaults"] / t["loans"]
    t["woe"] = np.log(((good + 0.5) / good.sum()) / ((t["defaults"] + 0.5) / t["defaults"].sum()))
    if "Missing" in t.index and t.loc["Missing", "loans"] < 0.01 * t["loans"].sum():
        t.loc["Missing", "woe"] = 0.0  # too few loans to judge, so score them as average
    t["iv"] = (good / good.sum() - t["defaults"] / t["defaults"].sum()) * t["woe"]
    return t


# ── 2 and 3. Model and points ─────────────────────────────────────────────────
@dataclass
class Scorecard:
    edges: dict[str, list[float]]
    woe: dict[str, pd.DataFrame]
    coef: dict[str, float]
    intercept: float
    points: dict[str, dict[str, int]]
    ead_factor: float  # share of the loan still owed at default
    lgd: float         # share of that balance never recovered
    base_rate: float
    iv: pd.Series = field(repr=False, default=None)

    def bins(self, df: pd.DataFrame) -> pd.DataFrame:
        return assign_bins(df, self.edges)

    def score(self, df: pd.DataFrame) -> pd.Series:
        b = self.bins(df)
        return sum(b[c].map(self.points[c]).fillna(min(self.points[c].values())) for c in FEATURES).astype(int)

    @staticmethod
    def pd_from_score(score):
        """The score is log-odds in disguise, so this just undoes the scaling."""
        return 1 / (1 + np.exp((np.asarray(score, dtype=float) - OFFSET) / FACTOR))

    def expected_loss(self, score, loan_amount):
        return self.pd_from_score(score) * self.ead_factor * np.asarray(loan_amount, dtype=float) * self.lgd


def fit_scorecard(dev: pd.DataFrame) -> Scorecard:
    bad = dev["defaulted"].astype(int)
    edges = {c: find_edges(c, dev.loc[dev[c].notna(), c], bad[dev[c].notna()]) for c in NUMERIC}
    b = assign_bins(dev, edges)
    woe = {c: woe_table(b[c], bad) for c in FEATURES}
    X = pd.DataFrame({c: b[c].map(woe[c]["woe"]) for c in FEATURES}).astype(float)
    model = LogisticRegression(C=1e6, max_iter=1000).fit(X, bad)
    coef = dict(zip(FEATURES, model.coef_[0]))
    if max(coef.values()) >= 0:
        raise ValueError(f"A weight has the wrong sign, so an input is redundant: {coef}")
    share = OFFSET / len(FEATURES) - FACTOR * model.intercept_[0] / len(FEATURES)
    points = {c: {k: int(round(share - FACTOR * coef[c] * w)) for k, w in woe[c]["woe"].items()} for c in FEATURES}

    lost = dev[bad == 1]
    owed = (lost["funded_amnt"] - lost["total_rec_prncp"]).sum()
    recovered = (lost["recoveries"] - lost["collection_recovery_fee"]).sum()
    return Scorecard(edges, woe, coef, float(model.intercept_[0]), points,
                     ead_factor=float(owed / lost["funded_amnt"].sum()),
                     lgd=float(1 - recovered / owed), base_rate=float(bad.mean()),
                     iv=pd.Series({c: woe[c]["iv"].sum() for c in FEATURES}).sort_values(ascending=False))


# ── 4 and 5. Checking it on later loans ───────────────────────────────────────
def actual_loss(df: pd.DataFrame) -> pd.Series:
    """Principal lost on each loan after recoveries. Zero for loans repaid in full."""
    loss = df["funded_amnt"] - df["total_rec_prncp"] - (df["recoveries"] - df["collection_recovery_fee"])
    return loss.where(df["defaulted"] == 1, 0.0)


def ks(bad, risk) -> float:
    fpr, tpr, _ = roc_curve(bad, risk)
    return float((tpr - fpr).max())


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population stability index: has the mix of scores shifted? Under 0.1 is stable."""
    cuts = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(cuts, expected, side="right"), minlength=len(cuts) + 1) / len(expected)
    a = np.bincount(np.searchsorted(cuts, actual, side="right"), minlength=len(cuts) + 1) / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def auc_range(bad, risk, resamples: int = 300, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    bad, risk = np.asarray(bad), np.asarray(risk)
    v = []
    for _ in range(resamples):
        i = rng.integers(0, len(bad), len(bad))
        v.append(roc_auc_score(bad[i], risk[i]))
    return tuple(np.percentile(v, [2.5, 97.5]))


def band_table(df: pd.DataFrame, score: pd.Series, bands: int = 10) -> pd.DataFrame:
    """Ten equal groups from riskiest to safest: predicted against actual."""
    t = pd.DataFrame({"score": score, "pd": Scorecard.pd_from_score(score), "bad": df["defaulted"],
                      "loss": actual_loss(df), "amount": df["funded_amnt"]})
    t["band"] = pd.qcut(t["score"].rank(method="first"), bands, labels=range(1, bands + 1)).astype(int)
    g = t.groupby("band")
    return pd.DataFrame({"lowest_score": g["score"].min(), "highest_score": g["score"].max(), "loans": g.size(),
                         "predicted_default_rate": g["pd"].mean(), "actual_default_rate": g["bad"].mean(),
                         "loss_share": g["loss"].sum() / t["loss"].sum()}).reset_index()


def cutoff_table(card: Scorecard, df: pd.DataFrame, score: pd.Series) -> pd.DataFrame:
    """What would have happened on the test loans at each minimum score."""
    loss = actual_loss(df)
    income = df["total_pymnt"] - df["collection_recovery_fee"] - df["funded_amnt"]
    rows = []
    for cut in range(int(np.floor(score.quantile(0.005) / 10) * 10), int(score.quantile(0.9)) + 1, 5):
        k = score >= cut
        rows.append({"cutoff": cut, "approved": k.mean(), "default_rate": df.loc[k, "defaulted"].mean(),
                     "losses_avoided": 1 - loss[k].sum() / loss.sum(),
                     "lent": df.loc[k, "funded_amnt"].sum(), "expected_loss": card.expected_loss(score[k], df.loc[k, "funded_amnt"]).sum(),
                     "actual_loss": loss[k].sum(), "net_income": income[k].sum()})
    return pd.DataFrame(rows)
