"""Credit Risk Scorecard (Streamlit).

Score a borrower, choose a cut-off, and see what it would have cost.
Run from the repository root:  streamlit run app/Credit_Scorecard.py
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import scorecard as sc

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/Ionkansah/Credit-Risk-Scorecard"
NOTEBOOK_URL = REPO_URL + "/blob/main/notebooks/Build%20a%20credit%20scorecard.ipynb"
SITE_URL = "https://ionkansah.github.io/"
GREEN, GOLD, RUST, GREY = "#2f6f62", "#d9a21b", "#b4552d", "#9aa8a1"

st.set_page_config(page_title="Credit Risk Scorecard", page_icon="💳", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.6rem; max-width: 1180px;}
      .hero {background: #0f2e2b; color: #f4f6f2; padding: 1.5rem 1.7rem; border-radius: 12px; margin-bottom: 1.2rem;}
      .hero h1 {color: #fff; font-size: 1.95rem; margin: 0 0 .35rem 0; padding: 0;}
      .hero p {margin: 0; color: #cfdad4; max-width: 62rem;}
      .hero a {color: #f2d98f;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Building the scorecard from 66,037 past loans...")
def build():
    loans = sc.add_features(sc.load_data())
    dev, test = sc.split_by_time(loans)
    card = sc.fit_scorecard(dev)
    dev_bins = card.bins(dev)
    average = {c: float(dev_bins[c].map(card.points[c]).mean()) for c in sc.FEATURES}
    s = card.score(test)
    return card, average, sc.band_table(test, s), sc.cutoff_table(card, test, s)


@st.cache_data
def metrics() -> dict:
    return json.loads((ROOT / "reports" / "metrics.json").read_text())


card, average, bands, cutoffs = build()
m = metrics()
t = m["test"]

with st.sidebar:
    st.markdown("### Isaac Opoku Nkansah")
    st.caption("Data scientist, with a degree in actuarial science")
    st.markdown(f"[My site]({SITE_URL}) | [LinkedIn](https://www.linkedin.com/in/isaac-opoku-nkansah-873611137) | [Email](mailto:isaac3g@outlook.com)")
    st.markdown(f"[Code for this app]({REPO_URL})")
    st.markdown(f"[Build it yourself, step by step]({NOTEBOOK_URL})")
    st.divider()
    st.caption("A demonstration on historic US loans. It is not a credit decision, a credit check or financial advice, "
               "and nothing you enter is stored by the app.")

st.markdown(
    f"""
    <div class="hero">
      <h1>Credit risk scorecard</h1>
      <p>How likely is a borrower not to repay, and what would that cost? This scorecard was built on loans issued from
      2010 to 2012 and checked on {t['loans']:,} loans issued in 2013. Every point can be explained to the customer.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted default rate, 2013", f"{t['predicted_default_rate']:.1%}")
c2.metric("Actual default rate, 2013", f"{t['default_rate']:.1%}")
c3.metric("Predicted loss, 2013", f"${t['expected_loss'] / 1e6:.0f}m")
c4.metric("Actual loss, 2013", f"${t['actual_loss'] / 1e6:.0f}m")

tab_one, tab_cut, tab_test, tab_card, tab_about = st.tabs(
    ["Score a borrower", "Choose a cut-off", "Does it work?", "The full scorecard", "Method and limits"]
)

# ── Score one borrower ────────────────────────────────────────────────────────
with tab_one:
    st.subheader("The application")
    a, b, c = st.columns(3)
    amount = a.number_input("Loan amount ($)", 1_000, 35_000, 9_000, 500)
    income = b.number_input("Annual income ($)", 5_000, 500_000, 52_000, 1_000)
    purpose = c.selectbox("What is the loan for?", list(card.points["purpose_group"]),
                          index=list(card.points["purpose_group"]).index("Pay off credit cards"))
    a, b, c = st.columns(3)
    dti = a.slider("Monthly debt payments as a share of income (%)", 0, 35, 14,
                   help="Before this loan, and not counting a mortgage.")
    util = b.slider("Share of card limits in use (%)", 0, 100, 35)
    inquiries = c.number_input("Credit applications in the last 6 months", 0, 8, 1)
    a, b, c = st.columns(3)
    age = a.number_input("Years since first credit account", 0, 60, 9)
    late = b.number_input("Late payments in the last 2 years (30 days or more)", 0, 10, 0)
    home = c.selectbox("Home", ["Rents or other", "Mortgage", "Owns outright"])
    a, _, _ = st.columns(3)
    job = a.selectbox("Time in job", ["Under 10 years", "10 years or more", "Not given"])

    row = pd.DataFrame([{"loan_amnt": amount, "annual_inc": income, "loan_to_income": amount / income, "dti": dti,
                         "revol_util": util / 100, "inq_last_6mths": inquiries, "credit_age_years": age,
                         "delinq_2yrs": late, "purpose_group": purpose, "home": home, "employment": job}])
    answers = card.bins(row).iloc[0]
    score = int(card.score(row).iloc[0])
    chance = float(card.pd_from_score(score))
    loss = float(card.expected_loss(score, amount))

    st.divider()
    left, right = st.columns([1, 1.7])
    with left:
        st.metric("Score", score)
        st.metric("Chance of not repaying", f"{chance:.1%}",
                  help=f"The average for loans in the development data was {card.base_rate:.1%}.")
        st.metric("Expected loss on this loan", f"${loss:,.0f}")
        st.caption(f"{chance:.1%} chance × {card.ead_factor:.0%} of the loan still owed × {card.lgd:.0%} never recovered × ${amount:,}. "
                   "It is an average over many similar loans. One loan either repays or costs far more.")
    with right:
        receipt = pd.DataFrame({"Input": [sc.LABELS[f] for f in sc.FEATURES], "Answer": [answers[f] for f in sc.FEATURES],
                                "Points": [card.points[f][answers[f]] for f in sc.FEATURES],
                                "Against average": [card.points[f][answers[f]] - average[f] for f in sc.FEATURES]})
        receipt = receipt.sort_values("Against average")
        fig = go.Figure(go.Bar(x=receipt["Against average"], y=receipt["Input"] + ": " + receipt["Answer"], orientation="h",
                               marker_color=[RUST if v < 0 else GREEN for v in receipt["Against average"]],
                               customdata=receipt["Points"], width=0.55,
                               text=[f"{v:+.0f}" for v in receipt["Against average"]], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}<br>%{customdata} points, %{x:+.0f} against the average borrower<extra></extra>"))
        lo, hi = min(receipt["Against average"].min(), 0), max(receipt["Against average"].max(), 0)
        pad = (hi - lo) * 0.25
        st.markdown("**What helped and what hurt, in points against the average borrower**")
        fig.update_layout(height=370, margin=dict(l=0, r=10, t=5, b=0), xaxis=dict(range=[lo - pad, hi + pad], zeroline=True, zerolinecolor="#56665f", showgrid=False, showticklabels=False),
                          yaxis=dict(title=""))
        st.plotly_chart(fig, width="stretch")
    worst = receipt[receipt["Against average"] <= -3].head(3)
    if len(worst):
        st.markdown("**Reasons a lender could give this customer:** "
                    + "; ".join(f"{r.Input.lower()} ({r.Answer})" for r in worst.itertuples()) + ".")
    with st.expander("See the sum"):
        st.dataframe(receipt[["Input", "Answer", "Points"]].sort_values("Points", ascending=False), hide_index=True, width="stretch")
        st.markdown(f"Add up the ten numbers and you get **{score}**. A score of {sc.BASE_SCORE} means {sc.BASE_ODDS} borrowers repay for "
                    f"every one who does not, and every {sc.POINTS_TO_DOUBLE} points more doubles that.")

# ── Cut-off ───────────────────────────────────────────────────────────────────
with tab_cut:
    st.subheader("Where would you draw the line?")
    st.markdown("Choose the lowest score you would lend to, then see what it would have meant for the loans issued in 2013.")
    options = cutoffs["cutoff"].astype(int).tolist()
    cut = st.select_slider("Lowest score approved", options, value=550 if 550 in options else options[len(options) // 3])
    r = cutoffs[cutoffs["cutoff"] == cut].iloc[0]
    whole = cutoffs.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Loans approved", f"{r['approved']:.0%}")
    k2.metric("Of those, not repaid", f"{r['default_rate']:.1%}")
    k3.metric("Losses avoided", f"{r['losses_avoided']:.0%}")
    k4.metric("Interest income after losses", f"${r['net_income'] / 1e6:.0f}m", f"{(r['net_income'] - whole['net_income']) / 1e6:.0f}m against approving all")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=(1 - cutoffs["approved"]) * 100, y=cutoffs["losses_avoided"] * 100, mode="lines", name="This scorecard",
                             line=dict(color=GREEN, width=2.5), customdata=cutoffs["cutoff"],
                             hovertemplate="Cut-off %{customdata}<br>Decline %{x:.0f}% of loans<br>Avoid %{y:.0f}% of losses<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Declining at random", line=dict(color=GREY, width=1.5, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[(1 - r["approved"]) * 100], y=[r["losses_avoided"] * 100], mode="markers", name="Your cut-off",
                             marker=dict(color=GOLD, size=13, line=dict(color="white", width=2)), hoverinfo="skip"))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=20, b=0), xaxis_title="Loans declined (%)", yaxis_title="Losses avoided (%)",
                      xaxis_range=[0, 100], yaxis_range=[0, 100], legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    st.info("Declining more people always avoids losses, but here it also gives up income: these borrowers were charged enough interest to "
            "cover the losses on average. A lender would weigh both, plus its running costs and the cost of its own funding, which are not in this data.")

# ── Test results ──────────────────────────────────────────────────────────────
with tab_test:
    st.subheader("Checked on loans it had never seen")
    st.markdown(f"All {t['loans']:,} loans issued in 2013 were scored, then sorted into ten equal groups from the lowest scores to the highest.")
    fig = go.Figure()
    x = [f"{r.lowest_score} to {r.highest_score}" for r in bands.itertuples()]
    fig.add_trace(go.Bar(x=x, y=bands["actual_default_rate"] * 100, name="Actually defaulted", marker_color=GREEN, width=0.5,
                         hovertemplate="Scores %{x}<br>Actual: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=bands["predicted_default_rate"] * 100, name="Predicted", mode="markers",
                             marker=dict(color=GOLD, size=12, line=dict(color="white", width=2)),
                             hovertemplate="Scores %{x}<br>Predicted: %{y:.1f}%<extra></extra>"))
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=20, b=0), xaxis=dict(title="Score", type="category"), yaxis_title="Did not repay (%)",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    st.markdown("**The size of the risk is right. The ranking of individuals is modest.**")
    o = m["on_test_loans"]
    st.dataframe(pd.DataFrame([
        {"Model": "This scorecard", "AUC": o["scorecard"]["auc"], "95% range": "{} to {}".format(*o["scorecard"]["auc_95_range"]), "Gini": o["scorecard"]["gini"], "KS": o["scorecard"]["ks"]},
        {"Model": "Gradient boosting, same ten inputs", "AUC": o["gradient_boosting_same_inputs"]["auc"], "95% range": "{} to {}".format(*o["gradient_boosting_same_inputs"]["auc_95_range"]), "Gini": o["gradient_boosting_same_inputs"]["gini"], "KS": o["gradient_boosting_same_inputs"]["ks"]},
        {"Model": "LendingClub's own grade", "AUC": o["lenders_own_grade"]["auc"], "95% range": "{} to {}".format(*o["lenders_own_grade"]["auc_95_range"]), "Gini": o["lenders_own_grade"]["gini"], "KS": o["lenders_own_grade"]["ks"]},
    ]), hide_index=True, width="stretch")
    st.markdown(
        "AUC is the chance that a borrower who repaid scored higher than one who did not: 0.5 is a coin toss and 1.0 is perfect. "
        "A flexible machine learning model did no better than the points table on the same inputs, so the version people can read wins. "
        "LendingClub's own grade did a little better. The lender had more to go on, such as the borrower's credit score, which is not in this file."
    )
    st.markdown(f"**Has the mix of applicants shifted?** The population stability index between the two periods is {m['score_shift_psi']}. "
                "Under 0.1 is usually read as stable.")

# ── Full scorecard ────────────────────────────────────────────────────────────
with tab_card:
    st.subheader("Every point on one page")
    st.markdown("Pick one answer for each input and add the points. That is the whole model.")
    order = card.iv.index.tolist()
    cols = st.columns(2)
    for i, f in enumerate(order):
        rows = [{"Answer": b_, "Points": card.points[f][b_], "Did not repay": f"{card.woe[f].loc[b_, 'default_rate']:.1%}",
                 "Loans": f"{int(card.woe[f].loc[b_, 'loans']):,}"} for b_ in sc.bin_order(card, f) if b_ in card.woe[f].index]
        with cols[i % 2]:
            st.markdown(f"**{sc.LABELS[f]}**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Default rates and loan counts are from the 2010 to 2012 development loans. Inputs are listed from most to least informative.")

# ── Method and limits ─────────────────────────────────────────────────────────
with tab_about:
    a = m["assumptions_from_development"]
    h = m["what_happened_in_test"]
    st.subheader("How it was built")
    st.markdown(f"""
- **Data.** {m['development']['loans'] + t['loans']:,} personal loans over 36 months, issued by the fintech lender LendingClub from 2010 to 2013. Every loan had ended by the time of the 2017 file, so no outcome is unknown.
- **Inputs.** Ten facts known when the person applied. Each is cut into bands, and each band gets a weight of evidence.
- **Model.** Logistic regression, rescaled into points. {sc.BASE_SCORE} points means {sc.BASE_ODDS} repay for every one who does not, and {sc.POINTS_TO_DOUBLE} points doubles that.
- **Expected loss.** Chance of default × amount still owed × share never recovered. On past loans {a['ead_share_of_loan']:.0%} of the loan was still owed at default and {a['lgd']:.0%} of that was lost.
- **Result.** Predicted losses for 2013 were {t['expected_vs_actual']:.0%} above the actual ${t['actual_loss'] / 1e6:.1f}m. The default rate was right. The gap came from the other two parts: in 2013, {h['ead_share_of_loan']:.0%} was still owed and {h['lgd']:.0%} of it was lost.
""")
    st.subheader("What was left out on purpose")
    st.markdown("""
- **The lender's grade and interest rate.** They are the output of LendingClub's own model, so using them would be copying its homework.
- **State, zip code, job title and free text.** They can stand in for things a lender must not judge people on.
- **Anything recorded after the loan began**, such as payments and recoveries. That would leak the answer.
""")
    st.subheader("What it cannot do")
    st.markdown("""
- **It only knows people who were approved.** Applicants LendingClub declined are not in the data, so it should not be used on them.
- **It is weak on individuals.** An AUC of 0.63 is useful for setting policy and estimating losses, not for judging one person with confidence.
- **One lender, one country, recovering years.** A UK lender or a recession would need a fresh build and stress tests.
- **Losses are averages over the whole loan**, without discounting. Accounting standards such as IFRS 9 ask for more, including forecasts of the economy.
- **Leaving fields out does not prove fairness.** That needs its own tests, on data this file does not hold.
""")
    st.markdown(f"**Learn it.** The [step-by-step notebook]({NOTEBOOK_URL}) builds the whole scorecard from a blank page.")

st.divider()
st.caption(f"© {date.today().year} Isaac Opoku Nkansah. Data: LendingClub loan files, from the LendingClubData R package (MIT licence).")
