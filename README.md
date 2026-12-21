# Credit Risk Scorecard

**Live app:** https://credit-scorecard-ion.streamlit.app/ (free hosting sleeps when idle; the first load can take about a minute)

How likely is a borrower not to repay, and what would that cost? This project answers both with a points-based scorecard, built on 66,037 real loans from a fintech lender and checked on 100,422 later ones. Every point can be explained to the customer.

![App screenshot](docs/app.png)

## Learn to build it

**[Build a credit scorecard, step by step](notebooks/Build%20a%20credit%20scorecard.ipynb)** starts from a blank page and uses only pandas and scikit-learn. Ten short steps, each with a question to answer in your own words and something to try. At the end it checks your points against the ones in the app.

## Results on 2013 loans, which were never used to build it

| | Predicted | Actual |
|---|---|---|
| Default rate | 12.3% | 12.3% |
| Losses | $81.5m | $76.7m |

Predicted and actual default rates also line up in each of ten score groups, from about 23% in the lowest to 5% in the highest.

| Ranking borrowers by risk | AUC | 95% range | Gini | KS |
|---|---|---|---|---|
| **This scorecard** | 0.633 | 0.628 to 0.638 | 0.265 | 0.192 |
| Gradient boosting, same ten inputs | 0.634 | 0.629 to 0.638 | 0.267 | 0.195 |
| LendingClub's own grade | 0.649 | 0.645 to 0.654 | 0.298 | 0.219 |

Two things are true at once. The scorecard gets the size of the risk right, which is what a lender needs to set money aside. It is only modest at telling two individuals apart. A flexible machine learning model did no better on the same inputs, so the version people can read is the better choice. LendingClub had more to go on, such as the borrower's credit score, which is not in this file.

## How it works

1. **Bands.** Ten facts known at application are cut into bands. Each band holds at least 5% of loans, and the default rate must move clearly in one direction.
2. **Weight of evidence.** Each band becomes one number that says how much safer or riskier it is than average.
3. **Logistic regression** weighs the ten numbers. Every weight must have the right sign, or the build stops.
4. **Points.** 600 points means 10 borrowers repay for every one who does not. Every 40 points more doubles that.
5. **Expected loss** = chance of default × amount still owed × share never recovered. On the development loans, 59% of a loan was still owed at default and 91% of that was lost.

Predicted losses were 6% too high. The default rate was right; the gap came from the other two parts, because in 2013 a little less was owed (57%) and a little more was recovered (89% lost).

## What was left out on purpose

- **The lender's grade and interest rate.** They are the output of LendingClub's own model.
- **State, zip code, job title and free text.** They can stand in for things a lender must not judge people on.
- **Anything recorded after the loan began**, such as payments and recoveries. That would leak the answer.

## Limits

- **It only knows approved borrowers.** Applicants LendingClub declined are not in the data.
- **It is weak on individuals.** Use it for policy and portfolio losses, with a person reviewing close calls.
- **One lender, one country, recovering years (2010 to 2013).** A UK lender or a recession would need a fresh build and stress tests.
- **Losses are lifetime averages** without discounting or economic forecasts, which IFRS 9 would ask for.
- **Leaving fields out does not prove fairness.** That needs its own tests on data this file does not hold.

This is a demonstration, not a credit decision or financial advice.

## Data

166,459 personal loans over 36 months, issued by LendingClub from 2010 to 2013. All had ended by the 2017 snapshot, so every outcome is known. The files were published by LendingClub and collected in the [LendingClubData](https://github.com/kuhnrl30/LendingClubData) R package by Ryan Kuhn (MIT licence, [notice here](data/README.md)). `scripts/prepare_data.py` shows exactly which columns were kept and why.

## Run it

```bash
git clone https://github.com/Ionkansah/Credit-Risk-Scorecard.git
cd Credit-Risk-Scorecard
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/Credit_Scorecard.py               # the app
python scripts/train_and_evaluate.py                # every number above, written to reports/
pip install jupyter matplotlib && jupyter notebook  # the step-by-step notebook
```

## What is where

```
app/Credit_Scorecard.py        the app
app/scorecard.py               bands, points, expected loss and checks
notebooks/                     the step-by-step notebook
scripts/prepare_data.py        builds the loan file from the public source
scripts/train_and_evaluate.py  reproduces the results
reports/                       metrics, points table, score groups, cut-offs
data/                          the prepared loan file (4 MB)
```

## Author

Isaac Opoku Nkansah. [Site](https://ionkansah.github.io/), [LinkedIn](https://www.linkedin.com/in/isaac-opoku-nkansah-873611137), [GitHub](https://github.com/Ionkansah)

Code under the MIT licence.
