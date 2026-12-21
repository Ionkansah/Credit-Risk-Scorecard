"""Build data/loans_36m_2010_2013.parquet from LendingClub's published loan files.

Source: the LendingClubData R package (MIT licence), a 2017 copy of the files
LendingClub published on its website: https://github.com/kuhnrl30/LendingClubData

    git clone --depth 1 https://github.com/kuhnrl30/LendingClubData
    pip install pyreadr pandas pyarrow
    python scripts/prepare_data.py path/to/LendingClubData/data

What is kept and why
- 36-month loans issued 2010 to 2013. Every one had ended by the 2017 snapshot,
  so no outcome is still unknown.
- Only what the borrower and credit file showed at application, plus the outcome
  and payment columns needed to measure losses.
What is left out on purpose
- grade is kept for comparison only. It is the lender's own model output.
- interest rate and instalment, because the lender set them from its grade.
- state, zip code, job title and free text: they can stand in for protected
  characteristics or identify a person.
"""
import sys
from pathlib import Path

import pandas as pd
import pyreadr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "loans_36m_2010_2013.parquet"
APPLICATION = ["loan_amnt", "annual_inc", "dti", "emp_length", "home_ownership", "purpose",
               "inq_last_6mths", "delinq_2yrs", "revol_util", "revol_bal"]
OUTCOME = ["funded_amnt", "total_pymnt", "total_rec_prncp", "recoveries", "collection_recovery_fee"]


def main(folder: str) -> None:
    frames = []
    for year in range(2010, 2014):
        result = pyreadr.read_r(str(Path(folder) / f"LendingClubData_{year}.rda"))
        df = next(iter(result.values()))
        df = df[df["term"].astype(str).str.contains("36")]
        df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])]
        issued = pd.to_datetime(df["issue_d"])
        out = df[APPLICATION + OUTCOME].copy()
        for c in ["emp_length", "home_ownership", "purpose"]:
            out[c] = out[c].astype(str).replace({"n/a": "Not given"})
        for c in set(APPLICATION + OUTCOME) - {"emp_length", "home_ownership", "purpose"}:
            out[c] = pd.to_numeric(out[c].astype(str), errors="coerce")
        first_credit = pd.to_datetime(df["earliest_cr_line"], errors="coerce")
        out["credit_age_years"] = ((issued - first_credit).dt.days / 365.25).round(2)
        out["issue_month"] = issued.dt.to_period("M").astype(str)
        out["lender_grade"] = df["sub_grade"].astype(str)
        out["defaulted"] = (df["loan_status"].astype(str) == "Charged Off").astype("int8")
        frames.append(out)
    loans = pd.concat(frames, ignore_index=True).sort_values("issue_month", kind="stable")
    loans.to_parquet(OUT, index=False, compression="zstd")
    print(f"{len(loans):,} loans, {loans['defaulted'].mean():.1%} defaulted, saved to {OUT.name}")


if __name__ == "__main__":
    main(sys.argv[1])
