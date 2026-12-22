"""Experiment 4: policy, mobility and economic relationship analysis on Dataset 9 (integrated_panel.csv).

Part A - nested mobility-economic models (Table: Experiment 4). Dependent variable ln(education revenue).
  A: ln(M) + country FE
  B: A + GDP growth, inflation, ln(exchange rate), COVID-19 indicator
  C: B + PROS
  D: C + PCM
  All four use the same sample (rows complete for model D) so adjusted R^2, AIC and BIC are comparable.
Part B - policy-mobility model (H1, H2). Dependent variable ln(M):
  ln(M) = PROS + PCM + controls + country FE, with policy measured in the same year and lagged one year
  (sensitivity: rules effective late in a year can only affect the next year's intake).

Year fixed effects are replaced by the COVID-19 indicator: with 4 countries x 7 years a full set of year
dummies would leave almost no degrees of freedom. M is each country's own primary mobility indicator
(not comparable in levels across countries; country fixed effects absorb level differences).
Coefficients are associations, not causal effects. Standard errors: HC1 (heteroskedasticity-robust).
Usage: python scripts/experiment4.py      (needs: pip install pandas statsmodels)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"; OUT = DATA / "results"; OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA / "integrated_panel.csv").sort_values(["country_code", "year"])
df["ln_rev"] = np.log(df.education_revenue)
df["ln_M"] = np.log(df.mobility_primary)
df["ln_fx"] = np.log(df.exchange_rate)
for v in ["pros", "pcm", "delta_pros"]:
    df[f"{v}_lag1"] = df.groupby("country_code")[v].shift(1)

CTRL = "gdp_growth_pct + inflation_pct + ln_fx + covid_period"
SPEC = {"A: Mobility only": "ln_rev ~ ln_M + C(country_code)",
        "B: + Economic controls": f"ln_rev ~ ln_M + {CTRL} + C(country_code)",
        "C: + PROS": f"ln_rev ~ ln_M + {CTRL} + pros + C(country_code)",
        "D: + PROS + PCM": f"ln_rev ~ ln_M + {CTRL} + pros + pcm + C(country_code)"}
need = ["ln_rev", "ln_M", "gdp_growth_pct", "inflation_pct", "ln_fx", "covid_period", "pros", "pcm"]
sample = df.dropna(subset=need)

rows, coefs = [], []
for name, f in SPEC.items():
    m = smf.ols(f, data=sample).fit(cov_type="HC1")
    rows.append({"model": name, "n": int(m.nobs), "k_params": int(m.df_model) + 1, "resid_df": int(m.df_resid),
                 "r2": round(m.rsquared, 3), "adj_r2": round(m.rsquared_adj, 3),
                 "AIC": round(m.aic, 2), "BIC": round(m.bic, 2)})
    for t in ["ln_M", "pros", "pcm"]:
        if t in m.params:
            coefs.append({"part": "A (ln education revenue)", "model": name, "term": t, "coef": round(m.params[t], 4),
                          "se_HC1": round(m.bse[t], 4), "p": round(m.pvalues[t], 4), "n": int(m.nobs)})
res = pd.DataFrame(rows)

for lag, (p, c) in {"same year": ("pros", "pcm"), "lag 1 year": ("pros_lag1", "pcm_lag1")}.items():
    s = df.dropna(subset=["ln_M", "gdp_growth_pct", "inflation_pct", "ln_fx", p, c])
    m = smf.ols(f"ln_M ~ {p} + {c} + {CTRL} + C(country_code)", data=s).fit(cov_type="HC1")
    for t in [p, c]:
        coefs.append({"part": f"B (ln mobility), policy {lag}", "model": "policy-mobility", "term": t,
                      "coef": round(m.params[t], 4), "se_HC1": round(m.bse[t], 4), "p": round(m.pvalues[t], 4),
                      "n": int(m.nobs)})
coefs = pd.DataFrame(coefs)

# descriptive: correlation of yearly change in ln(M) with dPROS (same year and next year)
df["dln_M"] = df.groupby("country_code").ln_M.diff()
desc = []
for lag, col in {"same year": "delta_pros", "lag 1 year": "delta_pros_lag1"}.items():
    s = df.dropna(subset=["dln_M", col])
    desc.append({"measure": f"corr(d ln M, dPROS {lag})", "value": round(s.dln_M.corr(s[col]), 3), "n": len(s)})
desc = pd.DataFrame(desc)

res.to_csv(OUT / "experiment4_model_comparison.csv", index=False)
coefs.to_csv(OUT / "experiment4_coefficients.csv", index=False)
desc.to_csv(OUT / "experiment4_descriptive.csv", index=False)
print("Sample for nested models:", len(sample), "country-years:",
      sample.groupby("country_code").year.agg(lambda y: f"{y.min()}-{y.max()}").to_dict(), "\n")
print(res.to_string(index=False), "\n"); print(coefs.to_string(index=False), "\n"); print(desc.to_string(index=False))
