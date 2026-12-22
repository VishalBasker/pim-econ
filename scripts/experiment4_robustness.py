"""Experiment 4, small-sample robustness checks (paper: table of p-values under small-sample corrections).

Re-tests the main coefficients of experiment4.py with t critical values, HC3 standard errors and, for the
one-year-lag policy-mobility model, a permutation test (policy values reshuffled across years within each
country, 4,999 draws, seed 0). Also estimates a two-year policy lag.
Usage: python scripts/experiment4_robustness.py      (needs: pip install pandas statsmodels)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DATA = Path(__file__).resolve().parent.parent / "data"
df = pd.read_csv(DATA / "integrated_panel.csv").sort_values(["country_code", "year"])
df["ln_rev"], df["ln_M"], df["ln_fx"] = np.log(df.education_revenue), np.log(df.mobility_primary), np.log(df.exchange_rate)
for v in ["pros", "pcm"]:
    for k in (1, 2):
        df[f"{v}_lag{k}"] = df.groupby("country_code")[v].shift(k)
CTRL = "gdp_growth_pct + inflation_pct + ln_fx + covid_period"
base = df.dropna(subset=["ln_rev", "ln_M", "gdp_growth_pct", "inflation_pct", "ln_fx", "pros", "pcm"])
D = f"ln_rev ~ ln_M + {CTRL} + pros + pcm + C(country_code)"
lag = lambda k: f"ln_M ~ pros_lag{k} + pcm_lag{k} + {CTRL} + C(country_code)"
rows = []
for name, f, data, term in [("A: ln_M on revenue", "ln_rev ~ ln_M + C(country_code)", base, "ln_M"),
                            ("D: ln_M on revenue", D, base, "ln_M"), ("D: PCM on revenue", D, base, "pcm"),
                            ("PROS lag 1 on ln_M", lag(1), df, "pros_lag1"), ("PROS lag 2 on ln_M", lag(2), df, "pros_lag2")]:
    r = {"coefficient": name}
    for cov, t in [("HC1", False), ("HC1", True), ("HC3", True)]:
        m = smf.ols(f, data=data).fit(cov_type=cov, use_t=t)
        r.update({"n": int(m.nobs), "estimate": round(m.params[term], 4), f"p_{cov}_{'t' if t else 'z'}": round(m.pvalues[term], 4)})
    rows.append(r)
x = df.dropna(subset=["ln_M", "inflation_pct", "pros_lag1", "pcm_lag1"]).reset_index(drop=True)
stat = lambda d: abs(smf.ols(lag(1), d).fit(cov_type="HC1").tvalues["pros_lag1"])
t0, rng, N, hits = stat(x), np.random.default_rng(0), 4999, 0
groups = [np.where(x.country_code.values == c)[0] for c in x.country_code.unique()]
for _ in range(N):
    p = np.arange(len(x))
    for g in groups: p[g] = rng.permutation(g)
    y = x.copy(); y[["pros_lag1", "pcm_lag1"]] = x[["pros_lag1", "pcm_lag1"]].values[p]
    hits += stat(y) >= t0
rows[3]["p_permutation"] = round((hits + 1) / (N + 1), 4)
out = pd.DataFrame(rows); out.to_csv(DATA / "results" / "experiment4_robustness.csv", index=False)
print(out.to_string(index=False))
