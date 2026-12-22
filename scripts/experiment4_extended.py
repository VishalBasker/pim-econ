"""Experiment 4 (extended): the analyses promised in the methodology beyond the main nested models.

1. Other economic outcomes: nested models A-D for employment rate, unemployment rate, youth unemployment
   rate and GDP growth (same structure as for education revenue; an outcome is never also a control).
2. H3 (heterogeneity, descriptive with 4 countries):
   a. per-country correlations of ln(M) with PROS (same year, lag 1) and of d ln(M) with dPROS (lag 1);
   b. one model per policy dimension: ln(M) on that dimension's score (same year and lag 1) + controls + FE;
   c. country-specific slopes of lagged PROS.
3. PROS weight sensitivity: recompute PROS/PCM leaving out one dimension at a time, and without clipping the
   cumulative scores to [-2, 2]; re-estimate the policy-mobility (lag 1) model and model D.
4. Diagnostics for model D and the policy-mobility (lag 1) model: Jarque-Bera (residual normality),
   Breusch-Pagan (heteroskedasticity), VIF (multicollinearity), condition number, and leave-one-country-out
   re-estimation (coefficient stability).
All coefficients are associations, not causal effects. Standard errors: HC1.
Usage: python scripts/experiment4_extended.py
"""
import math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"; OUT = DATA / "results"; OUT.mkdir(exist_ok=True)
DIMS = ["financial", "visa", "work", "poststudy", "migration", "dependants"]
CATS = dict(zip(["Financial accessibility", "Visa accessibility", "Work rights during study",
                 "Post-study work opportunities", "Graduate migration pathway", "Dependants/family access"], DIMS))

df = pd.read_csv(DATA / "integrated_panel.csv").sort_values(["country_code", "year"]).reset_index(drop=True)
df["ln_rev"] = np.log(df.education_revenue); df["ln_M"] = np.log(df.mobility_primary); df["ln_fx"] = np.log(df.exchange_rate)
def lag(col): return df.groupby("country_code")[col].shift(1)
for c in ["pros", "pcm"] + [f"pros_{d}" for d in DIMS]: df[f"{c}_lag1"] = lag(c)
CTRL_ALL = ["gdp_growth_pct", "inflation_pct", "ln_fx", "covid_period"]
FE = "C(country_code)"

def fit(formula, data):
    return smf.ols(formula, data=data).fit(cov_type="HC1")
def term(m, t):
    return {"coef": round(m.params[t], 4), "se_HC1": round(m.bse[t], 4), "p": round(m.pvalues[t], 4)} if t in m.params else {}

# ---------------- 1. other outcomes ----------------
outcomes = {"ln_rev": "ln education revenue", "employment_rate": "employment rate (%)", "unemployment_rate": "unemployment rate (%)",
            "youth_unemployment_rate": "youth unemployment rate (%)", "gdp_growth_pct": "GDP growth (%)"}
r1 = []
for y, label in outcomes.items():
    ctrl = [c for c in CTRL_ALL if c != y]
    s = df.dropna(subset=[y, "ln_M", "pros", "pcm"] + ctrl)
    specs = {"A": f"{y} ~ ln_M + {FE}", "B": f"{y} ~ ln_M + {' + '.join(ctrl)} + {FE}",
             "C": f"{y} ~ ln_M + {' + '.join(ctrl)} + pros + {FE}", "D": f"{y} ~ ln_M + {' + '.join(ctrl)} + pros + pcm + {FE}"}
    for k, f in specs.items():
        m = fit(f, s); row = {"outcome": label, "model": k, "n": int(m.nobs), "adj_r2": round(m.rsquared_adj, 3),
                               "AIC": round(m.aic, 2), "BIC": round(m.bic, 2)}
        for t in ["ln_M", "pros", "pcm"]:
            for kk, v in term(m, t).items(): row[f"{t}_{kk}"] = v
        r1.append(row)
r1 = pd.DataFrame(r1); r1.to_csv(OUT / "experiment4_ext_outcomes.csv", index=False)

# ---------------- 2. H3 heterogeneity ----------------
CT = " + ".join(CTRL_ALL)
r2a = []
for cc, g in df.groupby("country_code"):
    g = g.copy(); g["dln_M"] = g.ln_M.diff(); g["dpros_lag1"] = g.pros.diff().shift(1)
    for name, a, b in [("corr(ln M, PROS)", "ln_M", "pros"), ("corr(ln M, PROS lag1)", "ln_M", "pros_lag1"),
                       ("corr(d ln M, dPROS lag1)", "dln_M", "dpros_lag1")]:
        s = g.dropna(subset=[a, b])
        v = s[a].corr(s[b]) if len(s) > 2 and s[b].std() > 0 else float("nan")
        r2a.append({"country": cc, "measure": name, "value": round(v, 3) if not math.isnan(v) else "", "n": len(s),
                    "note": "" if not math.isnan(v) else "PROS constant in this period"})
r2a = pd.DataFrame(r2a)
r2b = []
for d in DIMS:
    for lagname, col in [("same year", f"pros_{d}"), ("lag 1", f"pros_{d}_lag1")]:
        s = df.dropna(subset=["ln_M", col] + CTRL_ALL)
        if s[col].std() == 0: continue
        m = fit(f"ln_M ~ {col} + {CT} + {FE}", s)
        r2b.append({"dimension": d, "policy timing": lagname, "n": int(m.nobs), "nonzero_obs": int((s[col] != 0).sum()), **term(m, col)})
r2b = pd.DataFrame(r2b)
s = df.dropna(subset=["ln_M", "pros_lag1"] + CTRL_ALL)
m = fit(f"ln_M ~ pros_lag1:{FE} + {CT} + {FE}", s)
r2c = pd.DataFrame([{"country": t.split("[")[1].split("]")[0].replace("T.", ""), **term(m, t)} for t in m.params.index if t.startswith("pros_lag1:")])
r2c["n"] = int(m.nobs)
with pd.ExcelWriter(OUT / "experiment4_ext_h3.xlsx", engine="openpyxl") as w:
    r2a.to_excel(w, sheet_name="per_country_corr", index=False); r2b.to_excel(w, sheet_name="by_dimension", index=False); r2c.to_excel(w, sheet_name="country_slopes", index=False)
r2a.to_csv(OUT / "experiment4_ext_h3_country_corr.csv", index=False); r2b.to_csv(OUT / "experiment4_ext_h3_dimensions.csv", index=False)
r2c.to_csv(OUT / "experiment4_ext_h3_country_slopes.csv", index=False)

# ---------------- 3. PROS weight sensitivity ----------------
ch = pd.read_csv(DATA / "policy_changes.csv", dtype=str)
ch = ch[ch.effective_date.notna()].copy(); ch = ch[ch.effective_date.str[:4].astype(int) <= 2025]
ch["y0"] = ch.effective_date.str[:4].astype(int); ch["y1"] = ch.end_date.str[:4].astype(float); ch["score"] = ch.change_score.astype(int)
def raw_state(cc, t, cat):
    a = ch[(ch.country_code == cc) & (ch.policy_category == cat) & (ch.y0 <= t)]
    a = a[a.y1.isna() | (a.y1 > t)]
    return int(a.score.sum())
raw = {(cc, t, CATS[c]): raw_state(cc, t, c) for cc in df.country_code.unique() for t in range(2018, 2026) for c in CATS}

def variant(weights, clip=True):
    v = df.copy(); w = np.array([weights[d] for d in DIMS], float); w = w / w.sum()
    def x(cc, t): return np.array([max(-2, min(2, raw[cc, t, d])) if clip else raw[cc, t, d] for d in DIMS], float)
    v["pros"] = [float(w @ x(cc, t)) for cc, t in zip(v.country_code, v.year)]
    v["pcm"] = [math.sqrt(float(w @ (x(cc, t) - x(cc, t - 1)) ** 2)) for cc, t in zip(v.country_code, v.year)]
    v["pros_lag1"] = v.groupby("country_code").pros.shift(1); v["pcm_lag1"] = v.groupby("country_code").pcm.shift(1)
    return v
base_w = {d: 1 for d in DIMS}
variants = {"baseline (equal, clipped)": variant(base_w)}
for d in DIMS: variants[f"leave out {d}"] = variant({k: (0 if k == d else 1) for k in DIMS})
variants["equal weights, no clipping"] = variant(base_w, clip=False)
r3 = []
chk = variants["baseline (equal, clipped)"]
assert np.allclose(chk.pros, df.pros, atol=1e-3), "rebuilt baseline PROS does not match the panel"
for name, v in variants.items():
    s1 = v.dropna(subset=["ln_M", "pros_lag1", "pcm_lag1"] + CTRL_ALL); m1 = fit(f"ln_M ~ pros_lag1 + pcm_lag1 + {CT} + {FE}", s1)
    s2 = v.dropna(subset=["ln_rev", "ln_M", "pros", "pcm"] + CTRL_ALL); m2 = fit(f"ln_rev ~ ln_M + {CT} + pros + pcm + {FE}", s2)
    r3.append({"variant": name, "policy-mobility: PROS lag1 coef": round(m1.params["pros_lag1"], 4), "p": round(m1.pvalues["pros_lag1"], 4),
               "model D: PROS coef": round(m2.params["pros"], 4), "p (PROS)": round(m2.pvalues["pros"], 4),
               "model D: PCM coef": round(m2.params["pcm"], 4), "p (PCM)": round(m2.pvalues["pcm"], 4),
               "model D adj_r2": round(m2.rsquared_adj, 3)})
r3 = pd.DataFrame(r3); r3.to_csv(OUT / "experiment4_ext_sensitivity.csv", index=False)

# ---------------- 4. diagnostics ----------------
models = {"model D (ln revenue)": ("ln_rev ~ ln_M + " + CT + " + pros + pcm + " + FE, ["ln_rev", "ln_M", "pros", "pcm"] + CTRL_ALL,
                                   ["ln_M", "gdp_growth_pct", "inflation_pct", "ln_fx", "covid_period", "pros", "pcm"]),
          "policy-mobility (lag 1)": ("ln_M ~ pros_lag1 + pcm_lag1 + " + CT + " + " + FE, ["ln_M", "pros_lag1", "pcm_lag1"] + CTRL_ALL,
                                      ["pros_lag1", "pcm_lag1", "gdp_growth_pct", "inflation_pct", "ln_fx", "covid_period"])}
r4, r5 = [], []
for name, (f, need, xs) in models.items():
    s = df.dropna(subset=need); m = smf.ols(f, data=s).fit()
    jb, jbp, _, _ = jarque_bera(m.resid); bp = het_breuschpagan(m.resid, m.model.exog)
    X = m.model.exog; names = m.model.exog_names
    vif = {n: round(variance_inflation_factor(X, i), 2) for i, n in enumerate(names) if n in xs}
    r4.append({"model": name, "n": int(m.nobs), "Jarque-Bera": round(jb, 3), "JB p": round(jbp, 3),
               "Breusch-Pagan LM": round(bp[0], 3), "BP p": round(bp[1], 3), "condition number": round(m.condition_number, 1),
               "max VIF": max(vif.values()), "VIF": "; ".join(f"{k}={v}" for k, v in vif.items())})
    key = [x for x in xs if x in ("ln_M", "pros", "pcm", "pros_lag1", "pcm_lag1")]
    full = fit(f, s)
    r5.append({"model": name, "dropped": "none (all countries)", "n": int(full.nobs), **{f"{k} coef": round(full.params[k], 4) for k in key},
               **{f"{k} p": round(full.pvalues[k], 4) for k in key}})
    for cc in sorted(s.country_code.unique()):
        ss = s[s.country_code != cc]; mm = fit(f, ss)
        r5.append({"model": name, "dropped": cc, "n": int(mm.nobs), **{f"{k} coef": round(mm.params[k], 4) for k in key},
                   **{f"{k} p": round(mm.pvalues[k], 4) for k in key}})
r4 = pd.DataFrame(r4); r5 = pd.DataFrame(r5)
r4.to_csv(OUT / "experiment4_ext_diagnostics.csv", index=False); r5.to_csv(OUT / "experiment4_ext_leave_one_country_out.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("== 1. Other outcomes (adj R2 / AIC by model; PROS and PCM in model D) ==")
piv = r1.pivot(index="outcome", columns="model", values="adj_r2"); print(piv.to_string())
print(r1[r1.model == "D"][["outcome", "n", "ln_M_coef", "ln_M_p", "pros_coef", "pros_p", "pcm_coef", "pcm_p"]].to_string(index=False))
print("\n== 2a. Per-country correlations =="); print(r2a.pivot(index="country", columns="measure", values="value").to_string())
print("\n== 2b. By dimension (ln M) =="); print(r2b.to_string(index=False))
print("\n== 2c. Country-specific slopes of PROS lag1 =="); print(r2c.to_string(index=False))
print("\n== 3. Weight sensitivity =="); print(r3.to_string(index=False))
print("\n== 4. Diagnostics =="); print(r4.drop(columns="VIF").to_string(index=False)); print(r4[["model", "VIF"]].to_string(index=False))
print("\n== 4b. Leave one country out =="); print(r5.to_string(index=False))
