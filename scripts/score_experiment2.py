"""Experiment 2 scoring: join the blind human ratings to Dataset 10 and produce Table e2.

Reads data/labelling/rate_answers_*.xlsx (any sheet with all 90 ratings filled counts as one assessor),
un-blinds with rating_key_DO_NOT_OPEN.csv, and reports per system:
  correctness (1-5), reasoning quality (1-5), hallucination rate (% answers flagged 'unsupported claim'),
  plus the automatic measures from rag_evaluation_results.csv. With two assessors it also reports
  agreement (linear-weighted Cohen's kappa for the 1-5 scales, Cohen's kappa for y/n).
Usage: python scripts/score_experiment2.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"; LAB = DATA / "labelling"
COLS = {"correctness (1-5)": "correctness", "reasoning quality (1-5)": "reasoning", "unsupported claim? (y/n)": "unsupported"}

def kappa(a, b, weighted=False):
    cats = sorted(set(a) | set(b)); n = len(a); idx = {c: i for i, c in enumerate(cats)}; k = len(cats)
    if k < 2: return float("nan")
    w = [[(abs(i - j) / (k - 1) if weighted else (0 if i == j else 1)) for j in range(k)] for i in range(k)]
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b): obs[idx[x]][idx[y]] += 1
    pa = [sum(obs[i]) / n for i in range(k)]; pb = [sum(obs[i][j] for i in range(k)) / n for j in range(k)]
    do = sum(w[i][j] * obs[i][j] / n for i in range(k) for j in range(k)); de = sum(w[i][j] * pa[i] * pb[j] for i in range(k) for j in range(k))
    return 1 - do / de if de else float("nan")

key = pd.read_csv(LAB / "rating_key_DO_NOT_OPEN.csv")
raters = {}
for f in sorted(LAB.glob("rate_answers_*.xlsx")):
    d = pd.read_excel(f).rename(columns=COLS)
    if d[list(COLS.values())].notna().all().all() and len(d) == len(key):
        d["unsupported"] = d.unsupported.astype(str).str.strip().str.lower().str[0].map({"y": 1, "n": 0})
        raters[f.stem.replace("rate_answers_", "")] = d[["item"] + list(COLS.values())]
    else:
        print(f"skipped {f.name}: not completely filled")
if not raters: raise SystemExit("no completed rating sheets")
print("assessors:", list(raters))

res = pd.read_csv(DATA / "rag_evaluation_results.csv")
long = []
for who, d in raters.items():
    m = d.merge(key, on="item"); m["rater"] = who; long.append(m)
long = pd.concat(long)
avg = long.groupby("result_id")[["correctness", "reasoning", "unsupported"]].mean().reset_index()

out = res.drop(columns=[c for c in ["human_correctness", "human_reasoning", "unsupported_claim_rate", "assessors"] if c in res])
out = out.merge(avg.rename(columns={"correctness": "human_correctness", "reasoning": "human_reasoning",
                                    "unsupported": "unsupported_claim_rate"}), on="result_id", how="left")
out["assessors"] = ";".join(raters)
out.to_csv(DATA / "rag_evaluation_results.csv", index=False)

for c in ["evidence_coverage", "citation_precision", "citation_recall"]: out[c] = pd.to_numeric(out[c], errors="coerce")
ans = out[out.answerable == "yes"]
table = pd.DataFrame({
    "Answer correctness (1-5)": out.groupby("system").human_correctness.mean().round(2),
    "Evidence coverage (%)": ans.groupby("system").evidence_coverage.mean().mul(100).round(1),
    "Citation precision (%)": ans.groupby("system").citation_precision.mean().mul(100).round(1),
    "Citation recall (%)": ans.groupby("system").citation_recall.mean().mul(100).round(1),
    "Hallucination rate (%)": out.groupby("system").unsupported_claim_rate.mean().mul(100).round(1),
    "Reasoning quality (1-5)": out.groupby("system").human_reasoning.mean().round(2),
}).T[["A", "B", "Ours"]]
(DATA / "results").mkdir(exist_ok=True)
table.to_csv(DATA / "results" / "experiment2_results.csv")
print(table.to_string())

if len(raters) >= 2:
    (n1, a), (n2, b) = list(raters.items())[:2]
    j = a.merge(b, on="item", suffixes=("_1", "_2")); ag = []
    for c, wt in [("correctness", True), ("reasoning", True), ("unsupported", False)]:
        ag.append({"measure": c, "exact_agreement_%": round(100 * (j[c + "_1"] == j[c + "_2"]).mean(), 1),
                   "kappa" + (" (linear weighted)" if wt else ""): round(kappa(list(j[c + "_1"]), list(j[c + "_2"]), wt), 3)})
    ag = pd.DataFrame(ag); ag.to_csv(DATA / "results" / "experiment2_agreement.csv", index=False)
    print(f"\nagreement {n1} vs {n2}:\n", ag.to_string(index=False))
else:
    print("\nsingle assessor: no inter-rater agreement (report as one assessor)")
