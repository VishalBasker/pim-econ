"""Experiment 1: score each extraction method against the human-verified ground truth (Dataset 7).

Unit of comparison: (document, policy dimension) pair, over the documents that have ground-truth labels.
  - Recall    = ground-truth pairs the method also found / all ground-truth pairs
  - Precision = method pairs that are in the ground truth / all method pairs (same documents)
    NOTE: the ground truth lists the key provisions per document, not every provision, so precision is a
    lower bound (a correct extraction of an unlabelled provision counts as a false positive).
  - Score agreement on matched rows: the method's score for a pair = median of its provision scores in that
    pair, rounded. Reported: exact match, within +/-1, same direction (sign), mean absolute error.
  - Effective date: share of matched ground-truth rows (with a stated date) where any of the method's
    provisions in that pair gives the same date.
  - Taxonomy validity and evidence verification are reported over ALL extracted provisions (17 documents).

The basic prompt is not given the taxonomy, so it is scored twice: 'strict' (only categories that exactly
match one of the six dimensions) and 'mapped' (free-text categories mapped to a dimension by the fixed
keyword rules in MAP below, applied in order).

Usage:  python scripts/score_experiment1.py [--model claude-sonnet-5-5]
Output: data/results/experiment1_results.csv, data/results/experiment1_per_row.csv
"""
import argparse, csv, re, statistics, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CATS = ["Financial accessibility", "Visa accessibility", "Work rights during study",
        "Post-study work opportunities", "Graduate migration pathway", "Dependants/family access"]

# keyword rules for mapping free-text categories (first match wins)
MAP = [
    ("Dependants/family access",      r"dependan|dependent|family|spouse|partner|child student parent"),
    ("Post-study work opportunities", r"post[- ]?study|post[- ]?graduat|graduate route|graduate visa|\bopt\b|pgwp"),
    ("Graduate migration pathway",    r"permanent resid|migration pathway|work transition|labour transition|switching"),
    ("Work rights during study",      r"work right|work hour|work authori|employment during|working hours"),
    ("Financial accessibility",       r"financ|fee|fund|cost|tuition|maintenance"),
    ("Visa accessibility",            r"visa|admission|enrol|cap\b|caps|quota|application|eligib|english|integrity|"
                                      r"verification|security|transfer|institution|study permit|genuine|route"),
]

def map_category(cat):
    c = cat.strip()
    if c in CATS: return c
    low = c.lower()
    for dim, pat in MAP:
        if re.search(pat, low): return dim
    return None

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}

def norm_date(s):
    s = (s or "").strip().lower()
    if not s: return ""
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m: return m.group(0)
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\s+(\d{4})", s)
    if m and m.group(2) in MONTHS:
        return f"{int(m.group(3)):04d}-{MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}"
    m = re.search(r"([a-z]+)\s+(\d{1,2}),?\s+(\d{4})", s)
    if m and m.group(1) in MONTHS:
        return f"{int(m.group(3)):04d}-{MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}"
    return ""

def sign(x): return (x > 0) - (x < 0)

def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-5-5")
    a = ap.parse_args()

    gt = read(DATA / "extraction_ground_truth.csv")
    for g in gt:
        g["_score"] = int(g["adjudicated_label"] or g["ground_truth_score"])
    gt_docs = sorted({g["document_id"] for g in gt})
    gt_pairs = {(g["document_id"], g["ground_truth_category"]) for g in gt}

    ann = read(DATA / "policy_annotations.csv")
    variants = [("rule_based", "rule_based", "strict"),
                ("llm_basic_prompt", "llm_basic_prompt (strict)", "strict"),
                ("llm_basic_prompt", "llm_basic_prompt (mapped)", "mapped"),
                ("llm_pim_econ", "llm_pim_econ", "strict")]

    results, per_row = [], []
    for src, label, mode in variants:
        rows = [r for r in ann if r["annotation_source"] == src and
                (src == "rule_based" or r["model_name"] == a.model)]
        n_all = len(rows)
        valid_tax = sum(r["policy_category"] in CATS for r in rows)
        ev_ok = sum(r["validation_status"] == "evidence_verified" for r in rows)
        ev_given = sum(bool(r["evidence_text"].strip()) for r in rows)

        pairs = {}  # (doc, dim) -> list of (score, date)
        for r in rows:
            if r["document_id"] not in gt_docs: continue
            dim = r["policy_category"] if mode == "strict" else map_category(r["policy_category"])
            if dim not in CATS: continue
            try: sc = int(float(r["policy_score"]))
            except ValueError: continue
            pairs.setdefault((r["document_id"], dim), []).append((sc, norm_date(r["effective_date"])))

        tp = len(gt_pairs & set(pairs)); fp = len(set(pairs) - gt_pairs); fn = len(gt_pairs - set(pairs))
        P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
        F1 = 2 * P * R / (P + R) if P + R else 0.0

        exact = within1 = same_dir = 0; abs_err = []; date_n = date_ok = 0
        for g in gt:
            key = (g["document_id"], g["ground_truth_category"])
            pred = pairs.get(key)
            row = {"method": label, "ground_truth_id": g["ground_truth_id"], "document_id": key[0],
                   "dimension": key[1], "gt_score": g["_score"], "found": int(pred is not None),
                   "pred_score": "", "pred_scores_all": "", "gt_effective_date": g["ground_truth_effective_date"],
                   "date_match": ""}
            if pred:
                s = round(statistics.median(p[0] for p in pred))
                row["pred_score"] = s; row["pred_scores_all"] = " ".join(str(p[0]) for p in pred)
                exact += s == g["_score"]; within1 += abs(s - g["_score"]) <= 1
                same_dir += sign(s) == sign(g["_score"]); abs_err.append(abs(s - g["_score"]))
                gd = norm_date(g["ground_truth_effective_date"])
                if gd:
                    date_n += 1; hit = any(p[1] == gd for p in pred); date_ok += hit; row["date_match"] = int(hit)
            per_row.append(row)
        m = len(abs_err)
        results.append({
            "method": label, "model": "" if src == "rule_based" else a.model,
            "provisions_extracted_all_docs": n_all,
            "taxonomy_valid_pct": round(100 * valid_tax / n_all, 1) if n_all else "",
            "evidence_given_pct": round(100 * ev_given / n_all, 1) if n_all else "",
            "evidence_verified_pct": round(100 * ev_ok / n_all, 1) if n_all else "",
            "gt_docs": len(gt_docs), "gt_pairs": len(gt_pairs), "pred_pairs": len(pairs),
            "TP": tp, "FP": fp, "FN": fn,
            "precision": round(P, 3), "recall": round(R, 3), "F1": round(F1, 3),
            "matched_gt_rows": m, "gt_rows": len(gt),
            "score_exact_pct": round(100 * exact / m, 1) if m else "",
            "score_within1_pct": round(100 * within1 / m, 1) if m else "",
            "direction_agree_pct": round(100 * same_dir / m, 1) if m else "",
            "score_MAE": round(sum(abs_err) / m, 3) if m else "",
            "date_rows": date_n, "date_exact_pct": round(100 * date_ok / date_n, 1) if date_n else "",
        })

    out = DATA / "results"; out.mkdir(exist_ok=True)
    for name, data in (("experiment1_results.csv", results), ("experiment1_per_row.csv", per_row)):
        with open(out / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys())); w.writeheader(); w.writerows(data)
    show = ["method", "provisions_extracted_all_docs", "taxonomy_valid_pct", "evidence_verified_pct",
            "precision", "recall", "F1", "score_exact_pct", "score_within1_pct", "direction_agree_pct",
            "score_MAE", "date_exact_pct"]
    print("\t".join(show))
    for r in results: print("\t".join(str(r[k]) for k in show))
    print(f"\nwrote {out / 'experiment1_results.csv'} and experiment1_per_row.csv  ({datetime.date.today()})")

if __name__ == "__main__":
    main()
