"""Experiment 3: policy change detection.

Task: for each policy document with ground truth (Dataset 7), decide which of the six dimensions it changes
and in which direction. Each document is compared with the previous official document of the same country
(by publication date; none for the earliest document of a country).

Ground truth: a (document, dimension) pair is a CHANGE if its adjudicated score is non-zero. Pairs scored 0
and unlabelled pairs are treated as no change. The ground truth lists key provisions only, so precision is a
lower bound.

Methods
  C1  text similarity + keywords: sentences matching a dimension's keywords are collected in the new and the
      previous document. A change is flagged if the new document has >= 2 such sentences and their word-set
      Jaccard similarity with the previous document's sentences is < 0.5 (fixed threshold). Direction comes
      from restrictive vs supportive keyword counts in the new sentences not present before; magnitude is 1.
  C2  LLM semantic comparison: the model receives the previous and the new document and lists the changed
      dimensions with a -2..+2 score. Needs an API key; run with --llm (responses are cached).
  Ours  structured policy records: the PIM-Econ extraction (Dataset 2); score per (document, dimension) =
      rounded median of its provision scores (same rule as Experiment 1); non-zero = change.
Metrics: change precision / recall / F1; direction accuracy and magnitude agreement (|score| equal) on
correctly detected changes.
Usage: python scripts/experiment3.py [--llm] [--model claude-sonnet-5-5]
"""
import argparse, csv, json, re, statistics, sys, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "scripts"))
from extract_policies import KW, NEG, POS, CATS, load_env, call_llm  # noqa: E402

MAX_CHARS = 60_000
CACHE = DATA / "raw" / "llm"
PROMPT = """You are comparing official government policy documents about international students in {country}.
Decide which of these six policy dimensions the NEW document changes, compared with the rules in force before it.
The PREVIOUS document is given as context{prev_note}.
1. Financial accessibility  2. Visa accessibility  3. Work rights during study
4. Post-study work opportunities  5. Graduate migration pathway  6. Dependants/family access
Score each changed dimension for its effect on international students:
+2 strongly supportive, +1 moderately supportive, -1 moderately restrictive, -2 strongly restrictive.
List only dimensions with a real change (no procedural clarifications). Use the exact dimension names above.
Return JSON: {{"changes": [{{"dimension": str, "score": int, "reason": str}}]}}

PREVIOUS DOCUMENT ({prev_id}):
{prev_text}

NEW DOCUMENT ({doc_id}):
{text}"""

def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))

def sents(text): return [s for s in re.split(r"(?<=[.;])\s+", text) if 40 < len(s) < 600]
def words(ss): return set(re.findall(r"[a-z0-9]+", " ".join(ss).lower()))
def sign(x): return (x > 0) - (x < 0)

def c1(new, prev):
    out = {}
    for cat, kws in KW.items():
        hn = [s for s in sents(new) if any(k in s.lower() for k in kws)]
        hp = [s for s in sents(prev) if any(k in s.lower() for k in kws)] if prev else []
        if len(hn) < 2: continue
        wn, wp = words(hn), words(hp)
        jac = len(wn & wp) / len(wn | wp) if wn | wp else 1.0
        if jac >= 0.5: continue
        fresh = [s for s in hn if s not in set(hp)]
        neg = sum(s.lower().count(k) for s in fresh for k in NEG); pos = sum(s.lower().count(k) for s in fresh for k in POS)
        out[cat] = -1 if neg > pos else (1 if pos > neg else 0)
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--llm", action="store_true"); ap.add_argument("--model", default="claude-sonnet-5-5")
    a = ap.parse_args()
    gt = read(DATA / "extraction_ground_truth.csv")
    gt_score = {(g["document_id"], g["ground_truth_category"]): int(g["adjudicated_label"] or g["ground_truth_score"]) for g in gt}
    gt_docs = sorted({d for d, _ in gt_score})
    gt_change = {k: v for k, v in gt_score.items() if v != 0}
    docs = {d["document_id"]: d for d in read(DATA / "policy_documents.csv")
            if d["source_reliability"].startswith("official source, retrieved")}
    text = {d: (DATA / "policy_docs" / d[:3] / f"{d}.txt").read_text(encoding="utf-8", errors="ignore") for d in docs}
    def pub(x):  # if only a year is recorded, use the effective date (else 1 July of that year)
        v = x["publication_date"]
        return v if len(v) == 10 else (x["effective_date"] if len(x["effective_date"]) == 10 else v[:4] + "-07-01")
    def prev_of(d):
        same = [x for x in docs.values() if x["country_code"] == docs[d]["country_code"] and pub(x) < pub(docs[d])]
        return max(same, key=pub)["document_id"] if same else ""

    preds = {"C1": {}, "C2": {}, "Ours": {}}
    for d in gt_docs:
        p = prev_of(d)
        for cat, s in c1(text[d], text[p] if p else "").items(): preds["C1"][d, cat] = s
    ann = [r for r in read(DATA / "policy_annotations.csv")
           if r["annotation_source"] == "llm_pim_econ" and r["model_name"] == a.model and r["policy_category"] in CATS]
    by = {}
    for r in ann:
        if r["document_id"] in gt_docs: by.setdefault((r["document_id"], r["policy_category"]), []).append(int(float(r["policy_score"])))
    for k, v in by.items():
        s = round(statistics.median(v))
        if s: preds["Ours"][k] = s

    have_c2 = True
    keys = load_env() if a.llm else None
    for d in gt_docs:
        cache = CACHE / a.model / "change_c2" / f"{d}.json"
        if cache.exists() and json.loads(cache.read_text(encoding="utf-8")).get("previous_document_id", "") != prev_of(d):
            cache.replace(cache.with_suffix(".stale.json"))   # pairing changed: keep old response, request a new one
        if not cache.exists():
            if not a.llm: have_c2 = False; continue
            p = prev_of(d)
            prompt = PROMPT.format(country=docs[d]["country"], prev_note="" if p else " (none available: use the rules the new document says applied before)",
                                   prev_id=p or "none", prev_text=text[p][:MAX_CHARS] if p else "(none)", doc_id=d, text=text[d][:MAX_CHARS])
            raw, ver = call_llm(prompt, a.model, keys)
            try: ch = json.loads(raw).get("changes", [])
            except json.JSONDecodeError:
                try: ch = json.loads(raw + "]}").get("changes", [])
                except json.JSONDecodeError: ch = []; print(f"  ! {d}: could not parse response")
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"document_id": d, "previous_document_id": p, "model_version": ver, "raw_response": raw,
                                         "changes": ch, "created": datetime.datetime.now().isoformat()}, indent=2), encoding="utf-8")
            print(f"  C2 {d} (vs {p or 'none'}) -> {len(ch)} changes")
        for c in json.loads(cache.read_text(encoding="utf-8"))["changes"]:
            try: s = int(c.get("score", 0))
            except (TypeError, ValueError): continue
            if c.get("dimension") in CATS and s: preds["C2"][d, c["dimension"]] = s

    rows = []
    for m, pr in preds.items():
        if m == "C2" and not have_c2:
            rows.append({"method": m, "note": "not run: python scripts/experiment3.py --llm"}); continue
        tp = [k for k in pr if k in gt_change]; fp = len(pr) - len(tp); fn = len(gt_change) - len(tp)
        P = len(tp) / len(pr) if pr else 0.0; R = len(tp) / len(gt_change); F = 2 * P * R / (P + R) if P + R else 0.0
        rows.append({"method": m, "pred_changes": len(pr), "gt_changes": len(gt_change), "TP": len(tp), "FP": fp, "FN": fn,
                     "change_precision": round(100 * P, 1), "change_recall": round(100 * R, 1), "change_F1": round(100 * F, 1),
                     "direction_accuracy": round(100 * sum(sign(pr[k]) == sign(gt_change[k]) for k in tp) / len(tp), 1) if tp else "",
                     "magnitude_agreement": round(100 * sum(abs(pr[k]) == abs(gt_change[k]) for k in tp) / len(tp), 1) if tp else "",
                     "note": f"{len(gt_docs)} documents; model {a.model}" if m != "C1" else f"{len(gt_docs)} documents"})
    out = DATA / "results"; out.mkdir(exist_ok=True)
    cols = ["method", "pred_changes", "gt_changes", "TP", "FP", "FN", "change_precision", "change_recall", "change_F1",
            "direction_accuracy", "magnitude_agreement", "note"]
    with open(out / "experiment3_results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    with open(out / "experiment3_per_pair.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["document_id", "dimension", "gt_score", "C1", "C2", "Ours"])
        for k in sorted(set(gt_score) | set().union(*[set(p) for p in preds.values()])):
            w.writerow([k[0], k[1], gt_score.get(k, ""), *[preds[m].get(k, "") for m in ("C1", "C2", "Ours")]])
    for r in rows: print({k: r.get(k, "") for k in cols})

if __name__ == "__main__":
    main()
