"""Experiment 2: evidence-grounded policy question answering (Dataset 8 -> Dataset 10).

Systems (same LLM, same answer prompt, different context):
  A     no retrieval: the question only.
  B     document retrieval: top-k policy-document chunks (BM25).
  Ours  document chunks + structured policy-change records (Dataset 3, BM25) + mobility and economic data
        tables for the countries named in the question (Datasets 4/5; all changes computed in code, not by the LLM).
Retrieval: BM25 over 1,200-character chunks with 200-character overlap (no embedding model; lexical retrieval).

Automatic measures (scored here; human ratings are added by score_experiment2.py):
  evidence coverage  = share of the question's required sources (documents, datasets) present in the context
  citation precision = share of the answer's citations that point to a required source
  citation recall    = share of required sources the answer cites
  abstention         = for unanswerable questions, whether the answer declines
Usage:
  python scripts/rag_experiment.py --dry      build the index and show retrieval only (no API calls)
  python scripts/rag_experiment.py            run all systems (cached), write Dataset 10 and the rating sheets
"""
import argparse, csv, json, math, random, re, sys, datetime
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "scripts"))
from extract_policies import load_env, call_llm  # noqa: E402

MODEL_DEFAULT = "claude-sonnet-5-5"; TOP_K = 6; CHUNK = 1200; OVERLAP = 200; PROMPT_VERSION = "rag-v1"
CACHE = DATA / "raw" / "llm"
STOP = set("the a an of to in and or for on at by with from is are was were be been this that these those it its as "
           "what which who how did does do can could would should their there than then into after before about".split())
COUNTRY = {"CAN": r"\bcanad", "GBR": r"\buk\b|united kingdom|britain|british", "AUS": r"australia",
           "USA": r"\bus\b|\bu\.s\.|united states|american"}

def toks(s): return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP and len(t) > 1]

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(toks(d)) for d in docs]; self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(self.len); self.k1, self.b = k1, b
        df = Counter(w for t in self.tf for w in t); N = len(docs)
        self.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    def top(self, q, k):
        qt = toks(q); sc = []
        for i, tf in enumerate(self.tf):
            s = sum(self.idf.get(w, 0) * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)) for w in qt if w in tf)
            sc.append((s, i))
        return [(i, round(s, 3)) for s, i in sorted(sc, reverse=True)[:k] if s > 0]

def build():
    docs = pd.read_csv(DATA / "policy_documents.csv", dtype=str)
    docs = docs[docs.source_reliability.str.startswith("official source, retrieved", na=False)]
    chunks = []
    for d in docs.document_id:
        t = re.sub(r"\s+", " ", (DATA / "policy_docs" / d[:3] / f"{d}.txt").read_text(encoding="utf-8", errors="ignore"))
        for j, s in enumerate(range(0, max(len(t) - OVERLAP, 1), CHUNK - OVERLAP)):
            chunks.append({"id": f"{d}-c{j:03d}", "doc": d, "text": t[s:s + CHUNK]})
    ch = pd.read_csv(DATA / "policy_changes.csv", dtype=str).fillna("")
    recs = []
    for _, r in ch.iterrows():
        recs.append({"id": r.change_id, "docs": r.notes.split(";")[0].replace("documents: ", "").split(";") if r.notes.startswith("documents:") else [r.document_id],
                     "text": (f"{r.change_id} | {r.country} | {r.policy_category} | effective {r.effective_date or 'not in force'}"
                              f"{' (ended ' + r.end_date + ')' if r.end_date else ''} | direction {r.change_direction}, score {r.change_score} | "
                              f"{r.change_title} | before: {r.previous_provision[:200]} | after: {r.new_provision[:200]} | sources: {r.notes.split(';')[0]}")})
    return docs, chunks, recs

def data_tables(countries):
    mob = pd.read_csv(DATA / "student_mobility.csv"); eco = pd.read_csv(DATA / "economic_indicators.csv")
    out = []
    for cc in countries:
        m = mob[mob.country_code == cc].pivot_table(index=["indicator_name", "unit"], columns="year", values="value")
        lines = [f"[DATA:student_mobility] {cc} student mobility (Dataset 4; national definitions, not comparable across countries)"]
        for (name, unit), row in m.iterrows():
            vals = [(y, v) for y, v in row.items() if pd.notna(v)]
            ch = "; ".join(f"{y0}->{y1}: {100 * (v1 - v0) / v0:+.1f}%" for (y0, v0), (y1, v1) in zip(vals, vals[1:]))
            lines.append(f"  {name} ({unit}): " + ", ".join(f"{y}: {v:,.0f}" for y, v in vals) + f" | year-on-year: {ch}")
        e = eco[(eco.country_code == cc) & eco.indicator_code.isin(["EDU_REVENUE", "NY.GDP.MKTP.KD.ZG", "SL.UEM.TOTL.ZS", "FP.CPI.TOTL.ZG"])]
        lines.append(f"[DATA:economic_indicators] {cc} economic indicators (Dataset 5)")
        for (code, name), g in e.groupby(["indicator_code", "indicator_name"]):
            unit = g.unit.dropna().iloc[0] if g.unit.notna().any() else ""
            vals = ", ".join(f"{int(r.year)}: {'n/a (not available)' if pd.isna(r.value) else f'{r.value:,.2f}'}" for _, r in g.sort_values("year").iterrows())
            lines.append(f"  {name} ({unit}): {vals}")
        out.append("\n".join(lines))
    return "\n\n".join(out)

ANSWER = """You are a policy analyst answering questions about international student policy, mobility and economic data
for Australia, Canada, the United Kingdom and the United States (2019-2025).
{context_rule}
Answer in at most 150 words. Give the key facts first, then any needed caveat (e.g. association is not causation).
Cite every factual claim with the source label in square brackets, e.g. [CAN-03], [CHG-CAN-006], [DATA:student_mobility],
[DATA:economic_indicators]. Do not invent sources. If the information needed is not available, say so plainly and do not guess.
{context}
QUESTION: {question}
ANSWER:"""
RULE_A = "Answer from your own knowledge. Cite official sources only if you are sure they exist."
RULE_C = "Use ONLY the sources below. Each source starts with its label."

def context_for(system, q, chunks, bm_c, recs, bm_r):
    if system == "A": return "", [], [], []
    hits = bm_c.top(q, TOP_K)
    parts = [f"[{chunks[i]['doc']}] (chunk {chunks[i]['id']}): {chunks[i]['text']}" for i, _ in hits]
    ids = [chunks[i]["id"] for i, _ in hits]; scores = [s for _, s in hits]; docs = [chunks[i]["doc"] for i, _ in hits]
    if system == "Ours":
        rh = bm_r.top(q, TOP_K)
        parts += [f"[{recs[i]['id']}] structured change record: {recs[i]['text']}" for i, _ in rh]
        ids += [recs[i]["id"] for i, _ in rh]; scores += [s for _, s in rh]
        docs += [d for i, _ in rh for d in recs[i]["docs"]]
        cc = [c for c, pat in COUNTRY.items() if re.search(pat, q.lower())]
        if cc:
            parts.append(data_tables(cc)); ids += [f"DATA:{c}" for c in cc]; docs += ["DATA:student_mobility", "DATA:economic_indicators"]
    return "\n\nSOURCES:\n" + "\n\n".join(parts) + "\n", ids, scores, docs

def required(r):
    req = [d for d in str(r.required_document_ids).split(";") if d and d != "nan"]
    if str(r.required_mobility_records) not in ("", "nan"): req.append("DATA:student_mobility")
    if str(r.required_economic_records) not in ("", "nan"): req.append("DATA:economic_indicators")
    return req

DECLINE = re.compile(r"not (available|covered|included|contain|present|in the (provided )?sources)|no (information|data|source)|"
                     r"(cannot|can't|can not) (answer|determine|give|provide|be determined)|(does|do|don't|doesn't) not? ?(contain|include|cover|provide|say|mention)|"
                     r"don't say|doesn't say|do not (have|contain|include|say|mention)|unable to|isn't (available|covered)|outside the scope|won't guess", re.I)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default=MODEL_DEFAULT); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    docs, chunks, recs = build(); bm_c = BM25([c["text"] for c in chunks]); bm_r = BM25([r["text"] for r in recs])
    chg_docs = {r["id"]: r["docs"] for r in recs}
    qs = pd.read_csv(DATA / "rag_evaluation_questions.csv", dtype=str)
    print(f"index: {len(chunks)} document chunks, {len(recs)} change records; {len(qs)} questions")
    if a.dry:
        for _, r in qs.iterrows():
            _, ids, _, d = context_for("Ours", r.question, chunks, bm_c, recs, bm_r)
            req = required(r); cov = sum(x in set(d) for x in req) / len(req) if req else None
            print(f"{r.question_id} required {req} | coverage {cov} | top chunks {[i for i in ids if '-c' in i][:4]}")
        return
    keys = load_env(); rows = []
    for _, r in qs.iterrows():
        for system in ["A", "B", "Ours"]:
            ctx, ids, scores, d = context_for(system, r.question, chunks, bm_c, recs, bm_r)
            cache = CACHE / a.model / "rag" / system / f"{r.question_id}.json"
            if cache.exists():
                c = json.loads(cache.read_text(encoding="utf-8"))
            else:
                prompt = ANSWER.format(context_rule=RULE_A if system == "A" else RULE_C, context=ctx, question=r.question)
                ans, ver = call_llm(prompt, a.model, keys, json_mode=False)
                c = {"question_id": r.question_id, "system": system, "model_version": ver, "answer": ans.strip(),
                     "prompt_chars": len(prompt), "created": datetime.datetime.now().isoformat()}
                cache.parent.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps(c, indent=2), encoding="utf-8")
                print(f"  {system:4s} {r.question_id}")
            ans = c["answer"]
            cites = sorted(set(re.findall(r"\[([A-Z]{3}-\d{2}|CHG-[A-Z]{3}-\d{3}|DATA:[a-z_]+)\]", ans)))
            # a citation is valid only if that source label was actually given to the model
            valid = [x for x in cites if f"[{x}]" in ctx]
            cited_src = set()
            for x in valid: cited_src |= set(chg_docs.get(x, [x]))
            req = required(r); ok = r.answerable == "yes"
            cov = (sum(x in set(d) for x in req) / len(req)) if req else ""
            prec = (sum(any(s in req for s in chg_docs.get(x, [x])) for x in valid) / len(cites)) if (ok and cites) else ("" if not ok else 0.0)
            rec = (sum(x in cited_src for x in req) / len(req)) if (ok and req) else ""
            rows.append({"result_id": f"RES-{system}-{r.question_id}", "question_id": r.question_id, "experiment_id": "EXP2",
                         "experiment_name": "Evidence-grounded policy QA", "model_name": a.model, "model_version": c["model_version"],
                         "retrieval_configuration": {"A": "none", "B": "documents", "Ours": "documents+change records+data tables"}[system],
                         "retrieval_method": "" if system == "A" else "BM25", "embedding_model": "none (lexical BM25)", "reranker": "none",
                         "top_k": "" if system == "A" else TOP_K, "temperature": "model default (not settable)", "prompt_version": PROMPT_VERSION,
                         "experiment_timestamp": c["created"], "retrieved_document_ids": ";".join(dict.fromkeys(d)),
                         "retrieved_chunk_ids": ";".join(ids), "retrieved_evidence": ctx[:30000], "retrieval_scores": ";".join(map(str, scores)),
                         "generated_answer": ans, "cited_sources": ";".join(cites), "invalid_citations": ";".join(x for x in cites if x not in valid), "answerable": r.answerable,
                         "evidence_coverage": cov if system != "A" else 0.0, "citation_precision": prec, "citation_recall": rec,
                         "abstained": int(bool(DECLINE.search(ans))), "system": system})
    out = DATA / "rag_evaluation_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")
    # blind rating sheets: same shuffled order for both raters, system hidden
    df = pd.DataFrame(rows).merge(qs[["question_id", "question", "reference_answer", "answerable"]], on=["question_id", "answerable"])
    random.seed(2027); order = list(range(len(df))); random.shuffle(order); df = df.iloc[order].reset_index(drop=True)
    df["item"] = [f"ITEM-{i + 1:03d}" for i in range(len(df))]
    df[["item", "result_id", "system"]].to_csv(DATA / "labelling" / "rating_key_DO_NOT_OPEN.csv", index=False)
    for who in ["A_vishal", "B_mayank"]:
        sheet = df[["item", "question", "reference_answer", "generated_answer"]].copy()
        sheet["correctness (1-5)"] = ""; sheet["reasoning quality (1-5)"] = ""; sheet["unsupported claim? (y/n)"] = ""; sheet["comment"] = ""
        with pd.ExcelWriter(DATA / "labelling" / f"rate_answers_{who}.xlsx", engine="openpyxl") as w:
            sheet.to_excel(w, index=False, sheet_name="rate")
            ws = w.sheets["rate"]
            from openpyxl.styles import Alignment
            for col, width in zip("ABCDEFGH", [10, 45, 50, 70, 12, 12, 12, 30]): ws.column_dimensions[col].width = width
            for row in ws.iter_rows(min_row=2):
                for cell in row: cell.alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = "E2"
    print("rating sheets: data/labelling/rate_answers_A_vishal.xlsx, rate_answers_B_mayank.xlsx")
    s = pd.DataFrame(rows)
    for col in ["evidence_coverage", "citation_precision", "citation_recall"]: s[col] = pd.to_numeric(s[col], errors="coerce")
    ans_ = s[s.answerable == "yes"].groupby("system")[["evidence_coverage", "citation_precision", "citation_recall"]].mean().mul(100).round(1)
    abst = s[s.answerable == "no"].groupby("system").abstained.mean().mul(100).round(1).rename("abstention_on_unanswerable_%")
    print(ans_.join(abst).reindex(["A", "B", "Ours"]).to_string())

if __name__ == "__main__":
    main()
