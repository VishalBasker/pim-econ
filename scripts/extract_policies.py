"""PIM-Econ policy extraction -> data/policy_annotations.csv (Dataset 2).

Three methods (Experiment 1):
  rule_based        keyword/pattern baseline (no LLM)
  llm_basic_prompt  LLM with a short, unconstrained prompt
  llm_pim_econ      LLM with the PIM-Econ schema, scoring rubric and evidence requirement

Usage (from C:\\Projects\\cvpr):
  python scripts\\extract_policies.py --list-models          # check which Gemini models your key can use
  python scripts\\extract_policies.py --methods rule_based   # no API needed
  python scripts\\extract_policies.py                        # all three methods
  python scripts\\extract_policies.py --model gemini-2.5-flash --docs GBR-01,CAN-01

API key: put a line  GEMINI_API_KEY=your_key  in C:\\Projects\\cvpr\\.env   (never share or commit this file)
LLM responses are cached in data/raw/llm/<method>/<doc>.json, so re-running skips finished documents.
"""
import argparse, csv, datetime, json, os, re, sys, time, unicodedata, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "raw" / "llm"
OUT = DATA / "policy_annotations.csv"
PROMPT_VERSION = {"llm_basic_prompt": "basic-v1", "llm_pim_econ": "pim-econ-v1", "rule_based": "rules-v1"}
MAX_CHARS = 120_000          # longer documents are truncated (recorded in validation_notes)
SLEEP_BETWEEN_CALLS = 7      # seconds; keeps under free-tier requests-per-minute limits

CATS = ["Financial accessibility", "Visa accessibility", "Work rights during study",
        "Post-study work opportunities", "Graduate migration pathway", "Dependants/family access"]
DIRS = ["restrictive", "supportive", "neutral", "mixed"]

COLS = ["annotation_id","document_id","country","country_code","policy_category","policy_subcategory","provision_id",
 "provision_title","policy_provision","evidence_text","evidence_start","evidence_end","page_number","previous_policy_value",
 "current_policy_value","policy_direction","policy_score","score_reason","affected_population","impact_type",
 "financial_impact_type","mobility_impact_type","policy_announcement_date","effective_date","annotation_source",
 "model_name","annotation_prompt_version","annotator_id","confidence_score","validation_status","validation_notes","annotation_date"]

# ---------------------------------------------------------------- helpers
def norm(s):
    s = unicodedata.normalize("NFKC", s or "").replace("\u00ad", "")
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")):
        s = s.replace(a, b)
    s = re.sub(r"-\s*\n\s*", "-", s)
    return re.sub(r"\s+", " ", s).strip()

def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"'))
    return {"gemini": os.environ.get("GEMINI_API_KEY"), "anthropic": os.environ.get("ANTHROPIC_API_KEY")}

def load_docs(only=None):
    docs = []
    for r in csv.DictReader(open(DATA / "policy_documents.csv", encoding="utf-8")):
        if not r["source_reliability"].startswith("official source, retrieved"):
            continue
        if only and r["document_id"] not in only:
            continue
        p = DATA / "policy_docs" / r["country_code"] / f"{r['document_id']}.txt"
        if not p.exists():
            print("  ! missing text file", p); continue
        r["_text"] = norm(p.read_text(encoding="utf-8", errors="ignore"))
        docs.append(r)
    return docs

def locate(evidence, text):
    e = norm(evidence).lower()
    if len(e) < 15:
        return None
    i = text.lower().find(e)
    return (i, i + len(e)) if i >= 0 else None

# ---------------------------------------------------------------- Gemini
def gemini(prompt, model, key, retries=5, json_mode=True):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": ({"temperature": 0, "responseMimeType": "application/json"} if json_mode else {"temperature": 0})}).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                out = json.load(r)
            return out["candidates"][0]["content"]["parts"][0]["text"], out.get("modelVersion", model)
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:1000]
            if e.code in (429, 500, 503) and attempt < retries - 1:
                wait = 30 * (attempt + 1)
                try: reason = json.loads(msg).get("error", {}).get("message", msg)
                except Exception: reason = msg
                print(f"\n    HTTP {e.code}: {reason[:200]}\n    retrying in {wait}s"); time.sleep(wait); continue
            raise SystemExit(f"Gemini API error {e.code}: {msg}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(15); continue
            raise SystemExit(f"Network error: {e}")

def claude(prompt, model, key, retries=5, json_mode=True):
    body = json.dumps({"model": model, "max_tokens": 8000,
                       "messages": [{"role": "user", "content": prompt + ("\n\nReturn ONLY the JSON object, with no other text." if json_mode else "")}]}).encode()
    hdr = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers=hdr)
            with urllib.request.urlopen(req, timeout=300) as r:
                out = json.load(r)
            text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
            if not json_mode: return text, out.get("model", model)
            i, j = text.find("{"), text.rfind("}")
            return (text[i:j + 1] if i >= 0 and j > i else text), out.get("model", model)
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:1000]
            if e.code in (429, 500, 529) and attempt < retries - 1:
                wait = 30 * (attempt + 1); print(f"\n    HTTP {e.code}: {msg[:200]}\n    retrying in {wait}s"); time.sleep(wait); continue
            raise SystemExit(f"Claude API error {e.code}: {msg}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(15); continue
            raise SystemExit(f"Network error: {e}")

def call_llm(prompt, model, keys, retries=5, json_mode=True):
    if model.startswith("claude"):
        if not keys.get("anthropic"): raise SystemExit("No ANTHROPIC_API_KEY found in .env")
        return claude(prompt, model, keys["anthropic"], retries, json_mode)
    if not keys.get("gemini"): raise SystemExit("No GEMINI_API_KEY found in .env")
    return gemini(prompt, model, keys["gemini"], retries, json_mode)

def list_models(key):
    with urllib.request.urlopen(f"https://generativelanguage.googleapis.com/v1beta/models?key={key}", timeout=60) as r:
        for m in json.load(r).get("models", []):
            if "generateContent" in m.get("supportedGenerationMethods", []):
                print(m["name"].replace("models/", ""))

# ---------------------------------------------------------------- prompts
BASIC = """Read the following government policy document about international students.
List the policy changes it contains. For each change give: the policy category, whether it is restrictive or supportive,
a score from -2 to 2, and the effective date if stated.
Return JSON: {{"provisions": [{{"policy_category": str, "provision_title": str, "policy_direction": str, "policy_score": int, "effective_date": str}}]}}

DOCUMENT ({doc_id}, {country}):
{text}"""

PIM = """You are annotating official government policy documents for a research dataset on international student mobility.
Extract every provision in the document that changes conditions for international students, and map each to EXACTLY ONE of these six policy dimensions:
1. Financial accessibility - funds/savings requirements, fees, costs
2. Visa accessibility - eligibility, caps, entry, genuineness tests, application rules, institution changes
3. Work rights during study - hours or conditions of work while studying
4. Post-study work opportunities - post-graduation work visas/permits, their length and eligibility
5. Graduate migration pathway - routes from study/graduate visas to skilled work or permanent residence, switching to work routes
6. Dependants/family access - spouses, partners, children

If one provision affects two dimensions, output it twice (once per dimension). If the document does not address a dimension, output nothing for it.

SCORING (effect on international students compared with the rule immediately before):
+2 strongly supportive: major new entitlement or large expansion
+1 moderately supportive: modest expansion or easing
 0 neutral: addresses the dimension but no meaningful effect (procedural, clarification)
-1 moderately restrictive: new requirement, higher cost or threshold
-2 strongly restrictive: removes an entitlement or imposes a hard limit (cap, ban)
policy_direction: restrictive (<0), supportive (>0), neutral (0), mixed (both effects within the dimension; give the dominant score).

RULES:
- evidence_text MUST be copied word-for-word from the document (one or two consecutive sentences). Never paraphrase it.
- Use only information stated in the document. If a value or date is not stated, use an empty string "". Do not guess.
- Dates in YYYY-MM-DD; use "" if the document gives no exact date.
- confidence_score: your certainty about the annotation from 0.0 to 1.0 (separate from policy_score).
- If the document is a proposal that is not yet in force, say so in score_reason.

Return JSON exactly in this form:
{{"provisions": [{{
 "policy_category": one of the six names above,
 "policy_subcategory": str, "provision_title": str, "policy_provision": str (one-sentence structured interpretation),
 "evidence_text": str (exact quote), "previous_policy_value": str, "current_policy_value": str,
 "policy_direction": "restrictive"|"supportive"|"neutral"|"mixed", "policy_score": -2|-1|0|1|2, "score_reason": str,
 "affected_population": str, "impact_type": "direct"|"indirect"|"conditional",
 "financial_impact_type": str, "mobility_impact_type": "entry"|"retention"|"enrolment"|"departure"|"",
 "policy_announcement_date": str, "effective_date": str, "confidence_score": float
}}]}}

DOCUMENT ({doc_id}, {country}, issued by {authority}, published {pub}):
{text}"""

# ---------------------------------------------------------------- rule-based baseline
KW = {
 "Financial accessibility": ["financial requirement","financial capacity","maintenance funds","cost-of-living","cost of living","tuition","funds","$"],
 "Visa accessibility": ["study permit","student visa","cap","attestation","genuine","entry","admission","letter of acceptance","online course"],
 "Work rights during study": ["hours per week","hours per fortnight","work off campus","off-campus","work hours","working hours"],
 "Post-study work opportunities": ["post-graduation work permit","pgwp","graduate route","temporary graduate","optional practical training","opt","post-study work","grace period"],
 "Graduate migration pathway": ["permanent residence","permanent residency","switch","skilled work","subclass 476","pathway"],
 "Dependants/family access": ["dependant","dependent","spouse","family member","partner","children"],
}
NEG = ["no longer","cap ","decrease","reduc","remov","restrict","suspend","closed","ceases","ban","limit","must apply","increase in the financial","raised"]
POS = ["extend","expan","eligible","increase from","raised from","up to 24","new route","additional","allow","will be able"]
DATE = re.compile(r"\b(\d{1,2}) (January|February|March|April|May|June|July|August|September|October|November|December) (20\d\d)\b|\b(January|February|March|April|May|June|July|August|September|October|November|December) (\d{1,2}), (20\d\d)\b")
MON = {m: i for i, m in enumerate(["January","February","March","April","May","June","July","August","September","October","November","December"], 1)}

def rule_based(doc):
    text = doc["_text"]; sents = re.split(r"(?<=[.;])\s+", text); out = []
    for cat, kws in KW.items():
        hits = [s for s in sents if 40 < len(s) < 600 and any(k in s.lower() for k in kws)]
        if len(hits) < 2:
            continue
        best = max(hits, key=lambda s: sum(k in s.lower() for k in NEG + POS))
        neg = sum(s.lower().count(k) for s in hits for k in NEG); pos = sum(s.lower().count(k) for s in hits for k in POS)
        score = -1 if neg > pos else (1 if pos > neg else 0)
        m = DATE.search(best); eff = ""
        if m:
            g = m.groups()
            eff = f"{g[2]}-{MON[g[1]]:02d}-{int(g[0]):02d}" if g[0] else f"{g[5]}-{MON[g[3]]:02d}-{int(g[4]):02d}"
        out.append({"policy_category": cat, "provision_title": f"{cat} (keyword match)", "evidence_text": best[:500],
                    "policy_direction": {-1: "restrictive", 1: "supportive", 0: "neutral"}[score], "policy_score": score,
                    "score_reason": f"keyword counts: restrictive={neg}, supportive={pos}", "effective_date": eff, "confidence_score": ""})
    return out

# ---------------------------------------------------------------- validation (Pydantic if available)
try:
    from pydantic import BaseModel, field_validator
    class Provision(BaseModel):
        policy_category: str
        policy_score: int
        policy_direction: str = ""
        @field_validator("policy_category")
        @classmethod
        def _cat(cls, v):
            if v not in CATS: raise ValueError(f"unknown category {v!r}")
            return v
        @field_validator("policy_score")
        @classmethod
        def _score(cls, v):
            if v not in (-2, -1, 0, 1, 2): raise ValueError(f"score out of range {v}")
            return v
    def schema_check(p):
        try:
            Provision(**{k: p.get(k) for k in ("policy_category", "policy_score", "policy_direction") if p.get(k) is not None}); return []
        except Exception as e:
            return [str(e).splitlines()[1] if len(str(e).splitlines()) > 1 else str(e)]
    VALIDATOR = "pydantic"
except ImportError:
    def schema_check(p):
        errs = []
        if p.get("policy_category") not in CATS: errs.append(f"unknown category {p.get('policy_category')!r}")
        try:
            if int(p.get("policy_score")) not in (-2, -1, 0, 1, 2): errs.append("score out of range")
        except (TypeError, ValueError): errs.append("score not an integer")
        return errs
    VALIDATOR = "manual"

# ---------------------------------------------------------------- main
def parse_provisions(raw):
    """Parse the model's JSON. If the closing ']}' is missing, close it (complete objects only) and flag it."""
    try:
        return json.loads(raw).get("provisions", []), False
    except json.JSONDecodeError:
        for tail in ("]}", "}]}", "]}}"):
            try:
                provs = json.loads(raw + tail).get("provisions", [])
                print(f"    ! JSON was missing its closing brackets; repaired ({len(provs)} complete provisions kept)")
                return provs, True
            except json.JSONDecodeError:
                pass
        print("    ! could not parse JSON response"); return [], False

def run_llm(method, doc, model, key):
    cache = CACHE / model / method / f"{doc['document_id']}.json"
    if cache.exists():
        c = json.loads(cache.read_text(encoding="utf-8")); return c["provisions"], c["model_version"], c["truncated"], True
    text = doc["_text"]; truncated = len(text) > MAX_CHARS; text = text[:MAX_CHARS]
    tpl = BASIC if method == "llm_basic_prompt" else PIM
    prompt = tpl.format(doc_id=doc["document_id"], country=doc["country"], authority=doc["issuing_authority"],
                        pub=doc["publication_date"], text=text)
    raw, version = call_llm(prompt, model, key)
    provs, repaired = parse_provisions(raw)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"document_id": doc["document_id"], "method": method, "model": model, "model_version": version,
                                 "prompt_version": PROMPT_VERSION[method], "truncated": truncated, "raw_response": raw,
                                 "provisions": provs, "json_repaired": repaired, "created": datetime.datetime.now().isoformat()}, indent=2), encoding="utf-8")
    return provs, version, truncated, False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.6-flash")
    ap.add_argument("--methods", default="rule_based,llm_basic_prompt,llm_pim_econ")
    ap.add_argument("--docs", default="")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--ping", action="store_true", help="send a tiny test request to the model")
    a = ap.parse_args()
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    key = load_env()
    if a.list_models:
        if not key["gemini"]: sys.exit("No GEMINI_API_KEY found in .env")
        list_models(key["gemini"]); return
    if a.ping:
        out, ver = call_llm('Reply with the JSON {"status": "ok"}', a.model, key, retries=1)
        print("model:", ver, "| response:", out); return
    need = "anthropic" if a.model.startswith("claude") else "gemini"
    if any(m.startswith("llm") for m in methods) and not key[need]:
        sys.exit(f"No {'ANTHROPIC' if need == 'anthropic' else 'GEMINI'}_API_KEY found in C:\\Projects\\cvpr\\.env")
    docs = load_docs(set(a.docs.split(",")) if a.docs else None)
    print(f"{len(docs)} documents, methods: {methods}, model: {a.model}, validator: {VALIDATOR}")

    existing = [r for r in csv.DictReader(open(OUT, encoding="utf-8"))] if OUT.exists() else []
    redo = {(d["document_id"], m) for d in docs for m in methods}
    rows = [r for r in existing if (r["document_id"], r["annotation_source"]) not in redo]
    today = datetime.date.today().isoformat()

    for m in methods:
        for d in docs:
            print(f"  {m:17s} {d['document_id']}", end=" ", flush=True)
            if m == "rule_based":
                provs, version, trunc, cached = rule_based(d), "", False, False
            else:
                provs, version, trunc, cached = run_llm(m, d, a.model, key)
            print(f"-> {len(provs)} provisions{' (cached)' if cached else ''}")
            for i, p in enumerate(provs, 1):
                errs = schema_check(p)
                notes = []
                loc = locate(p.get("evidence_text", ""), d["_text"]) if p.get("evidence_text") else None
                if p.get("evidence_text") and not loc: notes.append("evidence not found verbatim in document")
                if not p.get("evidence_text"): notes.append("no evidence provided")
                if trunc: notes.append(f"document truncated to first {MAX_CHARS} characters")
                status = "schema_invalid" if errs else ("evidence_verified" if loc else "evidence_unverified")
                rows.append({
                    "annotation_id": f"ANN-{m}-{d['document_id']}-{i:02d}", "document_id": d["document_id"],
                    "country": d["country"], "country_code": d["country_code"],
                    "policy_category": p.get("policy_category", ""), "policy_subcategory": p.get("policy_subcategory", ""),
                    "provision_id": f"{d['document_id']}-P{i:02d}", "provision_title": p.get("provision_title", ""),
                    "policy_provision": p.get("policy_provision", ""), "evidence_text": p.get("evidence_text", ""),
                    "evidence_start": loc[0] if loc else "", "evidence_end": loc[1] if loc else "", "page_number": "",
                    "previous_policy_value": p.get("previous_policy_value", ""), "current_policy_value": p.get("current_policy_value", ""),
                    "policy_direction": p.get("policy_direction", ""), "policy_score": p.get("policy_score", ""),
                    "score_reason": p.get("score_reason", ""), "affected_population": p.get("affected_population", ""),
                    "impact_type": p.get("impact_type", ""), "financial_impact_type": p.get("financial_impact_type", ""),
                    "mobility_impact_type": p.get("mobility_impact_type", ""),
                    "policy_announcement_date": p.get("policy_announcement_date", ""), "effective_date": p.get("effective_date", ""),
                    "annotation_source": m, "model_name": "" if m == "rule_based" else version,
                    "annotation_prompt_version": PROMPT_VERSION[m], "annotator_id": "pipeline",
                    "confidence_score": p.get("confidence_score", ""), "validation_status": status,
                    "validation_notes": "; ".join(errs + notes), "annotation_date": today})
            if m != "rule_based" and not cached:
                time.sleep(SLEEP_BETWEEN_CALLS)

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {OUT} ({len(rows)} rows)")
    for m in methods:
        mr = [r for r in rows if r["annotation_source"] == m]
        ok = sum(r["validation_status"] == "evidence_verified" for r in mr)
        print(f"  {m:17s} {len(mr):3d} provisions, evidence verified: {ok}")

if __name__ == "__main__":
    main()
