"""Build Dataset 3 (policy_changes.csv) and Dataset 9 (integrated_panel.csv) from the PIM-Econ extractions.

Rules (fixed in advance; report them in the paper):
  1. Input provisions: method llm_pim_econ, one model, category in the six dimensions, evidence verified verbatim.
  2. Date of a provision: its extracted effective date; if empty, the document's effective date (Dataset 1).
     If neither exists the provision is treated as NOT IN FORCE (e.g. a proposed rule) and kept in Dataset 3
     with change_status 'not in force', but excluded from the policy index.
  3. Change event = all provisions with the same country, dimension and effective date (this merges the same
     change reported by several documents). Event score = median of the provision scores, rounded.
  4. Policy state: x[i,c,t] = clip(sum of event scores in dimension i effective in years <= t, -2, +2),
     with every dimension set to 0 in the reference period before 2019 (the index measures change from the
     2019 baseline, not absolute openness).
  5. PROS = mean of the six x (equal weights); dPROS = PROS_t - PROS_{t-1}; PCM = sqrt(mean((x_t - x_{t-1})^2)).
     For 2019 the previous year is the baseline (all zeros).
Usage: python scripts/build_panel.py [--model claude-sonnet-5-5]
"""
import argparse, math, statistics
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CATS = ["Financial accessibility", "Visa accessibility", "Work rights during study",
        "Post-study work opportunities", "Graduate migration pathway", "Dependants/family access"]
SHORT = dict(zip(CATS, ["financial", "visa", "work", "poststudy", "migration", "dependants"]))
YEARS = list(range(2019, 2026))
COUNTRIES = {"AUS": "Australia", "CAN": "Canada", "GBR": "United Kingdom", "USA": "United States"}
# primary mobility indicator per country (most comparable available: higher-education level where possible)
PRIMARY = {"AUS": "enrolments_higher_ed", "CAN": "new_permits_postsec",
           "GBR": "study_visa_grants_higher_ed", "USA": "higher_ed_degrees_pursued"}

# Documented end dates for changes that were reversed (event matched on country, document, dimension).
# The policy index counts an event only in years where it was still in force at year end.
END_DATES = {("USA", "USA-03", "Visa accessibility"): ("2020-07-14",
    "rescinded 14 July 2020: DHS agreed in the Harvard/MIT hearing (D. Mass.) to rescind the 6 July guidance, the 7 July "
    "FAQs and all implementing guidance; ICE reverted to its March 2020 guidance (AILA Doc. No. 20070830)")}

# Same change reported again by a later document whose provision has no date of its own (checked by hand).
DUPLICATES = {("GBR", "GBR-04", "Graduate migration pathway"): ("2023-07-17",
    "GBR-04 (Jan 2024 news release) restates the ban on switching out of the student route before course "
    "completion announced in GBR-03 (HC 1496, effective 17 July 2023)")}

def pubdate(docs, d):
    """Publication date; if only a year is recorded, use the document's effective date (else 1 July of that year)."""
    v = str(docs.at[d, "publication_date"])
    return v if len(v) == 10 else (iso(docs.at[d, "effective_date"]) or f"{v[:4]}-07-01")

def iso(s):
    s = "" if pd.isna(s) else str(s).strip()
    return s if len(s) == 10 and s[4] == "-" else ""

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="claude-sonnet-5-5"); a = ap.parse_args()
    ann = pd.read_csv(DATA / "policy_annotations.csv", dtype=str)
    docs = pd.read_csv(DATA / "policy_documents.csv", dtype=str).set_index("document_id")
    p = ann[(ann.annotation_source == "llm_pim_econ") & (ann.model_name == a.model) &
            (ann.policy_category.isin(CATS)) & (ann.validation_status == "evidence_verified")].copy()
    p["policy_score"] = p.policy_score.astype(float).astype(int)
    p["date"] = [iso(e) or iso(docs.at[d, "effective_date"]) for e, d in zip(p.effective_date, p.document_id)]
    p["date_source"] = ["provision" if iso(e) else ("document" if dt else "none") for e, dt in zip(p.effective_date, p.date)]

    # ---------- de-duplication (checked by hand; listed explicitly) ----------
    p["merged_note"] = ""
    for (cc, doc, cat), (to_date, why) in DUPLICATES.items():
        idx = p[(p.country_code == cc) & (p.document_id == doc) & (p.policy_category == cat) & (p.date_source == "document")].index
        if len(idx):
            p.loc[idx, "merged_note"] = f"merged into change dated {to_date}: {why}"; p.loc[idx, "date"] = to_date
            print(f"  merged {cc} {doc} {cat} into change dated {to_date}")

    # ---------- Dataset 3: change events ----------
    ev = []
    for (cc, cat, date), g in p.groupby(["country_code", "policy_category", "date"], sort=True):
        sc = round(statistics.median(g.policy_score)); signs = {(s > 0) - (s < 0) for s in g.policy_score if s}
        d0 = g.document_id.iloc[0]
        end, end_note = "", ""
        for (ecc, edoc, ecat), (edate, enote) in END_DATES.items():
            if ecc == cc and ecat == cat and edoc in set(g.document_id): end, end_note = edate, enote
        in_force = bool(date) and int(date[:4]) <= 2025
        off = docs[(docs.country_code == cc) & docs.source_reliability.str.startswith("official source, retrieved", na=False)].copy()
        off["publication_date"] = [pubdate(docs, x) for x in off.index]
        prev = off[off.publication_date < pubdate(docs, d0)]
        ev.append({
            "country": COUNTRIES[cc], "country_code": cc, "document_id": d0,
            "previous_document_id": prev.sort_values("publication_date").index[-1] if len(prev) else "",
            "annotation_id": ";".join(g.annotation_id), "policy_category": cat, "policy_subcategory": "",
            "change_title": g.provision_title.iloc[0], "change_description": " | ".join(g.policy_provision.fillna("")),
            "previous_provision": " | ".join(g.previous_policy_value.dropna()), "new_provision": " | ".join(g.current_policy_value.dropna()),
            "previous_value": g.previous_policy_value.dropna().iloc[0] if g.previous_policy_value.notna().any() else "",
            "new_value": g.current_policy_value.dropna().iloc[0] if g.current_policy_value.notna().any() else "",
            "announcement_date": g.policy_announcement_date.dropna().min() if g.policy_announcement_date.notna().any() else docs.at[d0, "publication_date"],
            "effective_date": date, "end_date": end,
            "change_type": "Restriction" if sc < 0 else ("Relaxation" if sc > 0 else "Clarification"),
            "change_direction": "mixed" if len(signs) > 1 else ("restrictive" if sc < 0 else "supportive" if sc > 0 else "neutral"),
            "change_score": sc, "change_magnitude": abs(sc),
            "affected_population": " | ".join(g.affected_population.dropna().unique()),
            "expected_policy_impact": " | ".join(g.score_reason.dropna()),
            "evidence_previous": "", "evidence_new": " | ".join(g.evidence_text.dropna()),
            "source_url_previous": docs.at[prev.sort_values("publication_date").index[-1], "document_url"] if len(prev) else "",
            "source_url_new": ";".join(docs.loc[sorted(g.document_id.unique()), "document_url"]),
            "source_authority": docs.at[d0, "issuing_authority"],
            "verification_status": "partially verified",
            "annotator_id": f"pipeline:{a.model}",
            "notes": (f"documents: {';'.join(sorted(g.document_id.unique()))}; {len(g)} provisions; provision scores "
                      f"{' '.join(map(str, g.policy_score))}; date from {','.join(sorted(g.date_source.unique()))}; "
                      f"{'in force' if in_force else 'NOT IN FORCE in 2019-2025 (no effective date or after 2025); excluded from PROS'}; "
                      "change_type derived from score sign; evidence verified verbatim, score not human-verified unless in Dataset 7"
                      + (f"; {end_note}" if end_note else "") + "".join(f"; {m}" for m in g.merged_note.unique() if m)),
            "_in_force": in_force, "_year": int(date[:4]) if date else None, "_end_year": int(end[:4]) if end else None, "_docs": set(g.document_id)})
    ev = pd.DataFrame(ev).sort_values(["country_code", "effective_date", "policy_category"], na_position="last")
    ev.insert(0, "change_id", [f"CHG-{c}-{i:03d}" for c, i in zip(ev.country_code, ev.groupby("country_code").cumcount() + 1)])
    ev.drop(columns=["_in_force", "_year", "_end_year", "_docs"]).to_csv(DATA / "policy_changes.csv", index=False)

    # ---------- policy state, PROS, PCM ----------
    live = ev[ev._in_force]
    state = {}
    for cc in COUNTRIES:
        for t in YEARS:
            for cat in CATS:
                act = live[(live.country_code == cc) & (live.policy_category == cat) & (live._year <= t)]
                act = act[act._end_year.isna() | (act._end_year > t)]   # ended changes stop counting from their end year
                s = act.change_score.sum()
                state[cc, t, cat] = max(-2, min(2, int(s)))

    # ---------- Dataset 9: panel ----------
    mob = pd.read_csv(DATA / "student_mobility.csv")
    ctl = pd.read_csv(DATA / "country_year_controls.csv").set_index(["country_code", "year"])
    eco = pd.read_csv(DATA / "economic_indicators.csv")
    rev = eco[eco.indicator_code == "EDU_REVENUE"].set_index(["country_code", "year"])
    def mv(cc, t, code):
        r = mob[(mob.country_code == cc) & (mob.year == t) & (mob.source_indicator_code == code)]
        return (r.value.iloc[0], r) if len(r) else (None, r)
    def first(cc, t, codes):
        for c in codes:
            v, _ = mv(cc, t, c)
            if v is not None: return v
        return None
    rows = []
    for cc, name in COUNTRIES.items():
        for t in YEARS:
            x = [state[cc, t, c] for c in CATS]
            xp = [state[cc, t - 1, c] for c in CATS] if t > YEARS[0] else [0] * 6
            pros = sum(x) / 6; pros_p = sum(xp) / 6
            pcm = math.sqrt(sum((u - v) ** 2 for u, v in zip(x, xp)) / 6)
            yev = ev[(ev.country_code == cc) & (ev._year == t) & ev._in_force]
            prim, pr = mv(cc, t, PRIMARY[cc])
            c = ctl.loc[(cc, t)]
            rv = rev.loc[(cc, t)] if (cc, t) in rev.index else None
            r = {"country": name, "country_code": cc, "year": t, "record_id": f"PANEL-{cc}-{t}"}
            for cat, v in zip(CATS, x): r[f"pros_{SHORT[cat]}"] = v
            r.update({"pros": round(pros, 4), "delta_pros": round(pros - pros_p, 4), "pcm": round(pcm, 4),
                      "policy_event_count": len(yev), "restrictive_event_count": int((yev.change_score < 0).sum()),
                      "supportive_event_count": int((yev.change_score > 0).sum()),
                      "policy_document_count": len(set().union(*yev._docs)) if len(yev) else 0,
                      "mobility_primary": prim, "mobility_primary_name": pr.indicator_name.iloc[0] if len(pr) else "",
                      "mobility_primary_unit": pr.unit.iloc[0] if len(pr) else "",
                      "mobility_primary_type": pr.measurement_type.iloc[0] if len(pr) else "",
                      "mobility_enrolment": first(cc, t, ["enrolments_higher_ed", "enrolments_total", "higher_ed_degrees_pursued", "active_f1_m1_records"]),
                      "mobility_new_enrolment": first(cc, t, ["commencements_higher_ed", "commencements_total"]),
                      "mobility_visa_applications": None,
                      "mobility_visa_grants": first(cc, t, ["study_visa_grants_higher_ed", "sponsored_study_grants_main"]),
                      "mobility_arrivals": None,
                      "mobility_permits": first(cc, t, ["new_permits_postsec", "new_permits_total"]),
                      "mobility_source": pr.data_source.iloc[0] if len(pr) else "",
                      "mobility_comparability_flag": "national definition; not directly comparable across countries",
                      "gdp_current": c.gdp_current, "gdp_constant": c.gdp_constant, "gdp_growth_pct": c.gdp_growth_pct,
                      "gdp_per_capita": c.gdp_per_capita, "employment_rate": c.employment_rate,
                      "unemployment_rate": c.unemployment_rate, "youth_unemployment_rate": c.youth_unemployment_rate,
                      "inflation_pct": c.inflation_pct,
                      "education_revenue": None if rv is None or pd.isna(rv.value) else rv.value,
                      "education_revenue_unit": "" if rv is None or pd.isna(rv.value) else rv.unit,
                      "higher_education_expenditure": c.higher_education_expenditure, "graduate_employment_rate": None,
                      "exchange_rate": c.exchange_rate, "population": c.population_total,
                      "working_age_population": c.population_aged_15_64, "population_growth_pct": c.population_growth_pct,
                      "higher_education_enrolment": c.higher_education_enrolment, "covid_period": c.covid_period})
            miss = [k for k in ["mobility_primary", "education_revenue", "inflation_pct", "gdp_growth_pct", "exchange_rate"]
                    if r[k] is None or (isinstance(r[k], float) and math.isnan(r[k]))]
            r["economic_data_coverage"] = "complete" if not {"education_revenue", "inflation_pct", "gdp_growth_pct"} & set(miss) else "partial"
            r["mobility_data_coverage"] = "complete" if r["mobility_primary"] is not None else "missing"
            r["data_coverage_flag"] = "complete" if not miss else ("insufficient" if "mobility_primary" in miss else "partial")
            r["missing_data_notes"] = ("missing: " + ";".join(miss) + "; " if miss else "") + \
                "higher_education_enrolment not available (SE.TER.ENRL empty); PROS measures change from 2019 baseline"
            r["source_count"] = 3 + (rv is not None and not pd.isna(rv.value))  # policy, mobility, WDI (+ revenue source)
            rows.append(r)
    order = ["country", "country_code", "year", "record_id", "data_coverage_flag", "missing_data_notes", "source_count",
             "pros_financial", "pros_visa", "pros_work", "pros_poststudy", "pros_migration", "pros_dependants", "pros",
             "delta_pros", "pcm", "policy_event_count", "restrictive_event_count", "supportive_event_count",
             "policy_document_count", "mobility_primary", "mobility_primary_name", "mobility_primary_unit",
             "mobility_primary_type", "mobility_enrolment", "mobility_new_enrolment", "mobility_visa_applications",
             "mobility_visa_grants", "mobility_arrivals", "mobility_permits", "mobility_source",
             "mobility_comparability_flag", "gdp_current", "gdp_constant", "gdp_growth_pct", "gdp_per_capita",
             "employment_rate", "unemployment_rate", "youth_unemployment_rate", "inflation_pct", "education_revenue",
             "education_revenue_unit", "higher_education_expenditure", "graduate_employment_rate", "exchange_rate",
             "population", "working_age_population", "population_growth_pct", "higher_education_enrolment",
             "covid_period", "economic_data_coverage", "mobility_data_coverage"]
    panel = pd.DataFrame(rows)[order]
    panel.to_csv(DATA / "integrated_panel.csv", index=False)
    print(f"Dataset 3: {len(ev)} change events ({int(ev._in_force.sum())} in force 2019-2025) -> data/policy_changes.csv")
    print(f"Dataset 9: {len(panel)} country-years, {len(order)} columns -> data/integrated_panel.csv\n")
    print(panel[["country_code", "year"] + [f"pros_{v}" for v in SHORT.values()] + ["pros", "delta_pros", "pcm", "policy_event_count"]].to_string(index=False))

if __name__ == "__main__":
    main()
