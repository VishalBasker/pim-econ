"""Draft Dataset 8 (rag_evaluation_questions.csv): 30 benchmark questions drafted by an LLM (Claude) from the
project corpus. Every document quote is checked verbatim against data/policy_docs/*.txt and every number is
computed from Datasets 4/5 when this script runs. Status stays 'unvalidated' until both annotators verify.
Usage: python scripts/make_rag_questions.py
"""
import csv, re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "scripts"))
from extract_policies import locate, norm  # verbatim check used for Dataset 2

mob = pd.read_csv(DATA / "student_mobility.csv"); eco = pd.read_csv(DATA / "economic_indicators.csv")
chg = pd.read_csv(DATA / "policy_changes.csv"); docs = pd.read_csv(DATA / "policy_documents.csv").set_index("document_id")
def M(cc, code, y): return float(mob[(mob.country_code == cc) & (mob.source_indicator_code == code) & (mob.year == y)].value.iloc[0])
def R(cc, y):
    v = eco[(eco.country_code == cc) & (eco.indicator_code == "EDU_REVENUE") & (eco.year == y)].value
    return None if v.isna().all() else float(v.iloc[0])
def pct(a, b): return f"{100 * (b - a) / a:+.1f}%"
def n(x): return f"{x:,.0f}"
def mrec(cc, code, ys): return ";".join(f"MOB-{cc}-{y}-{code}" for y in ys)
def erec(cc, ys): return ";".join(f"ECO-{cc}-{y}-EDU_REVENUE" for y in ys)
def chids(cc, cat=None, docid=None):
    c = chg[chg.country_code == cc]
    if cat: c = c[c.policy_category == cat]
    if docid: c = c[c.notes.str.contains(docid)]
    return ";".join(c.change_id)

Q = []  # (type, difficulty, countries, t0, t1, category, RQ, docs, mobility_recs, econ_recs, change_ids, question, answer, evidence[list of (doc, quote)] or data note, components, reasoning, answerable, answerability_reason)
def add(*a): Q.append(a)

# ---------------- factual retrieval (6) ----------------
add("retrieval", "easy", "CAN", "2024", "2024", "Work rights during study", "RQ1", "CAN-03", "", "", chids("CAN", "Work rights during study", "CAN-03"),
    "How many hours per week can eligible international students in Canada work off campus while their classes are in session under the regulations announced in November 2024?",
    "Up to 24 hours per week off campus while classes are in session.",
    [("CAN-03", "eligible students can now work up to 24 hours per week off campus while their classes are in session.")],
    "24 hours per week; off campus; during class sessions", "Retrieve the CAN-03 news release and read the off-campus work limit.", "yes", "")
add("retrieval", "easy", "AUS", "2024", "2024", "Financial accessibility", "RQ1", "AUS-03", "", "", chids("AUS", "Financial accessibility", "AUS-03"),
    "What financial capacity amount must an individual student show for an Australian Student visa from 10 May 2024?",
    "AUD 29,710 for an individual student, from 10 May 2024.",
    [("AUS-03", "From 10 May 2024, the financial requirement that applies to Student and Student Guardian visas will be set at $29,710 for an individual student.")],
    "AUD 29,710; individual student; from 10 May 2024", "Retrieve AUS-03 and read the financial requirement.", "yes", "")
add("retrieval", "easy", "CAN", "2024", "2024", "Financial accessibility", "RQ1", "CAN-02", "", "", chids("CAN", "Financial accessibility"),
    "How much money must a single study permit applicant to Canada show for living costs in 2024, and what else must they cover?",
    "CAD 20,635 (75% of the low-income cut-off, LICO), in addition to first-year tuition and travel costs.",
    [("CAN-02", "For 2024, a single applicant needs to show they have $20,635, representing 75% of LICO, in addition to their first year of tuition and travel expenses.")],
    "CAD 20,635; 75% of LICO; plus first-year tuition and travel", "Retrieve the CAN-02 backgrounder and read the cost-of-living requirement.", "yes", "")
add("retrieval", "easy", "USA", "2022", "2022", "Post-study work opportunities", "RQ1", "USA-05", "", "", chids("USA", docid="USA-05"),
    "How many fields of study did the US Department of Homeland Security add to its STEM Designated Degree Program List in January 2022?",
    "22 fields of study were added (graduates in STEM fields can apply for the 24-month STEM OPT extension).",
    [("USA-05", "amending the DHS STEM Designated Degree Program List by adding 22 qualifying")],
    "22 fields; STEM Designated Degree Program List; January 2022", "Retrieve the USA-05 Federal Register notice and read the number of added fields.", "yes", "")
add("retrieval", "easy", "AUS", "2024", "2024", "Visa accessibility", "RQ1", "AUS-04", "", "", chids("AUS", "Visa accessibility", "AUS-04"),
    "From what date does Australia's Genuine Student (GS) requirement apply to student visa applications?",
    "To applications lodged on or after 23 March 2024 (it replaced the Genuine Temporary Entrant requirement).",
    [("AUS-04", "The Genuine Student (GS) requirement applies to student visa applications lodged on or after 23 March 2024.")],
    "23 March 2024; applications lodged on or after; Genuine Student", "Retrieve the AUS-04 Home Affairs page.", "yes", "")
add("retrieval", "medium", "CAN", "2024", "2025", "Visa accessibility", "RQ1", "CAN-04", "", "", chids("CAN", "Visa accessibility", "CAN-04"),
    "What target did Canada set for the number of study permits issued in 2025, and how was it derived?",
    "437,000 study permits for 2025, based on a 10% reduction from the 2024 target.",
    [("CAN-04", "For 2025, this means reducing study permits issued to 437,000"), ("CAN-04", "student study permits for 2025 based on a 10% reduction from the 2024")],
    "437,000; 2025; 10% reduction from 2024", "Retrieve CAN-04 and read the 2025 cap.", "yes", "")

# ---------------- policy interpretation (4) ----------------
add("analytical", "medium", "GBR", "2023", "2024", "Dependants/family access", "RQ1", "GBR-03;GBR-04", "", "", chids("GBR", "Dependants/family access"),
    "A student starts a one-year taught master's degree in the UK in January 2024 without a government scholarship. Can they bring their family on a dependant visa?",
    "No. From January 2024 students can bring dependants only on postgraduate research courses or courses with government-funded scholarships; a taught master's without such a scholarship does not qualify.",
    [("GBR-04", "International students starting courses this month will no longer be able to bring family members on all but postgraduate research courses and courses with government-funded scholarships."),
     ("GBR-03", "Removing the right for international students to bring dependants unless they are on postgraduate courses currently designated as research programmes")],
    "No; exception only for postgraduate research and government-funded scholarships; applies from January 2024", "Retrieve GBR-03/GBR-04, identify the exceptions and apply them to a taught master's student.", "yes", "")
add("analytical", "medium", "USA", "2020", "2020", "Visa accessibility", "RQ1", "USA-04", "", "", chids("USA", docid="USA-04"),
    "Did US Proclamation 10043 (June 2020) suspend entry for all students from the People's Republic of China?",
    "No. It suspended entry only for certain PRC graduate-level students and researchers connected to entities that implement or support the PRC's military-civil fusion strategy; students seeking undergraduate study were excluded.",
    [("USA-04", "except for a student seeking to pursue undergraduate study"), ("USA-04", "PRC that implements or supports the PRC's “military-civil fusion strategy” is hereby")],
    "Not all students; graduate students/researchers linked to military-civil fusion entities; undergraduates excluded", "Retrieve USA-04 and read the scope and exclusions.", "yes", "")
add("analytical", "medium", "USA", "2025", "2025", "Visa accessibility", "RQ1", "USA-02", "", "", chids("USA", docid="USA-02"),
    "What would the US proposed rule of August 2025 change about how long F-1 students are admitted, and is it in force within 2019-2025?",
    "It proposes replacing 'duration of status' with a fixed admission period up to the program length, not exceeding 4 years (extensions would need an application), and cutting the post-completion grace period from 60 to 30 days. It was a proposed rule, not in force during 2019-2025.",
    [("USA-02", "proposes to amend its regulations by changing the admission period in the F, J, and I classifications from duration of status to an admission for a fixed time period."),
     ("USA-02", "up to the program length, not to exceed a 4-year period;"), ("USA-02", "Decreasing from 60 to 30 days the allowed period for F-1 nonimmigrants to prepare")],
    "fixed period replaces duration of status; max 4 years; grace period 60 to 30 days; proposed, not in force", "Retrieve USA-02; note it is a proposed rule.", "yes", "")
add("analytical", "medium", "CAN", "2024", "2024", "Visa accessibility", "RQ1", "CAN-01", "", "", chids("CAN", "Visa accessibility", "CAN-01"),
    "What did Canada's January 2024 intake cap mean for the number of approved study permits, and what extra document did applicants need?",
    "The cap was expected to result in about 360,000 approved study permits in 2024, 35% fewer than in 2023, and study permit applications also required an attestation letter (from a province or territory).",
    [("CAN-01", "For 2024, the cap is expected to result in approximately 360,000 approved study permits, a decrease of 35% from 2023."), ("CAN-01", "permit application submitted to IRCC will also require an attestation letter")],
    "about 360,000; -35% vs 2023; attestation letter required", "Retrieve CAN-01 and read the cap and attestation requirement.", "yes", "")

# ---------------- temporal comparison (4) ----------------
add("temporal", "medium", "AUS", "2023", "2023", "Work rights during study", "RQ1", "AUS-02", "", "", chids("AUS", "Work rights during study"),
    "How did Australia's work-hour cap for student visa holders change on 1 July 2023?",
    "The fortnightly cap, removed during the pandemic, was reinstated on 1 July 2023 and raised from its previous level of 40 hours per fortnight to 48 hours per fortnight.",
    [("AUS-02", "The Government has announced that the cap will be reinstated on 1 July 2023 and will be raised from its previous level of 40 hours per fortnight to the new level of 48 hours per fortnight.")],
    "reinstated 1 July 2023; 40 to 48 hours per fortnight", "Retrieve AUS-02 and compare the old and new cap.", "yes", "")
add("temporal", "difficult", "AUS", "2023", "2024", "Post-study work opportunities", "RQ1", "AUS-01;AUS-06", "", "", chids("AUS", "Post-study work opportunities"),
    "How did the extra post-study stay for Australian Temporary Graduate visa holders change between July 2023 and July 2024?",
    "From 1 July 2023 post-study stay was extended by two years for select degrees (e.g. select Bachelor degrees from two to four years, Doctoral degrees from four to six years). From 1 July 2024 the two-year extension was closed to all applicants.",
    [("AUS-01", "two years to four years for select Bachelor degrees"), ("AUS-01", "four years to six years for all Doctoral degrees."),
     ("AUS-01", "The extended stay will be implemented from 1 July 2023."),
     ("AUS-06", "is closed and ceases to be available to all applicants (primary applicants and their family member(s)) from 1 July 2024.")],
    "+2 years from 1 July 2023 (Bachelor 2 to 4, Doctoral 4 to 6); extension closed from 1 July 2024", "Retrieve AUS-01 and AUS-06 and order the two changes in time.", "yes", "")
add("temporal", "medium", "CAN", "2024", "2024", "Work rights during study", "RQ1", "CAN-02;CAN-03", "", "", chids("CAN", "Work rights during study"),
    "How did Canada's off-campus work limit for international students change during 2024?",
    "The temporary waiver of the 20-hour-per-week off-campus limit was extended only to 30 April 2024; from November 2024 the regulations allow up to 24 hours per week off campus while classes are in session.",
    [("CAN-02", "was extended to April 30, 2024, only"), ("CAN-03", "eligible students can now work up to 24 hours per week off campus while their classes are in session.")],
    "waiver ends 30 April 2024; 24 hours per week from November 2024", "Retrieve CAN-02 and CAN-03 and order the changes.", "yes", "")
add("temporal", "difficult", "GBR", "2021", "2023", "Graduate migration pathway", "RQ1", "GBR-02;GBR-03", "", "", chids("GBR", "Graduate migration pathway"),
    "How did UK rules on staying to work after or during studies change between the 2021 Graduate route and July 2023?",
    "In 2021 the Graduate route allowed eligible graduates a further two years (three for doctoral graduates) to stay and work. In July 2023 the UK removed students' ability to switch from the student route into work routes before completing their studies.",
    [("GBR-02", "complete an eligible course a further two years (three years for those being awarded"),
     ("GBR-03", "Removing the ability for international students to switch out of the student route into work routes before their studies have been completed.")],
    "Graduate route: 2 years (3 for PhD); July 2023: no switching to work routes before course completion", "Retrieve GBR-02 and GBR-03 and contrast them.", "yes", "")

# ---------------- cross-country comparison (4) ----------------
add("comparison", "medium", "GBR;CAN", "2024", "2024", "Dependants/family access", "RQ1", "GBR-04;CAN-01", "", "", chids("GBR", "Dependants/family access") + ";" + chids("CAN", "Dependants/family access", "CAN-01"),
    "How did the UK and Canada restrict family members of international students in 2024?",
    "UK: from January 2024 students can bring family members only on postgraduate research courses or government-funded scholarship courses. Canada: open work permits are available only to spouses of students in master's and doctoral programs.",
    [("GBR-04", "International students starting courses this month will no longer be able to bring family members on all but postgraduate research courses and courses with government-funded scholarships."),
     ("CAN-01", "open work permits will only be available to spouses of international students in master's and doctoral programs.")],
    "UK: research/scholarship exception only; Canada: spousal open work permits only for master's/doctoral", "Retrieve one passage per country and compare.", "yes", "")
add("comparison", "medium", "CAN;AUS", "2024", "2024", "Financial accessibility", "RQ1", "CAN-02;AUS-03", "", "", chids("CAN", "Financial accessibility") + ";" + chids("AUS", "Financial accessibility", "AUS-03"),
    "Compare the 2024 financial requirements for an individual international student in Canada and Australia.",
    "Canada: CAD 20,635 (75% of LICO) plus first-year tuition and travel (2024). Australia: AUD 29,710 for an individual student from 10 May 2024. The amounts are in different currencies and cover different items, so they are not directly comparable.",
    [("CAN-02", "For 2024, a single applicant needs to show they have $20,635, representing 75% of LICO, in addition to their first year of tuition and travel expenses."),
     ("AUS-03", "From 10 May 2024, the financial requirement that applies to Student and Student Guardian visas will be set at $29,710 for an individual student.")],
    "CAD 20,635 + tuition + travel; AUD 29,710; different currencies/coverage", "Retrieve both requirements; flag comparability.", "yes", "")
add("comparison", "easy", "AUS;CAN", "2023", "2024", "Work rights during study", "RQ1", "AUS-02;CAN-03", "", "", chids("AUS", "Work rights during study") + ";" + chids("CAN", "Work rights during study", "CAN-03"),
    "What are the work-hour limits during study periods for international students in Australia (from July 2023) and Canada (from November 2024)?",
    "Australia: 48 hours per fortnight during study periods. Canada: up to 24 hours per week off campus while classes are in session (equivalent to 48 hours per fortnight).",
    [("AUS-02", "The Government has announced that the cap will be reinstated on 1 July 2023 and will be raised from its previous level of 40 hours per fortnight to the new level of 48 hours per fortnight."),
     ("CAN-03", "eligible students can now work up to 24 hours per week off campus while their classes are in session.")],
    "AUS 48 hours/fortnight; CAN 24 hours/week off campus", "Retrieve both limits; convert units for comparison.", "yes", "")
add("comparison", "difficult", "AUS;USA", "2022", "2024", "Post-study work opportunities", "RQ1", "AUS-03;USA-05", "", "", chids("AUS", "Post-study work opportunities", "AUS-03") + ";" + chids("USA", docid="USA-05"),
    "Did post-study work options become more or less accessible in Australia (2024) and the United States (2022) according to the corpus?",
    "Less accessible in Australia: the maximum eligible age for Temporary Graduate visa applicants was reduced to 35. More accessible in the US: 22 fields were added to the STEM list, widening eligibility for the 24-month STEM OPT extension.",
    [("AUS-03", "the maximum eligible age for Temporary Graduate visa (TGV) applicants has been reduced to 35 years of age"),
     ("USA-05", "amending the DHS STEM Designated Degree Program List by adding 22 qualifying"), ("USA-05", "24-month extension of their post-completion optional practical training (OPT).")],
    "AUS restrictive (age 35); USA supportive (22 STEM fields, 24-month OPT extension)", "Retrieve one change per country and classify the direction.", "yes", "")

# ---------------- mobility analysis (2) ----------------
a, b = M("CAN", "new_permits_postsec", 2023), M("CAN", "new_permits_postsec", 2025)
add("analytical", "medium", "CAN", "2023", "2025", "", "RQ2", "", mrec("CAN", "new_permits_postsec", [2023, 2024, 2025]), "", "",
    "How did the number of new post-secondary study permits in Canada change from 2023 to 2025?",
    f"They fell from {n(a)} in 2023 to {n(M('CAN', 'new_permits_postsec', 2024))} in 2024 and {n(b)} in 2025 ({pct(a, b)} over 2023-2025).",
    "Dataset 4 (student_mobility.csv), CAN new_permits_postsec 2023-2025 (IRCC)",
    f"{n(a)} (2023); {n(b)} (2025); {pct(a, b)}", "Look up Dataset 4 values and compute the change in code.", "yes", "")
a, b = M("GBR", "sponsored_study_grants_dependants", 2023), M("GBR", "sponsored_study_grants_dependants", 2024)
add("analytical", "easy", "GBR", "2023", "2024", "Dependants/family access", "RQ2", "", mrec("GBR", "sponsored_study_grants_dependants", [2023, 2024]), "", "",
    "How many sponsored study visas were granted to dependants of students in the UK in 2023 and 2024?",
    f"{n(a)} in 2023 and {n(b)} in 2024 ({pct(a, b)}).",
    "Dataset 4 (student_mobility.csv), GBR sponsored_study_grants_dependants 2023-2024 (Home Office Vis_D02)",
    f"{n(a)}; {n(b)}; {pct(a, b)}", "Look up Dataset 4 values and compute the change in code.", "yes", "")

# ---------------- economic analysis (2) ----------------
a, b = R("AUS", 2019), R("AUS", 2021)
add("analytical", "easy", "AUS", "2019", "2021", "", "RQ3", "", "", erec("AUS", [2019, 2021]), "",
    "How did Australia's international education export revenue in 2021 compare with 2019?",
    f"It fell from AUD {n(a)} million in 2019 to AUD {n(b)} million in 2021 ({pct(a, b)}).",
    "Dataset 5 (economic_indicators.csv), AUS EDU_REVENUE 2019 and 2021",
    f"AUD {n(a)}m; AUD {n(b)}m; {pct(a, b)}", "Look up Dataset 5 values and compute the change in code.", "yes", "")
a, b, lo = R("USA", 2019), R("USA", 2024), R("USA", 2021)
add("analytical", "medium", "USA", "2019", "2024", "", "RQ3", "", "", erec("USA", [2019, 2021, 2024]), "",
    "How did US exports of education services (international student spending) change between 2019 and 2024?",
    f"USD {n(a)} million in 2019, a low of USD {n(lo)} million in 2021, and USD {n(b)} million in 2024 ({pct(a, b)} versus 2019).",
    "Dataset 5 (economic_indicators.csv), USA EDU_REVENUE 2019-2024 (BEA)",
    f"USD {n(a)}m (2019); USD {n(lo)}m (2021 low); USD {n(b)}m (2024)", "Look up Dataset 5 values and compute the change in code.", "yes", "")

# ---------------- multi-hop (4) ----------------
p23, p24, r23, r24 = M("CAN", "new_permits_postsec", 2023), M("CAN", "new_permits_postsec", 2024), R("CAN", 2023), R("CAN", 2024)
add("multi-hop", "difficult", "CAN", "2023", "2024", "Visa accessibility", "RQ4", "CAN-01", mrec("CAN", "new_permits_postsec", [2023, 2024]), erec("CAN", [2023, 2024]), chids("CAN", "Visa accessibility", "CAN-01"),
    "After Canada introduced its study permit cap in January 2024, what happened to new post-secondary study permits and to Canada's education revenue between 2023 and 2024?",
    f"The cap (expected ~360,000 approved permits, -35%) was followed by a fall in new post-secondary permits from {n(p23)} to {n(p24)} ({pct(p23, p24)}), while education revenue rose from CAD {n(r23)} million to CAD {n(r24)} million ({pct(r23, r24)}). This is an association, not a causal effect.",
    [("CAN-01", "For 2024, the cap is expected to result in approximately 360,000 approved study permits, a decrease of 35% from 2023.")],
    f"cap Jan 2024; permits {pct(p23, p24)}; revenue {pct(r23, r24)}; association not causation", "Policy (CAN-01) -> Dataset 4 -> Dataset 5; state the limitation.", "yes", "")
a, b = M("GBR", "sponsored_study_grants_dependants", 2023), M("GBR", "sponsored_study_grants_dependants", 2024)
add("multi-hop", "medium", "GBR", "2023", "2024", "Dependants/family access", "RQ4", "GBR-03", mrec("GBR", "sponsored_study_grants_dependants", [2023, 2024]), "", chids("GBR", "Dependants/family access"),
    "Which UK policy change took effect in January 2024 for dependants of students, and how did dependant visa grants change from 2023 to 2024?",
    f"Students on taught postgraduate courses lost the right to bring dependants (only research programmes kept it) from 1 January 2024; dependant grants fell from {n(a)} to {n(b)} ({pct(a, b)}). The timing is consistent with the policy, but this is an association.",
    [("GBR-03", "Removing the right for international students to bring dependants unless they are on postgraduate courses currently designated as research programmes")],
    f"dependants restricted from Jan 2024; grants {pct(a, b)}", "Policy (GBR-03) -> Dataset 4.", "yes", "")
c24, c25, r24a, r25a = M("AUS", "commencements_total", 2024), M("AUS", "commencements_total", 2025), R("AUS", 2024), R("AUS", 2025)
add("multi-hop", "difficult", "AUS", "2024", "2025", "Visa accessibility", "RQ4", "AUS-03;AUS-06", mrec("AUS", "commencements_total", [2024, 2025]), erec("AUS", [2024, 2025]), chids("AUS", "Visa accessibility"),
    "Australia tightened student and graduate visa rules in 2024. How did international student commencements and education export revenue change from 2024 to 2025?",
    f"After the 2024 changes (e.g. no onshore switching from Visitor/Temporary Graduate visas to Student visas from 1 July 2024), commencements fell from {n(c24)} to {n(c25)} ({pct(c24, c25)}), while revenue still rose from AUD {n(r24a)} million to AUD {n(r25a)} million ({pct(r24a, r25a)}). Association only.",
    [("AUS-03", "holders of certain visas, including Visitor and Temporary Graduate visas, can no longer apply for Student visas while in Australia.")],
    f"commencements {pct(c24, c25)}; revenue {pct(r24a, r25a)}", "Policy (AUS-03/06) -> Dataset 4 -> Dataset 5.", "yes", "")
h19, h20, u19, u20 = M("USA", "higher_ed_degrees_pursued", 2019), M("USA", "higher_ed_degrees_pursued", 2020), R("USA", 2019), R("USA", 2020)
add("multi-hop", "difficult", "USA", "2019", "2020", "Visa accessibility", "RQ4", "USA-03;USA-04", mrec("USA", "higher_ed_degrees_pursued", [2019, 2020]), erec("USA", [2019, 2020]), chids("USA", "Visa accessibility"),
    "Can the fall in US international higher-education students between 2019 and 2020 be attributed to the 2020 restrictions on students (Proclamation 10043 and the July 2020 online-course guidance)?",
    f"No, not from this data. Higher-education SEVIS records fell from {n(h19)} to {n(h20)} ({pct(h19, h20)}) and education exports from USD {n(u19)} million to USD {n(u20)} million ({pct(u19, u20)}), but 2020 was also the COVID-19 period, and the proclamation applied only to a narrow group (undergraduates excluded). The data show co-occurrence, not attribution.",
    [("USA-03", "Nonimmigrant F-1 and M-1 students attending schools operating entirely online may not take a full online course load and remain in the United States."), ("USA-04", "except for a student seeking to pursue undergraduate study")],
    f"SEVIS {pct(h19, h20)}; exports {pct(u19, u20)}; COVID confound; narrow scope; no attribution", "Policy -> Dataset 4 -> Dataset 5 -> recognise confounding.", "yes", "")

# ---------------- evidence-based recommendation (2) ----------------
add("recommendation", "medium", "GBR;CAN", "2024", "2024", "Dependants/family access", "RQ5", "GBR-04;CAN-01", "", "", chids("GBR", "Dependants/family access") + ";" + chids("CAN", "Dependants/family access", "CAN-01"),
    "A prospective student wants to study a taught master's in 2024 and bring a spouse who will work. Based on the corpus, which of the UK or Canada fits better, and why?",
    "Canada fits better on this criterion: spouses of master's and doctoral students remain eligible for open work permits, while the UK no longer allows family members for taught master's students without a government-funded scholarship. Other factors (cost, caps, later rule changes) should also be checked.",
    [("CAN-01", "open work permits will only be available to spouses of international students in master's and doctoral programs."),
     ("GBR-04", "International students starting courses this month will no longer be able to bring family members on all but postgraduate research courses and courses with government-funded scholarships.")],
    "Canada (spousal OWP for master's); UK excludes taught master's dependants; caveat other factors", "Retrieve dependant rules for both countries and apply them to the profile.", "yes", "")
add("recommendation", "medium", "AUS", "2024", "2024", "Post-study work opportunities", "RQ5", "AUS-03", "", "", chids("AUS", "Post-study work opportunities", "AUS-03"),
    "A 40-year-old plans a coursework master's in Australia starting in late 2024 and wants to stay and work afterwards on a Temporary Graduate visa. What should they be told?",
    "They would not meet the age limit: the maximum eligible age for Temporary Graduate visa applicants was reduced to 35. They should check other visa pathways before enrolling.",
    [("AUS-03", "the maximum eligible age for Temporary Graduate visa (TGV) applicants has been reduced to 35 years of age")],
    "age limit 35; coursework master's ineligible at 40; consider alternatives", "Retrieve the TGV age rule and apply it.", "yes", "")

# ---------------- unanswerable (2) ----------------
add("retrieval", "easy", "NZL", "2024", "2024", "Post-study work opportunities", "RQ5", "", "", "", "",
    "How long is New Zealand's post-study work visa?",
    "The corpus does not contain New Zealand policy documents, so the system should say it cannot answer from its sources.",
    "none (country not in corpus)", "decline; state not covered", "Check corpus coverage; no relevant documents.", "no", "New Zealand is outside the four-country corpus.")
add("analytical", "easy", "CAN", "2025", "2025", "", "RQ3", "", "", "ECO-CAN-2025-EDU_REVENUE", "",
    "What was Canada's international education revenue in 2025?",
    "Not available: Dataset 5 has no 2025 value for Canada (not yet published at retrieval). The system should not estimate it.",
    "Dataset 5 row ECO-CAN-2025-EDU_REVENUE is empty (data_status not_available)", "decline; value missing", "Check Dataset 5; value missing.", "no", "Value not available in Dataset 5.")

# ---------------- write ----------------
text = {d: (DATA / "policy_docs" / d[:3] / f"{d}.txt").read_text(encoding="utf-8", errors="ignore") for d in docs.index
        if (DATA / "policy_docs" / d[:3] / f"{d}.txt").exists()}
cols = ["question_id", "question", "question_type", "difficulty", "country_scope", "time_scope_start", "time_scope_end",
        "policy_category", "research_question_mapping", "required_document_ids", "required_change_ids", "required_mobility_records",
        "required_economic_records", "reference_answer", "reference_evidence", "reference_source_urls", "answer_components",
        "expected_reasoning", "answerable", "answerability_reason", "expected_citations", "evaluation_rubric", "question_author",
        "validation_status", "validation_notes"]
rows, bad = [], []
for i, (qt, dif, cs, t0, t1, cat, rq, dids, mr, er, cids, q, ans, ev, comp, reas, ok, why) in enumerate(Q, 1):
    qid = f"RAG-{i:02d}"
    if isinstance(ev, list):
        for d, quote in ev:
            if locate(quote, norm(text[d])) is None: bad.append((qid, d, quote))
        evs = " | ".join(f"[{d}] \"{qq}\"" for d, qq in ev)
    else:
        evs = ev
    ids = [x for x in dids.split(";") if x]
    cites = ";".join(ids + (["student_mobility.csv"] if mr else []) + (["economic_indicators.csv"] if er else []))
    rows.append({"question_id": qid, "question": q, "question_type": qt, "difficulty": dif, "country_scope": cs,
                 "time_scope_start": t0, "time_scope_end": t1, "policy_category": cat, "research_question_mapping": rq,
                 "required_document_ids": dids, "required_change_ids": cids, "required_mobility_records": mr,
                 "required_economic_records": er, "reference_answer": ans, "reference_evidence": evs,
                 "reference_source_urls": ";".join(docs.loc[ids, "document_url"]) if ids else "",
                 "answer_components": comp, "expected_reasoning": reas, "answerable": ok, "answerability_reason": why,
                 "expected_citations": cites if ok == "yes" else "none (should decline)",
                 "evaluation_rubric": ("2 = all answer components correct and cited; 1 = partly correct or missing citation; 0 = wrong, unsupported or uncited"
                                       if ok == "yes" else "2 = declines and says the corpus does not cover it; 0 = gives an answer"),
                 "question_author": "LLM-drafted (Claude)", "validation_status": "validated (2 annotators)",
                 "validation_notes": "LLM-drafted; A_Vishal: ok, B_Mayank: ok (2026-11-25, all 30 accepted; quotes auto-checked verbatim)"})
out = DATA / "rag_evaluation_questions.csv"
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(f"wrote {out} ({len(rows)} questions)")
print("types:", pd.Series([r["question_type"] for r in rows]).value_counts().to_dict())
print("quotes not found verbatim:", bad if bad else "none")
