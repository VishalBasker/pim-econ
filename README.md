# PIM-Econ: LLM-Based Policy Intelligence for International Student Mobility and Economic Impact

Data, prompts and code for the paper by Vishal Basker and Mayank Sharma (ITCSREC 2027).

PIM-Econ converts official student-policy documents from Australia, Canada, the UK and the US (2019-2025) into scored, evidence-grounded records, builds two policy indices (PROS and PCM), and answers policy questions with cited evidence.

## Where to find things

| Item in the paper | File |
|---|---|
| Policy documents with official URLs (17 used; 10 further candidates listed but not used, see `source_reliability`) | `data/policy_documents.csv` |
| Scoring rubric and extraction prompts (`PIM` and `BASIC`) | `scripts/extract_policies.py` |
| Question-answering prompt | `scripts/rag_experiment.py` |
| Document-comparison (C2) prompt | `scripts/experiment3.py` |
| Annotated ground truth (27 provisions, both annotators' labels) | `data/extraction_ground_truth.csv` |
| Extracted provisions, all three methods | `data/policy_annotations.csv` |
| Policy change events | `data/policy_changes.csv` |
| Country-year panel with PROS and PCM | `data/integrated_panel.csv` |
| Mobility and economic data | `data/student_mobility.csv`, `data/economic_indicators.csv`, `data/country_year_controls.csv` |
| Benchmark questions with reference answers | `data/rag_evaluation_questions.csv` |
| All 90 model answers with ratings | `data/rag_evaluation_results.csv` |
| Stored LLM responses for extraction and C2 | `data/raw/llm/` |
| Results reported in the paper | `data/results/` |

## Re-running

```
pip install -r requirements.txt
python scripts/score_experiment1.py          # Experiment 1
python scripts/experiment4.py                # Experiment 4, main models
python scripts/experiment4_extended.py       # sensitivity, leave-one-country-out, other outcomes
python scripts/experiment4_robustness.py     # small-sample robustness
```

These run from the files in this repository, with no API key.

`extract_policies.py`, `experiment3.py`, `make_rag_questions.py` and `rag_experiment.py` also need the text of the policy documents. The documents are not redistributed here: download them from the URLs in `data/policy_documents.csv` and save the text as `data/policy_docs/<COUNTRY>/<DOCUMENT_ID>.txt` (for example `data/policy_docs/GBR/GBR-03.txt`). New LLM calls need an API key in a local `.env` file, which must never be committed. `score_experiment2.py` reads the assessor's rating sheet, which is not included; the ratings are in `data/rag_evaluation_results.csv`.

## Notes

- Candidate labels and benchmark questions were drafted by an LLM (Claude) and verified by both annotators.
- Model: `claude-sonnet-5-5`. Its sampling temperature could not be set, so new runs may differ from the stored responses.
- Mobility indicators are defined differently in each country and should not be compared in levels.
- The source data remain under the terms of their original publishers.
