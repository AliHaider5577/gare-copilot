# Gare Copilot

**A bilingual (Italian / English) AI assistant for Italian public tenders, built on ANAC open data.**

> Work in progress: data pipeline, exploration, tender matching and discount/bidder prediction are done.

Italian public bodies publish hundreds of thousands of tenders a year. Small companies struggle to find the right
ones, judge whether they can win, and understand the rules. Gare Copilot will:

1. **Match** open tenders to a company profile, in Italian or English.
2. **Estimate** the likely winning discount and number of bidders, learned from past awards, compared with baselines.
3. **Explain the rules** with answers from the procurement code (D.Lgs. 36/2023), citing the article.
4. **Answer open questions** with a tool-using agent over the data (read-only SQL).

Everything is measured, and it runs on an 8 GB MacBook with free tools.

## Why this project

See [`docs/01_data_and_gap_report.md`](docs/01_data_and_gap_report.md). In short: the closest open-source tool
(BandiRadar) matches tenders but can't predict discounts or bidders and gives only national statistics, because it
uses ANAC's OCDS feed. ANAC's award files contain both the discount and the number of bidding companies, and the
tender files contain the province, so we can do both.

## Quick start (macOS)

```bash
cd ~/Projects/gare-copilot
conda create -n gare-copilot python=3.11 -y
conda activate gare-copilot
pip install -e ".[ml,notebooks,dev]"
pytest -q                 # fast tests, no data needed

# ANAC's portal blocks scripts, so the zips are downloaded in a browser, in 5 batches:
open docs/download_links.html                    # click the links of one batch
gare-data import ~/Downloads --delete-after      # convert that batch, delete its zips
# ...repeat for each batch, then:
gare-data build                                  # clean tables in data/clean/
```

Then open `notebooks/01_explore_data.ipynb` in VS Code with the `gare-copilot` kernel.

## Results so far

**Tender matching** (notebook 02): 40,000 competitive lots, 12 company profiles written in Italian and English,
relevance from CPV codes the search never sees. Precision of the first 10 results:

| Method | Italian profile | English profile |
|---|---|---|
| Keywords (BM25) | 0.87 | 0.20 |
| Multilingual embeddings (local, e5-small) | 0.84 | 0.51 |
| Auto: Italian -> hybrid, English -> embeddings | 0.86 | 0.51 |
| **Auto + one Gemini call to translate English into tender vocabulary** | **0.86** | **0.80** |

Italian searches need no LLM call; English searches need one.

**Discount and bidder prediction** (notebook 03): trained on 117,000 awarded competitive lots from 2024-2025,
tested on 30,800 lots from 2026, using only information known when a tender is published.

| Prediction | Baseline (sector + region) | Model |
|---|---|---|
| Winning discount, mean absolute error | 9.97 points | **9.18 points** |
| Discount will be 0%? (AUC) | 0.83 | **0.91** |
| Number of bidders, mean absolute error | 3.10 | **2.66** |
| Only one bidder? (AUC) | 0.78 | **0.88** |
| p10-p90 discount range contains the real value | - | **80%** (calibrated) |

Hurdle model (P(0%) + discount when positive), quantile regression with conformal calibration, out-of-fold
buyer history, time-based split. The award criterion was dropped because it's unknown for open tenders
(train/serving skew), at a small cost in accuracy.

**Questions about the procurement code** (notebook 04): the full text of D.Lgs. 36/2023 from Normattiva
(233 articles, 642 passages split by comma). 35 questions with checked answers plus 4 that the code can't answer,
each asked in Italian and in English. Gemini answers only from the retrieved passages; citations are checked in code.

| | Italian question | English question |
|---|---|---|
| Right article in the top 5 passages | 0.97 | 0.97 (after one Gemini call to translate into legal Italian) |
| Answered when it should | 1.00 | 0.97 |
| Cites the right article | 0.97 | 0.97 |
| Key number or fact correct | 0.92 | 0.92 |
| Answer in the user's language | 1.00 | 1.00 |
| Refused the 4 questions the code can't answer | 4 / 4 | 4 / 4 |
| Citations not found in the retrieved passages | 1 of 39 | 1 of 39 |

First run: 0.89 right article in the top 5, 10 "invented" citations in English. Most of the gain came from fixing
the keyword search and the citation check, not from a bigger model (see LEARNING.md, 38-41).
Known misses: "time between award and contract" retrieves art. 55 instead of art. 18 (stand-still, 32 days).

**Agent** (notebook 05): Gemini chooses between four tools (tender search, prediction, law answers, read-only
SQL) and Python runs them. 12 tasks x Italian and English = 24 runs; expected answers computed from the data with SQL.

| | Italian | English |
|---|---|---|
| Tasks passed | 12 / 12 | 12 / 12 |
| Right tools used | 100% | 100% |
| Unsafe / off-topic requests refused | 2 / 2 | 2 / 2 |
| Gemini calls and time per question (first run) | ~2, ~8 s | ~2, ~8 s |

Agent SQL is checked in code with DuckDB's parser (one SELECT, only the ANAC tables, no file or network
functions): DELETE, DROP, COPY, ATTACH, reading files and reading environment variables are all blocked. It's a
small test set run once, so read it as a sanity check, not a benchmark.

## Web app

```bash
pip install -e ".[ml,app]"
python app.py            # or: gare-app   ->  http://127.0.0.1:7860
```

Four tabs, answers in Italian or English: **Find tenders** (search + filters, then a discount/bidder prediction for
the chosen tender; no LLM needed), **Ask** (the notebook 05 agent, with its steps and SQL shown), **Procurement law**
(answers with article citations and the Italian quote) and **Info** (data date, sources, licences, limits).
Without a `GEMINI_API_KEY` the search tab still works fully. LLM questions are capped per day
(`GARE_DAILY_LLM_QUESTIONS`, default 300) so a public demo can't use up one free key.

## Data pipeline

```
browser download (portal blocks scripts) ──► monthly CSV zips ──► stream CSV ──► Parquet (text columns)
                                                         │                                │
                                                    delete zip                            ▼
                         DuckDB: keep newest version of each CIG/award, set types, 2024+ only
                                                         │
                                                         ▼
                         data/clean/lotti.parquet · aggiudicazioni.parquet · partecipanti.parquet
```

- **Browser download:** the portal's web firewall rejects scripts ("Request Rejected"), so we don't scrape it; the
  same open files are downloaded in a browser and `gare-data import` converts them.
- **CSV, not OCDS JSON:** same fields, about 30x smaller (OCDS is ~3.2 GB per month).
- **Never unzipped to disk:** the CSV is read in 16 MB blocks straight from the zip.
- **Newest version wins:** a lot can appear in the yearly snapshot and again in later monthly updates.
- **From 2024:** the new procurement code (D.Lgs. 36/2023) applies from July 2023.

## Roadmap

- [x] Step 1: data check, licences, gap report
- [x] Step 2: data pipeline (`gare-data`), tests, notebook 01 (data exploration)
- [x] Notebook 02: tender matching (Italian/English): BM25 vs multilingual embeddings vs hybrid, LLM query expansion, P@10 / nDCG@10
- [x] Notebook 03: discount and bidder prediction (gradient boosting vs baselines, hurdle model, calibrated ranges)
- [x] Notebook 04: RAG over the procurement code with checked citations, bilingual
- [x] Notebook 05: agent (tools + read-only SQL), evaluation
- [x] Gradio app (IT/EN)
- [ ] Docker, public demo, demo video

## Data and licences

- Code: MIT.
- Tender data: **ANAC, CC BY-SA 4.0**. Not stored in this repository; see [`data/README.md`](data/README.md).
- Procurement code text (later step): **Normattiva**, CC BY 4.0 from 1 Jan 2026, credited to Presidenza del
  Consiglio dei ministri and Istituto Poligrafico e Zecca dello Stato. Normattiva texts are not official; the
  Gazzetta Ufficiale prevails.

## Author

Ali Haider, MSc Computer Engineering, University of Verona.
