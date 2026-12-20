# Gare Copilot

**An Italian / English AI assistant for companies bidding on Italian public tenders, built on ANAC open data.**

[![Live demo](https://img.shields.io/badge/Live_demo-gare--copilot.streamlit.app-FF4B4B?logo=streamlit&logoColor=white)](https://gare-copilot.streamlit.app/)
[![tests](https://github.com/AliHaider5577/gare-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/AliHaider5577/gare-copilot/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Data: CC BY-SA 4.0](https://img.shields.io/badge/data-CC_BY--SA_4.0-lightgrey)](https://huggingface.co/datasets/AliHaider5577/gare-copilot-demo-data)

**Full write-up with results and FAQ:** [learnaiwithali.com/projects/gare-copilot](https://learnaiwithali.com/projects/gare-copilot/)

Italian public bodies publish hundreds of thousands of tenders a year. A small company has three questions:
*which tenders fit us, can we win, and what do the rules say?* Gare Copilot answers all three, in Italian or English:

| | What it does | How |
|---|---|---|
| 🔎 **Find tenders** | Open tenders that match what a company does, with region, type and value filters | Keyword search (BM25) + local multilingual embeddings |
| 📈 **Predict** | Winning discount (as a range) and number of competitors for a tender | Gradient boosting trained on 117,000 past awards, calibrated ranges |
| ⚖️ **The law** | Answers from the procurement code (D.Lgs. 36/2023), citing the article and quoting the Italian text | Retrieval + Gemini, citations checked in code |
| 💬 **Ask** | Any mix of the above, plus statistics on 3.9M tender lots | A tool-using agent with read-only SQL |

**Try it:** [gare-copilot.streamlit.app](https://gare-copilot.streamlit.app/) (it may take a minute to wake up).

![Search open tenders and predict the winning discount](docs/images/search_prediction.png)

## Results

Every part is measured against a baseline on held-out data. Full details and charts are in the [notebooks](notebooks/).

**Tender search** ([notebook 02](notebooks/02_matching.ipynb)). Precision of the first 10 results, 12 company
profiles, relevance from sector codes the search never sees:

| Method | Italian profile | English profile |
|---|---|---|
| Keywords (BM25) | 0.87 | 0.20 |
| Multilingual embeddings (local) | 0.84 | 0.51 |
| **Routed by language + one Gemini call to turn English into tender vocabulary** | **0.86** | **0.80** |

<img src="docs/images/search_precision.png" alt="Precision of the first 10 search results by method, Italian and English profiles" width="720">

**Discount and bidder prediction** ([notebook 03](notebooks/03_prediction.ipynb)). Trained on 2024-2025 awards,
tested on 30,800 tenders from 2026, using only what is known when a tender is published:

| | Baseline (sector + region) | Model |
|---|---|---|
| Winning discount, mean absolute error | 9.97 points | **9.18 points** |
| Discount will be 0%? (AUC) | 0.83 | **0.91** |
| Number of bidders, mean absolute error | 3.10 | **2.66** |
| Only one bidder? (AUC) | 0.78 | **0.88** |
| p10-p90 range contains the real discount | - | **80%** (calibrated) |

<img src="docs/images/prediction.png" alt="Prediction errors and AUC compared with a sector and region baseline on 2026 tenders" width="720">

**Procurement law Q&A** ([notebook 04](notebooks/04_law_rag.ipynb)). 35 questions with checked answers plus 4 that
the code can't answer, each in Italian and English:

| | Italian | English |
|---|---|---|
| Right article in the top 5 passages | 0.97 | 0.97 |
| Cites the right article | 0.97 | 0.97 |
| Key number correct | 0.92 | 0.92 |
| Refused questions the code can't answer | 4 / 4 | 4 / 4 |

**Agent** ([notebook 05](notebooks/05_agent.ipynb)). 12 tasks in both languages, expected answers computed from the
data with SQL: **24 / 24 passed**, right tools every time, both unsafe/off-topic requests refused, about 2 Gemini
calls and 8 seconds per question. A small test set: a sanity check, not a benchmark.

<img src="docs/images/app_agent.webp" alt="The agent answering in English: best open school canteen tender in Lombardy and its expected discount" width="720">

## How it works

```mermaid
flowchart LR
    A[ANAC open data<br/>3.9M lots 2024-2026] -->|gare-data import / build| B[(DuckDB + Parquet)]
    L[Normattiva<br/>D.Lgs. 36/2023] -->|gare-data law| R[Law passages<br/>by comma]
    B --> S[Search<br/>BM25 + e5 embeddings]
    B --> P[Prediction models<br/>scikit-learn]
    R --> Q[Law RAG<br/>checked citations]
    B --> SQL[Read-only SQL<br/>with a guard]
    S & P & Q & SQL --> AG[Agent<br/>Gemini picks the tool]
    S & P & Q & AG --> UI[Streamlit / Gradio app<br/>Italian or English]
```

Things worth noting, with the story behind each in [LEARNING.md](LEARNING.md):

- **No leakage in predictions.** Features use only what is known at publication; buyer history is computed out of
  fold; the split is by time (train on the past, test on 2026). The award criterion looked useful but isn't known
  for open tenders, so it was dropped.
- **Honest ranges.** A hurdle model handles the 0% discounts, and conformal calibration widens the p10-p90 range
  until it holds 80% of real discounts on recent tenders.
- **Citations checked in code, not trusted.** Every article the model cites must be one it was given; questions
  outside the code must be refused.
- **Safety in code, not in the prompt.** The agent's SQL is parsed by DuckDB before it runs: one SELECT, only the
  ANAC tables, no file, network or settings functions. DELETE, DROP, COPY, ATTACH, file reads and reading the API key
  are all blocked, and tests prove it.
- **The LLM only where it's needed.** Italian search and all predictions need no LLM. Every LLM call is cached, and a
  public demo has a daily cap.
- **Privacy in the public demo.** The list of bidding companies (names, tax codes, some of them sole traders) is left
  out of the published data.
- **71 tests and CI**, including the app pages (run headless) and checks on real data before spending API calls.

## Run it yourself

```bash
git clone https://github.com/AliHaider5577/gare-copilot && cd gare-copilot
conda create -n gare-copilot python=3.11 -y && conda activate gare-copilot
pip install -e ".[ml,app,notebooks,dev]"
pytest -q                                  # 71 tests, no data needed
```

**With the full data.** ANAC's portal blocks scripts, so the monthly files are downloaded in a browser:

```bash
open docs/download_links.html              # download one batch of zips
gare-data import ~/Downloads --delete-after
gare-data build                            # clean tables in data/clean/
gare-data law                              # the procurement code from Normattiva
```

Then run notebooks 01-05 in order. For the LLM parts, put `GEMINI_API_KEY=...` in a `.env` file
(free key from Google AI Studio). Other providers (Ollama, Anthropic, OpenAI) work too: set `GARE_COPILOT_LLM`.

**The app.**

```bash
streamlit run streamlit_app.py             # the public demo's interface
python app.py                              # or the Gradio version, http://127.0.0.1:7860
gare-data demo && docker build -t gare-copilot .   # slim data (~170 MB) and a Docker image
```

## Repository

```
src/gare_copilot/
  data/      ANAC download/import, cleaning into Parquet, slim demo build
  match/     tender search: BM25, embeddings, hybrid, LLM query expansion, evaluation
  predict/   features (no leakage), hurdle + quantile + Poisson models, baselines
  law/       Normattiva downloader, chunking by comma, retrieval, answers with checked citations
  agent/     tools, SQL guard, the agent loop, evaluation tasks
  app/       shared app logic, Gradio interface
notebooks/   01 data · 02 search · 03 prediction · 04 law · 05 agent (with outputs)
tests/       71 tests, including the Streamlit and Gradio pages
docs/        data and gap report, download links, screenshots
```

## Limits

- Predictions are estimates from past awards, not guarantees. ANAC data can be late or incomplete.
- Law answers are not legal advice. The Normattiva text is unofficial; the Gazzetta Ufficiale prevails.
- The public demo uses a snapshot of the data, so it shows tenders open on the data date.
- Search is the weakest part: some results share words with the description but not the meaning.

## Data and licences

- **Code:** MIT.
- **Tender data:** ANAC (Autorità Nazionale Anticorruzione), **CC BY-SA 4.0**. Not stored in this repository; the
  slim demo copy is published, under the same licence, as the
  [gare-copilot-demo-data](https://huggingface.co/datasets/AliHaider5577/gare-copilot-demo-data) dataset.
- **Procurement code:** Normattiva open data, **CC BY 4.0**, credited to Presidenza del Consiglio dei ministri and
  Istituto Poligrafico e Zecca dello Stato.
- **LLM:** Google Gemini (free tier) for English search, law answers and the agent.

## Author

**Ali Haider**, MSc Computer Engineering (Robotics and Smart Industry), University of Verona.
[learnaiwithali.com](https://learnaiwithali.com) · [GitHub](https://github.com/AliHaider5577)
