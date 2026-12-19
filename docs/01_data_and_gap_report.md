# Gare Copilot: step 1 report (data check and gap analysis)

_Written 18 Dec 2026. Purpose: confirm the data supports the plan, check licences, study existing projects, and fix the design before writing code._

## 1. Data check (ANAC open data portal, dati.anticorruzione.it)

Checked through the portal's CKAN API and by reading the first rows of each file.

| Dataset | What it holds | Licence (portal) | Size |
|---|---|---|---|
| `cig-YYYY` (one per year, monthly CSV zips) | One row per CIG (tender lot): title, lot title, base value, CPV code, province, buyer, procedure type, publication date, **offer deadline**, outcome, PNRR flag | CC BY-SA 4.0 | ~90–105 MB zipped per month |
| `cig` (monthly delta) | New and updated CIG since the last full file; latest 3 Dec 2026 | CC BY-SA 4.0 | 45–480 MB per month |
| `aggiudicazioni` | Award per CIG: award date, criterion, **award value, ribasso (discount %), number of bidding companies, admitted/excluded offers, max/min discount** | CC BY-SA 4.0 | 760 MB zipped (full) |
| `partecipanti` | Companies per CIG (name, tax code, role) | CC BY-SA 4.0 | ~1 GB zipped (full) |
| `ocds-appalti-ordinari-YYYY` | Same contracts in OCDS JSON | CC BY 4.0 on the portal, but the file itself declares CC BY-SA 4.0 | **~3.2 GB per month** |

### Fields we need: all present

| Need | Field |
|---|---|
| Text to match | `oggetto_gara`, `oggetto_lotto`, `descrizione_cpv` |
| Sector | `cod_cpv` |
| Where | `provincia`, `luogo_istat`, `sezione_regionale` |
| Value | `importo_lotto`, `importo_complessivo_gara` |
| Buyer | `denominazione_amministrazione_appaltante`, `cf_amministrazione_appaltante` |
| Procedure | `tipo_scelta_contraente` (open, negotiated, direct award...) |
| Dates | `data_pubblicazione`, `data_scadenza_offerta` |
| Prediction targets | `ribasso_aggiudicazione`, `num_imprese_offerenti` (join on `cig`) |
| Who wins | `partecipanti` (join on `cig`) |

### Decisions

- **Use the CSV files, not OCDS.** OCDS is 3.2 GB per month; the CSVs carry the same fields we need and are 30x smaller.
- **Treat all data as CC BY-SA 4.0.** That's the stricter of the two declared licences. Code stays MIT; any processed data we publish is CC BY-SA 4.0 with attribution to ANAC. Raw data is not committed to GitHub.
- **Years:** 2024–2026. The new procurement code (D.Lgs. 36/2023) applies from July 2023, so older years follow different rules. Train on 2024–2025, test on 2026 (time-based split, no leakage from the future).
- **Prediction only on competitive procedures.** Many rows are direct awards (`AFFIDAMENTO DIRETTO`) with a 0% discount and one company; they would make the model look good for the wrong reason.
- **Disk:** the Mac has about 18 GB free. Plan for at most ~5 GB of data: monthly CIG files for 2024–2026, the award file and the participants file, converted to Parquet and zips deleted after.
- **Open tenders:** the monthly CIG delta includes tenders whose deadline is still in the future. For a live feed, ANAC's "Pubblicità a Valore Legale" (PVL) has a public JSON API (used by BandiRadar). Start with the monthly delta; add PVL later if time allows.

## 2. Law text (Normattiva)

dati.normattiva.it says the experimental phase (CC BY 4.0 NC) ended on 31 Dec 2025, and **from 1 Jan 2026 data is available under CC BY 4.0** with attribution to Presidenza del Consiglio dei ministri and Istituto Poligrafico e Zecca dello Stato. Formats include Akoma Ntoso XML, JSON and HTML. We need D.Lgs. 36/2023 (Codice dei contratti pubblici), current version. Normattiva's own notice: its texts are not official; the Gazzetta Ufficiale prevails. The app will show that notice.

## 3. Existing projects and their gaps

| Project | What it does | Gaps |
|---|---|---|
| **BandiRadar** (github.com/mayai-it/bandiradar, MIT, 3 stars) | Monitors Italian tenders, grants and incentives from 9 sources (incl. ANAC PVL and TED); ranks them for a company profile; optional LLM scoring; CLI + MCP. Honest evaluation: 405 human-labelled items, strict P@5 0.39 overall (0.54 on profiles with relevant items). | **No discount or bidder prediction**: it says bidder counts can't be derived because OCDS has no bidders list. Benchmarks are national only (no region). No legal Q&A. English README; no bilingual UI. |
| **OFFLINETender** (Univ. of Padova bachelor thesis, 2024) | LLM + RAG to extract metadata from tender documents and chat with them, privacy-focused. | Full text restricted; no public code, no reported evaluation. |
| **Cato, TenderingOS, Bando Pilot** (commercial) | AI for tender search and bid preparation. | Closed; no published method or numbers. |

## 4. Where Gare Copilot is different

1. **Predicts discount and number of bidders** from the ANAC award file, which has `ribasso_aggiudicazione` and `num_imprese_offerenti` (the fields BandiRadar couldn't get from OCDS). Compared against simple baselines, time-based split.
2. **Regional and buyer-level statistics** using `provincia` and the buyer, not only national.
3. **Legal answers with checked citations** to articles of D.Lgs. 36/2023, including "not answerable".
4. **Bilingual (Italian and English)**: the user can ask in either language; answers come in the user's language with the original Italian source quoted.
5. **Measured end to end**, like the Defect Copilot: matching (P@5 on a labelled set), prediction (MAE vs baselines), RAG (hit@k, citation checks, abstention), agent (task suite).
6. **Runs on an 8 GB MacBook**: DuckDB + Parquet, a local multilingual embedding model, Gemini free tier for generation.

## 5. Open questions to settle while building

- How many tenders in the latest monthly delta are still open, by sector?
- How often `ribasso_aggiudicazione` and `num_imprese_offerenti` are filled for open and negotiated procedures (quality check before modelling).
- Best local multilingual embedding model that fits in memory next to DuckDB (test 2–3 small ones).
