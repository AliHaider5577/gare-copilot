# Data

Nothing in this folder is committed to git (see `.gitignore`).

## Source and licence

All tender data comes from **ANAC, Autorità Nazionale Anticorruzione**, open data portal
[dati.anticorruzione.it/opendata](https://dati.anticorruzione.it/opendata), licence
**CC BY-SA 4.0** ([legal code](https://creativecommons.org/licenses/by-sa/4.0/legalcode)).
Any processed data shared from this project must keep the same licence and credit ANAC.

| Dataset | Files used | What it holds |
|---|---|---|
| CIG | `cig-2024`, `cig-2025` (monthly), `cig` deltas from Feb 2026 | every tender lot: title, value, CPV, buyer, province, procedure, dates |
| Aggiudicazioni | full file + monthly deltas | award value, discount (ribasso), number of bidders |
| Partecipanti | full file + monthly deltas | companies taking part in each lot |

## How to get it

```bash
gare-data plan     # shows the files and total size (about 8 GB to download, processed one at a time)
gare-data fetch    # download + convert to Parquet; zips are deleted after each file
gare-data build    # clean tables in data/clean/ (about 1-2 GB)
```

`fetch` can be stopped and restarted: finished files are skipped.

Folders created:
- `raw/`: the zip being downloaded (empty when done)
- `parquet/<dataset>/`: one Parquet file per ANAC file, every column as text, plus a small JSON report
- `clean/`: `lotti.parquet`, `aggiudicazioni.parquet`, `partecipanti.parquet` (typed, deduplicated, 2024+)
