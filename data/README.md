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

The portal's web firewall rejects scripts (curl, Python) with "Request Rejected", so download in a browser:

1. Open `docs/download_links.html` and click the links of one batch (5 batches, 8.1 GB in total).
2. `gare-data import ~/Downloads --delete-after` converts them to Parquet and deletes the zips.
3. Repeat for each batch, then `gare-data build` (clean tables, about 1-2 GB).

Any step can be run again: finished files are skipped.

Folders created:
- `raw/`: the zip being downloaded (empty when done)
- `parquet/<dataset>/`: one Parquet file per ANAC file, every column as text, plus a small JSON report
- `clean/`: `lotti.parquet`, `aggiudicazioni.parquet`, `partecipanti.parquet` (typed, deduplicated, 2024+)
