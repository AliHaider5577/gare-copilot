"""Slim copy of everything the app needs, for a public demo (Docker / Hugging Face Space).

    data/clean (~600 MB)  ->  demo/data/clean (~140 MB)

- lotti: all rows and the columns the app, the agent and the models use. Titles kept in full for tenders still
  open on the data date (they are searched and shown), cut to 80 characters for other competitive lots (enough for
  SQL questions), dropped for direct awards (2/3 of the rows, never shown).
- aggiudicazioni: all rows, without ANAC's internal ids.
- partecipanti: LEFT OUT. It lists bidding companies with tax codes, and some bidders are sole traders (personal
  data). The app doesn't need it, so the public copy doesn't carry it.
- plus the law text, the trained models and the cached embeddings, so the demo starts in seconds.

Licences travel with the data: ANAC CC BY-SA 4.0 (the slim tables are a derived work under the same licence),
Normattiva CC BY 4.0.
"""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime
from pathlib import Path

import duckdb

from ..db import COMPETITIVE

LOTTI_COLUMNS = """cig, {titles} importo_lotto, importo_gara, n_lotti, tipo_contratto, provincia, data_pubblicazione,
    data_scadenza_offerta, procedura, modalita_realizzazione, cf_stazione, stazione_appaltante, cod_cpv,
    descrizione_cpv, durata_prevista, esito, data_esito, pnrr, anno, mese"""


DATASET_CARD = """---
license: cc-by-sa-4.0
language: [it]
pretty_name: Gare Copilot demo data (Italian public tenders, ANAC)
size_categories: [1M<n<10M]
tags: [public-procurement, italy, anac, tenders, open-data]
configs:
- config_name: lotti
  data_files: data/clean/lotti.parquet
- config_name: aggiudicazioni
  data_files: data/clean/aggiudicazioni.parquet
---

# Gare Copilot demo data

Slim copy of Italian public procurement open data used by the public demo of
[Gare Copilot](https://github.com/AliHaider5577/gare-copilot), as of **{data_date}**.

| File | Content |
|---|---|
| `data/clean/lotti.parquet` | ~3.9M tender lots published from 2024 (CIG, value, type, procedure, CPV, buyer, province, dates, outcome). Full titles for lots still open on the data date, 80 characters for other competitive lots, none for direct awards. |
| `data/clean/aggiudicazioni.parquet` | awards: date, criterion, awarded value, winning discount (`ribasso`), number of bidders |
| `data/law/dlgs36_2023.json` | D.Lgs. 36/2023 (Codice dei contratti pubblici), article text from Normattiva |
| `models/`, `data/cache/` | trained prediction models (scikit-learn 1.9.1) and cached embeddings, so the app starts quickly |

**Left out on purpose:** the list of bidding companies (`partecipanti`). It contains names and tax codes, and some
bidders are sole traders, so it is personal data that the demo doesn't need.

## Sources and licences

- Tenders and awards: **ANAC** (Autorità Nazionale Anticorruzione), open data portal dati.anticorruzione.it,
  licence **CC BY-SA 4.0**. This is a derived, cleaned subset (deduplicated, typed, columns removed) under the same
  licence. ANAC is not responsible for this copy.
- Law: **Normattiva** open data (Presidenza del Consiglio dei ministri, Istituto Poligrafico e Zecca dello Stato),
  licence **CC BY 4.0**. Unofficial text: the Gazzetta Ufficiale prevails.

Built with `gare-data demo` from the Gare Copilot repository.
"""


def build_demo(out: Path, data: Path, models: Path, data_date: date | None = None) -> dict:
    clean = data / "clean"
    data_date = data_date or date.fromtimestamp((clean / "lotti.parquet").stat().st_mtime)
    d = data_date.isoformat()
    still_open = f"data_scadenza_offerta >= DATE '{d}'"
    titles = ", ".join(
        f"""CASE WHEN {still_open} THEN {c} WHEN {COMPETITIVE} THEN left({c}, 80) END AS {c}"""
        for c in ("oggetto_gara", "oggetto_lotto")) + ","
    (out / "data" / "clean").mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    opts = "(FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 9)"
    con.execute(f"""COPY (SELECT {LOTTI_COLUMNS.format(titles=titles)} FROM read_parquet('{clean / "lotti.parquet"}')
                    ORDER BY anno, provincia, cod_cpv) TO '{out / "data" / "clean" / "lotti.parquet"}' {opts}""")
    con.execute(f"""COPY (SELECT cig, data_aggiudicazione, esito, criterio_aggiudicazione, importo_aggiudicazione, ribasso,
                    n_offerenti, n_offerte_ammesse, n_offerte_escluse, n_invitate, ribasso_max, ribasso_min, subappalto,
                    asta_elettronica FROM read_parquet('{clean / "aggiudicazioni.parquet"}'))
                    TO '{out / "data" / "clean" / "aggiudicazioni.parquet"}' {opts}""")
    (out / "data" / "clean" / "build_info.json").write_text(json.dumps(
        {"data_date": d, "built": datetime.now().isoformat(timespec="seconds"), "partecipanti": "left out (personal data)",
         "licence": "ANAC open data CC BY-SA 4.0 (derived, same licence); law: Normattiva CC BY 4.0"}, indent=2))

    for sub in ("law",):
        src = data / sub / "dlgs36_2023.json"
        if src.exists():
            (out / "data" / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / "data" / sub / src.name)
    (out / "models").mkdir(parents=True, exist_ok=True)
    shutil.copy2(models / "tender_models.joblib", out / "models" / "tender_models.joblib")
    (out / "data" / "cache").mkdir(parents=True, exist_ok=True)
    for f in (data / "cache").glob("emb_law_*.npy"):
        shutil.copy2(f, out / "data" / "cache" / f.name)
    # embeddings of the open tenders are recomputed the first time the demo starts (~1 min on CPU) unless they're
    # already cached for exactly these texts: copy the cached ones, the file name hash picks the right one
    for f in (data / "cache").glob("emb_open_*.npy"):
        shutil.copy2(f, out / "data" / "cache" / f.name)

    (out / "README.md").write_text(DATASET_CARD.format(data_date=d))
    sizes = {str(p.relative_to(out)): round(p.stat().st_size / 1e6, 1) for p in sorted(out.rglob("*")) if p.is_file()}
    return {"data_date": d, "files_mb": sizes, "total_mb": round(sum(sizes.values()), 1)}
