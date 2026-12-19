"""Build clean, typed tables from the raw Parquet files with DuckDB.

Rules (each one is a decision you can explain in an interview):
- A CIG can appear in several files (the yearly snapshot, then monthly deltas when it changes).
  We keep the most recent version: highest _order, i.e. the newest snapshot.
- Only CIG published from 2024 on: the new procurement code (D.Lgs. 36/2023) applies from July 2023,
  and 2024 is the first full year under it.
- Amounts and dates arrive as text; we convert them here with TRY_CAST, so a bad value becomes NULL
  instead of crashing, and we can count how many were bad.
- Awards: also deduplicated to the newest version of each award; then one award per CIG (the latest).

Output: data/clean/lotti.parquet, aggiudicazioni.parquet, partecipanti.parquet (+ build_report.json).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb

from ..paths import CLEAN, PARQUET

FROM_YEAR = 2024


def connect(memory_limit: str = "3GB", tmp: Path | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute("SET preserve_insertion_order=false")
    if tmp:
        tmp.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    return con


def _glob(parquet_dir: Path, dataset: str) -> str:
    return (parquet_dir / dataset / "*.parquet").as_posix()


LOTTI_SQL = """
COPY (
  WITH ranked AS (
    SELECT *, row_number() OVER (PARTITION BY cig ORDER BY _order DESC, _source DESC) AS rn
    FROM read_parquet('{src}', union_by_name=true)
    WHERE cig IS NOT NULL
  )
  SELECT
    cig,
    numero_gara,
    oggetto_gara,
    oggetto_lotto,
    TRY_CAST(importo_lotto AS DOUBLE)              AS importo_lotto,
    TRY_CAST(importo_complessivo_gara AS DOUBLE)   AS importo_gara,
    TRY_CAST(n_lotti_componenti AS INTEGER)        AS n_lotti,
    oggetto_principale_contratto                   AS tipo_contratto,     -- LAVORI / FORNITURE / SERVIZI
    stato,
    settore,
    luogo_istat,
    provincia,
    sezione_regionale,
    TRY_CAST(data_pubblicazione AS DATE)           AS data_pubblicazione,
    TRY_CAST(data_scadenza_offerta AS DATE)        AS data_scadenza_offerta,
    tipo_scelta_contraente                         AS procedura,
    modalita_realizzazione,
    cf_amministrazione_appaltante                  AS cf_stazione,
    denominazione_amministrazione_appaltante       AS stazione_appaltante,
    cod_cpv,
    descrizione_cpv,
    TRY_CAST(durata_prevista AS DOUBLE)            AS durata_prevista,
    esito,
    TRY_CAST(data_comunicazione_esito AS DATE)     AS data_esito,
    flag_pnrr_pnc = '1'                            AS pnrr,
    TRY_CAST(anno_pubblicazione AS INTEGER)        AS anno,
    TRY_CAST(mese_pubblicazione AS INTEGER)        AS mese,
    _source, _order
  FROM ranked
  WHERE rn = 1 AND TRY_CAST(anno_pubblicazione AS INTEGER) >= {from_year}
) TO '{out}' (FORMAT parquet, COMPRESSION zstd)
"""

AGG_SQL = """
COPY (
  WITH ranked AS (
    SELECT *, row_number() OVER (PARTITION BY coalesce(id_aggiudicazione, cig) ORDER BY _order DESC) AS rn
    FROM read_parquet('{src}', union_by_name=true)
    WHERE cig IS NOT NULL
  ),
  latest AS (
    SELECT *, row_number() OVER (PARTITION BY cig ORDER BY TRY_CAST(data_aggiudicazione_definitiva AS DATE) DESC NULLS LAST, _order DESC) AS rn_cig
    FROM ranked WHERE rn = 1
  )
  SELECT
    cig,
    TRY_CAST(data_aggiudicazione_definitiva AS DATE)  AS data_aggiudicazione,
    esito,
    criterio_aggiudicazione,
    TRY_CAST(importo_aggiudicazione AS DOUBLE)        AS importo_aggiudicazione,
    TRY_CAST(ribasso_aggiudicazione AS DOUBLE)        AS ribasso,
    TRY_CAST(num_imprese_offerenti AS INTEGER)        AS n_offerenti,
    TRY_CAST(numero_offerte_ammesse AS INTEGER)       AS n_offerte_ammesse,
    TRY_CAST(numero_offerte_escluse AS INTEGER)       AS n_offerte_escluse,
    TRY_CAST(num_imprese_invitate AS INTEGER)         AS n_invitate,
    TRY_CAST(massimo_ribasso AS DOUBLE)               AS ribasso_max,
    TRY_CAST(minimo_ribasso AS DOUBLE)                AS ribasso_min,
    flag_subappalto = 'true'                          AS subappalto,
    asta_elettronica = '1'                            AS asta_elettronica,
    id_aggiudicazione,
    _source, _order
  FROM latest WHERE rn_cig = 1
) TO '{out}' (FORMAT parquet, COMPRESSION zstd)
"""

PART_SQL = """
COPY (
  SELECT DISTINCT cig, ruolo, codice_fiscale, denominazione, tipo_soggetto
  FROM read_parquet('{src}', union_by_name=true)
  WHERE cig IN (SELECT cig FROM read_parquet('{lotti}'))
) TO '{out}' (FORMAT parquet, COMPRESSION zstd)
"""


def build(parquet_dir: Path = PARQUET, clean_dir: Path = CLEAN, from_year: int = FROM_YEAR,
          memory_limit: str = "3GB") -> dict:
    clean_dir.mkdir(parents=True, exist_ok=True)
    con = connect(memory_limit, clean_dir / "_duckdb_tmp")
    report: dict = {}
    lotti = clean_dir / "lotti.parquet"

    steps = [
        ("lotti", LOTTI_SQL.format(src=_glob(parquet_dir, "cig"), out=lotti.as_posix(), from_year=from_year)),
        ("aggiudicazioni", AGG_SQL.format(src=_glob(parquet_dir, "aggiudicazioni"),
                                          out=(clean_dir / "aggiudicazioni.parquet").as_posix())),
        ("partecipanti", PART_SQL.format(src=_glob(parquet_dir, "partecipanti"), lotti=lotti.as_posix(),
                                         out=(clean_dir / "partecipanti.parquet").as_posix())),
    ]
    for name, sql in steps:
        if not list((parquet_dir / ("cig" if name == "lotti" else name)).glob("*.parquet")):
            print(f"skip {name}: no Parquet files yet")
            continue
        t0 = time.time()
        con.execute(sql)
        n = con.execute(f"SELECT count(*) FROM read_parquet('{(clean_dir / (name + '.parquet')).as_posix()}')").fetchone()[0]
        report[name] = {"rows": n, "seconds": round(time.time() - t0, 1)}
        print(f"{name}: {n:,} rows in {report[name]['seconds']} s")

    if (clean_dir / "lotti.parquet").exists():
        q = f"SELECT count(*) FILTER (WHERE importo_lotto IS NULL), count(*) FILTER (WHERE data_pubblicazione IS NULL) FROM read_parquet('{lotti.as_posix()}')"
        bad_amount, bad_date = con.execute(q).fetchone()
        report["lotti_null_amount"] = bad_amount
        report["lotti_null_date"] = bad_date
    (clean_dir / "build_report.json").write_text(json.dumps(report, indent=2))
    con.close()
    return report
