"""One place to open the clean tables with DuckDB (used by notebooks, models and the app).

Views:
- lotti           one row per tender lot (CIG), 2024 onwards
- aggiudicazioni  one row per awarded CIG (latest award)
- partecipanti    companies per CIG
- gare            lotti LEFT JOIN aggiudicazioni (the table most analysis starts from)
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from .paths import CLEAN

# Direct awards (affidamento diretto) have no competition: one company, usually 0% discount.
# Keeping them would make discount and bidder models look accurate for the wrong reason.
COMPETITIVE = "procedura NOT ILIKE 'AFFIDAMENTO DIRETTO%'"


def connect(clean_dir: Path = CLEAN, memory_limit: str = "2GB") -> duckdb.DuckDBPyConnection:
    files = {name: clean_dir / f"{name}.parquet" for name in ("lotti", "aggiudicazioni", "partecipanti")}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Clean tables not found. Run `gare-data fetch` then `gare-data build`.\nMissing: "
                                + ", ".join(missing))
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    for name, path in files.items():
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path.as_posix()}')")
    con.execute("""
        CREATE VIEW gare AS
        SELECT l.*, a.data_aggiudicazione, a.criterio_aggiudicazione, a.importo_aggiudicazione, a.ribasso,
               a.n_offerenti, a.n_offerte_ammesse, a.n_offerte_escluse, a.n_invitate
        FROM lotti l LEFT JOIN aggiudicazioni a USING (cig)
    """)
    return con
