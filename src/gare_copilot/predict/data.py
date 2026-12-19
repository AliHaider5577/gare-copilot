"""Training data for discount and bidder prediction.

The most important rule: a feature may only use information that is known WHEN THE TENDER IS PUBLISHED.
Award value, number of offers, max/min discount... are all known only afterwards: using them would be leakage
(the model would look brilliant in testing and be useless in the app).

Allowed: base value, contract type, procedure, award criterion (announced in the tender notice), CPV sector,
region, duration, number of lots, PNRR flag, publication month, and the buyer's history (computed from past data only).
"""

from __future__ import annotations

import pandas as pd

from ..db import COMPETITIVE

# Rows kept for modelling (each rule is counted in notebook 03)
CLEAN_RULES = {
    "awarded": "esito = 'AGGIUDICATA'",
    "has_discount": "ribasso IS NOT NULL",
    "discount_0_100": "ribasso >= 0 AND ribasso < 100",
    "has_bidders": "n_offerenti >= 1",
    "has_value": "importo_lotto > 0",
}

FEATURE_SQL = f"""
SELECT
  cig, anno, data_pubblicazione,
  importo_lotto, importo_gara, n_lotti, durata_prevista,
  tipo_contratto, procedura, criterio_aggiudicazione, modalita_realizzazione,
  substr(cod_cpv, 1, 2) AS cpv2, substr(cod_cpv, 1, 3) AS cpv3,
  regione, cf_stazione, stazione_appaltante, pnrr,
  month(data_pubblicazione) AS mese_pub,
  esito, ribasso, n_offerenti
FROM gare
WHERE {COMPETITIVE}
"""


def load_modelling_data(con) -> tuple[pd.DataFrame, dict]:
    """All competitive lots, then the cleaning rules one by one. Returns (clean data, rows left after each rule)."""
    df = con.sql(FEATURE_SQL).df()
    counts = {"competitive_lots": len(df)}
    for name, rule in CLEAN_RULES.items():
        df = con.sql(f"SELECT * FROM df WHERE {rule}").df()   # DuckDB can query a pandas DataFrame by name
        counts[name] = len(df)
    df["data_pubblicazione"] = pd.to_datetime(df["data_pubblicazione"])
    return df.reset_index(drop=True), counts


def time_split(df: pd.DataFrame, test_from: str = "2026-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the future: exactly how the model will be used."""
    cut = pd.Timestamp(test_from)
    return (df[df.data_pubblicazione < cut].reset_index(drop=True),
            df[df.data_pubblicazione >= cut].reset_index(drop=True))
