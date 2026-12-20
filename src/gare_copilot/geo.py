"""Province -> region, for filtering tenders by region.

Why: in ANAC's recent monthly files the `sezione_regionale` field is empty for most lots (about 9 in 10 open
tenders), but `provincia` is filled. So we derive the region from the province. The names below are exactly as
ANAC writes them (checked against every value in the 2024-2026 data, including old Sardinian provinces).
"""

from __future__ import annotations

REGIONS: dict[str, list[str]] = {
    "ABRUZZO": ["CHIETI", "L'AQUILA", "PESCARA", "TERAMO"],
    "BASILICATA": ["MATERA", "POTENZA"],
    "CALABRIA": ["CATANZARO", "COSENZA", "CROTONE", "REGGIO CALABRIA", "VIBO VALENTIA"],
    "CAMPANIA": ["AVELLINO", "BENEVENTO", "CASERTA", "NAPOLI", "SALERNO"],
    "EMILIA-ROMAGNA": ["BOLOGNA", "FERRARA", "FORLÌ-CESENA", "MODENA", "PARMA", "PIACENZA", "RAVENNA",
                       "REGGIO NELL'EMILIA", "REGGIO EMILIA", "RIMINI"],
    "FRIULI-VENEZIA GIULIA": ["GORIZIA", "PORDENONE", "TRIESTE", "UDINE"],
    "LAZIO": ["FROSINONE", "LATINA", "RIETI", "ROMA", "VITERBO"],
    "LIGURIA": ["GENOVA", "IMPERIA", "LA SPEZIA", "SAVONA"],
    "LOMBARDIA": ["BERGAMO", "BRESCIA", "COMO", "CREMONA", "LECCO", "LODI", "MANTOVA", "MILANO",
                  "MONZA E DELLA BRIANZA", "PAVIA", "SONDRIO", "VARESE"],
    "MARCHE": ["ANCONA", "ASCOLI PICENO", "FERMO", "MACERATA", "PESARO E URBINO"],
    "MOLISE": ["CAMPOBASSO", "ISERNIA"],
    "PIEMONTE": ["ALESSANDRIA", "ASTI", "BIELLA", "CUNEO", "NOVARA", "TORINO", "VERBANO-CUSIO-OSSOLA", "VERCELLI"],
    "PUGLIA": ["BARI", "BARLETTA-ANDRIA-TRANI", "BRINDISI", "FOGGIA", "LECCE", "TARANTO"],
    "SARDEGNA": ["CAGLIARI", "NUORO", "ORISTANO", "SASSARI", "SUD SARDEGNA", "CARBONIA IGLESIAS", "SULCIS IGLESIENTE",
                 "MEDIO CAMPIDANO", "OGLIASTRA", "OLBIA-TEMPIO", "GALLURA NORD-EST SARDEGNA"],
    "SICILIA": ["AGRIGENTO", "CALTANISSETTA", "CATANIA", "ENNA", "MESSINA", "PALERMO", "RAGUSA", "SIRACUSA", "TRAPANI"],
    "TOSCANA": ["AREZZO", "FIRENZE", "GROSSETO", "LIVORNO", "LUCCA", "MASSA-CARRARA", "PISA", "PISTOIA", "PRATO", "SIENA"],
    "TRENTINO-ALTO ADIGE": ["BOLZANO", "TRENTO"],
    "UMBRIA": ["PERUGIA", "TERNI"],
    "VALLE D'AOSTA": ["AOSTA"],
    "VENETO": ["BELLUNO", "PADOVA", "ROVIGO", "TREVISO", "VENEZIA", "VERONA", "VICENZA"],
}

PROVINCE_TO_REGION = {p: r for r, provs in REGIONS.items() for p in provs}


def region_of(provincia: str | None) -> str | None:
    return PROVINCE_TO_REGION.get((provincia or "").strip().upper())


# English names and common spellings -> the region names used in the data (for the agent and the app)
REGION_ALIASES = {
    "LOMBARDY": "LOMBARDIA", "PIEDMONT": "PIEMONTE", "SICILY": "SICILIA", "SARDINIA": "SARDEGNA",
    "TUSCANY": "TOSCANA", "APULIA": "PUGLIA", "AOSTA VALLEY": "VALLE D'AOSTA", "VALLE D AOSTA": "VALLE D'AOSTA",
    "VALLE DAOSTA": "VALLE D'AOSTA", "TRENTINO": "TRENTINO-ALTO ADIGE", "TRENTINO ALTO ADIGE": "TRENTINO-ALTO ADIGE",
    "TRENTINO-SOUTH TYROL": "TRENTINO-ALTO ADIGE", "TRENTINO SOUTH TYROL": "TRENTINO-ALTO ADIGE",
    "SOUTH TYROL": "TRENTINO-ALTO ADIGE", "EMILIA ROMAGNA": "EMILIA-ROMAGNA", "FRIULI": "FRIULI-VENEZIA GIULIA",
    "FRIULI VENEZIA GIULIA": "FRIULI-VENEZIA GIULIA", "FRIULI-VENEZIA-GIULIA": "FRIULI-VENEZIA GIULIA",
}
REGION_EN = {"LOMBARDIA": "LOMBARDY", "PIEMONTE": "PIEDMONT", "SICILIA": "SICILY", "SARDEGNA": "SARDINIA",
             "TOSCANA": "TUSCANY", "PUGLIA": "APULIA", "VALLE D'AOSTA": "AOSTA VALLEY",
             "TRENTINO-ALTO ADIGE": "TRENTINO"}


def normalize_region(name: str | None) -> str | None:
    """'Piedmont', 'piemonte', 'Emilia Romagna' -> the name used in the data ('PIEMONTE', 'EMILIA-ROMAGNA')."""
    if not name:
        return None
    n = " ".join(name.strip().upper().replace("’", "'").split())
    for prefix in ("REGIONE ", "REGION "):
        n = n.removeprefix(prefix)
    return REGION_ALIASES.get(n, n)
