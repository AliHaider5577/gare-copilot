"""Fast tests with tiny synthetic ANAC-like files: no internet, no real data."""

import zipfile

import duckdb

from gare_copilot.data.build import build
from gare_copilot.data.catalog import Resource, select_resources
from gare_copilot.data.convert import zip_to_parquet
from gare_copilot.data.local import resource_from_file, scan

CIG_HEADER = ('"cig";"numero_gara";"oggetto_gara";"importo_complessivo_gara";"n_lotti_componenti";"oggetto_lotto";'
              '"importo_lotto";"oggetto_principale_contratto";"stato";"settore";"luogo_istat";"provincia";'
              '"data_pubblicazione";"data_scadenza_offerta";"tipo_scelta_contraente";"modalita_realizzazione";'
              '"cf_amministrazione_appaltante";"denominazione_amministrazione_appaltante";"sezione_regionale";'
              '"anno_pubblicazione";"mese_pubblicazione";"cod_cpv";"descrizione_cpv";"DURATA_PREVISTA";"ESITO";'
              '"DATA_COMUNICAZIONE_ESITO";"FLAG_PNRR_PNC"')


def cig_row(cig, title, amount, year, esito=""):
    return (f'"{cig}";"g1";"{title}";"{amount}";"1";"{title}";"{amount}";"SERVIZI";"ATTIVO";"SETTORI ORDINARI";'
            f'"023091";"VERONA";"{year}-03-01";"{year}-04-01";"PROCEDURA APERTA";"CONTRATTO D\'APPALTO";'
            f'"0001";"COMUNE DI VERONA";"SEZIONE REGIONALE VENETO";"{year}";"3";"72000000-5";'
            f'"SERVIZI INFORMATICI";"24.0";"{esito}";;"0"')


def make_zip(path, name, lines):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, "\n".join(lines) + "\n")


def test_select_resources_keeps_csv_zips_and_recent_deltas():
    pkg = {"result": {"resources": [
        {"name": "cig_csv_2025_01", "format": "CSV", "url": "https://x/cig_csv_2025_01.zip", "size": "100", "last_modified": "2026-01-16T00:00:00"},
        {"name": "cig_json_2025_01", "format": "JSON", "url": "https://x/cig_json_2025_01.zip", "size": "100"},
        {"name": "20230401-cig_csv", "format": "CSV", "url": "https://x/20230401-cig_csv.zip", "size": "5"},
        {"name": "20261201-cig_csv", "format": "CSV", "url": "https://x/20261201-cig_csv.zip", "size": "-5"},
        {"name": "cig_csv_logCsv", "format": "CSV", "url": "https://x/cig_csv_logCsv.csv"},
    ]}}
    res = select_resources("cig", pkg)
    assert [r.name for r in res] == ["cig_csv_2025_01", "20261201-cig_csv"]
    assert res[0].order == 20260116 and res[1].order == 20261201
    assert res[1].size is None  # negative size from the portal is ignored


def test_zip_to_parquet_handles_quotes_newlines_and_bad_rows(tmp_path):
    lines = [CIG_HEADER,
             cig_row("A1", 'SERVIZIO ""CLOUD""', "100000.5", 2025),
             cig_row("A2", "RIGA SU\nDUE LINEE", "2000", 2025),
             '"BROKEN";"only two fields"']
    z = tmp_path / "f.zip"
    make_zip(z, "f.csv", lines)
    out = tmp_path / "out" / "f.parquet"
    rep = zip_to_parquet(z, out, Resource("cig", "f", "u", None, 20250101))
    assert rep["rows"] == 2 and rep["skipped_rows"] == 1 and rep["dropped_old_rows"] == 0
    con = duckdb.connect()
    rows = con.execute(f"SELECT cig, oggetto_gara, durata_prevista, _order FROM '{out}' ORDER BY cig").fetchall()
    assert rows[0] == ("A1", 'SERVIZIO "CLOUD"', "24.0", 20250101)   # column names are lower-cased
    assert rows[1][1] == "RIGA SU\nDUE LINEE"


def test_build_keeps_latest_version_and_recent_years(tmp_path):
    pq_dir, clean = tmp_path / "parquet", tmp_path / "clean"
    # yearly snapshot: A1 (2025), OLD (2023, must be dropped)
    z1 = tmp_path / "y.zip"
    make_zip(z1, "y.csv", [CIG_HEADER, cig_row("A1", "VECCHIO TITOLO", "1000", 2025), cig_row("OLD", "X", "5", 2023)])
    rep = zip_to_parquet(z1, pq_dir / "cig" / "y.parquet", Resource("cig", "y", "u", None, 20260116))
    assert rep["dropped_old_rows"] == 1  # the 2023 lot is dropped while converting
    # newer delta updates A1
    z2 = tmp_path / "d.zip"
    make_zip(z2, "d.csv", [CIG_HEADER, cig_row("A1", "NUOVO TITOLO", "1200", 2025, "AGGIUDICATA")])
    zip_to_parquet(z2, pq_dir / "cig" / "d.parquet", Resource("cig", "d", "u", None, 20261201))
    # awards: two versions of the same award
    agg_h = '"cig";"data_aggiudicazione_definitiva";"esito";"criterio_aggiudicazione";"data_comunicazione_esito";"numero_offerte_ammesse";"numero_offerte_escluse";"importo_aggiudicazione";"ribasso_aggiudicazione";"num_imprese_offerenti";"flag_subappalto";"id_aggiudicazione";"cod_esito";"num_imprese_richiedenti";"asta_elettronica";"num_imprese_invitate";"massimo_ribasso";"minimo_ribasso"'

    def agg(imp, rib, n):
        return f'"A1";"2025-05-01";"AGGIUDICATA";"OFFERTA ECONOMICAMENTE PIU\' VANTAGGIOSA";;"{n}";"0";"{imp}";"{rib}";"{n}";"false";"77";"1";;"0";;;'
    z3 = tmp_path / "a.zip"
    make_zip(z3, "a.csv", [agg_h, agg(1000, 10.0, 3)])
    zip_to_parquet(z3, pq_dir / "aggiudicazioni" / "a.parquet", Resource("aggiudicazioni", "a", "u", None, 20260115))
    z4 = tmp_path / "a2.zip"
    make_zip(z4, "a2.csv", [agg_h, agg(1080, 12.5, 4)])
    zip_to_parquet(z4, pq_dir / "aggiudicazioni" / "a2.parquet", Resource("aggiudicazioni", "a2", "u", None, 20260601))
    # participants: one for A1, one for a CIG we don't keep
    part_h = '"cig";"ruolo";"codice_fiscale";"denominazione";"tipo_soggetto"'
    z5 = tmp_path / "p.zip"
    make_zip(z5, "p.csv", [part_h, '"A1";"01-SINGOLO";"123";"ACME SRL";"SRL"', '"A1";"01-SINGOLO";"123";"ACME SRL";"SRL"',
                           '"OLD";"01-SINGOLO";"9";"X";"SRL"'])
    zip_to_parquet(z5, pq_dir / "partecipanti" / "p.parquet", Resource("partecipanti", "p", "u", None, 20260123))

    rep = build(pq_dir, clean, from_year=2024, memory_limit="500MB")
    assert rep["lotti"]["rows"] == 1 and rep["aggiudicazioni"]["rows"] == 1 and rep["partecipanti"]["rows"] == 1
    con = duckdb.connect()
    lot = con.execute(f"SELECT oggetto_gara, importo_lotto, data_pubblicazione, anno FROM '{clean}/lotti.parquet'").fetchone()
    assert lot[0] == "NUOVO TITOLO" and lot[1] == 1200.0 and str(lot[2]) == "2025-03-01" and lot[3] == 2025
    agg = con.execute(f"SELECT ribasso, n_offerenti FROM '{clean}/aggiudicazioni.parquet'").fetchone()
    assert agg == (12.5, 4)


def test_resource_from_browser_downloads(tmp_path):
    names = ["cig_csv_2025_01.zip", "20261201-cig_csv.zip", "aggiudicazioni_csv.zip",
             "20260401-partecipanti_csv (1).zip", "aggiudicazioni_json.zip", "notes.txt"]
    for n in names:
        (tmp_path / n).write_bytes(b"x")
    found, ignored = scan(tmp_path)
    got = {(r.dataset, r.name, r.order) for _, r in found}
    assert got == {("cig", "cig_csv_2025_01", 20260116), ("cig", "20261201-cig_csv", 20261201),
                   ("aggiudicazioni", "aggiudicazioni_csv", 20260115),
                   ("partecipanti", "20260401-partecipanti_csv", 20260401)}
    assert {p.name for p in ignored} == {"aggiudicazioni_json.zip", "notes.txt"}
    assert resource_from_file(tmp_path / "notes.txt") is None
