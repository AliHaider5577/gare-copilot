import json
from datetime import date

import duckdb

from gare_copilot.data.demo import build_demo


def _make_data(tmp_path):
    clean = tmp_path / "data" / "clean"
    clean.mkdir(parents=True)
    c = duckdb.connect()
    c.execute("""CREATE TABLE l AS SELECT * FROM (VALUES
      ('A1', 'Pulizia uffici comunali per tre anni con opzione di rinnovo e servizi aggiuntivi di sanificazione', NULL,
       'PROCEDURA APERTA', DATE '2027-01-15'),
      ('A2', 'Fornitura di cancelleria per gli uffici amministrativi della sede centrale e delle sedi periferiche', NULL,
       'PROCEDURA APERTA', DATE '2025-01-15'),
      ('A3', 'Acquisto toner', NULL, 'AFFIDAMENTO DIRETTO', DATE '2025-01-15'))
      t(cig, oggetto_gara, oggetto_lotto, procedura, data_scadenza_offerta)""")
    extra = ("200000.0 importo_lotto, 200000.0 importo_gara, 1 n_lotti, 'SERVIZI' tipo_contratto, 'TO' provincia, "
             "DATE '2024-12-01' data_pubblicazione, 'X' modalita_realizzazione, 'CF' cf_stazione, 'Comune' stazione_appaltante, "
             "'90910000-9' cod_cpv, 'pulizia' descrizione_cpv, 12.0 durata_prevista, NULL::VARCHAR esito, "
             "NULL::DATE data_esito, false pnrr, 2024 anno, 12 mese, 'junk' _source")
    c.execute(f"COPY (SELECT *, {extra} FROM l) TO '{clean / 'lotti.parquet'}' (FORMAT parquet)")
    c.execute(f"""COPY (SELECT 'A2' cig, DATE '2025-03-01' data_aggiudicazione, 'AGGIUDICATA' esito, 'OEPV' criterio_aggiudicazione,
        1.0 importo_aggiudicazione, 5.0 ribasso, 3 n_offerenti, 3 n_offerte_ammesse, 0 n_offerte_escluse, 3 n_invitate,
        6.0 ribasso_max, 4.0 ribasso_min, false subappalto, false asta_elettronica, 'id' id_aggiudicazione)
        TO '{clean / 'aggiudicazioni.parquet'}' (FORMAT parquet)""")
    c.execute(f"COPY (SELECT 'A2' cig, 'MANDATARIA' ruolo, 'RSSMRA80A01H501U' codice_fiscale, 'Mario Rossi' denominazione, "
              f"'PF' tipo_soggetto) TO '{clean / 'partecipanti.parquet'}' (FORMAT parquet)")
    (tmp_path / "data" / "cache").mkdir()
    (tmp_path / "data" / "cache" / "emb_open_abc.npy").write_bytes(b"x")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "tender_models.joblib").write_bytes(b"m")


def test_build_demo(tmp_path, monkeypatch):
    _make_data(tmp_path)
    out = tmp_path / "demo"
    info = build_demo(out, tmp_path / "data", tmp_path / "models", data_date=date(2026, 12, 19))
    assert info["data_date"] == "2026-12-19"
    clean = out / "data" / "clean"
    assert not (clean / "partecipanti.parquet").exists()          # personal data stays out
    rows = {r[0]: r[1] for r in duckdb.sql(f"SELECT cig, oggetto_gara FROM '{clean / 'lotti.parquet'}'").fetchall()}
    assert len(rows["A1"]) > 80                                    # still open: full title
    assert len(rows["A2"]) == 80                                   # closed competitive: short title
    assert rows["A3"] is None                                      # direct award: no title
    cols = [r[0] for r in duckdb.sql(f"DESCRIBE SELECT * FROM '{clean / 'lotti.parquet'}'").fetchall()]
    assert "_source" not in cols and "id_aggiudicazione" not in str(
        duckdb.sql(f"DESCRIBE SELECT * FROM '{clean / 'aggiudicazioni.parquet'}'").fetchall())
    assert json.loads((clean / "build_info.json").read_text())["data_date"] == "2026-12-19"
    card = (out / "README.md").read_text()
    assert "2026-12-19" in card and "cc-by-sa-4.0" in card and "partecipanti" in card
    assert (out / "models" / "tender_models.joblib").exists() and (out / "data" / "cache" / "emb_open_abc.npy").exists()

    # the app's database works on the demo folder, with an empty partecipanti table
    from gare_copilot.db import connect
    con = connect(clean)
    assert con.execute("SELECT count(*) FROM lotti").fetchall()[0][0] == 3
    assert con.execute("SELECT count(*) FROM partecipanti").fetchall()[0][0] == 0
    assert con.execute("SELECT ribasso FROM gare WHERE cig = 'A2'").fetchall()[0][0] == 5.0
