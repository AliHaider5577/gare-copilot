from datetime import date

import duckdb
import pytest

from gare_copilot.agent import Agent, Toolbox, UnsafeSQL, check_sql
from gare_copilot.agent.tasks import has_number, mentions, numbers_in


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute("""CREATE TABLE lotti AS SELECT * FROM (VALUES
        ('A1', 'Servizio di pulizia uffici comunali', NULL, '90910000-9', 'pulizia', 200000.0, 'SERVIZI',
         'Comune di Torino', 'TO', 'PIEMONTE', DATE '2026-11-01', DATE '2027-01-15', 'PROCEDURA APERTA', 2026),
        ('A2', 'Manutenzione strade comunali', NULL, '45233141-9', 'strade', 300000.0, 'LAVORI',
         'Comune di Bologna', 'BO', 'EMILIA-ROMAGNA', DATE '2026-11-02', DATE '2027-01-20', 'PROCEDURA APERTA', 2026),
        ('A3', 'Pulizia scuole', NULL, '90919200-4', 'pulizia', 50000.0, 'SERVIZI',
         'Comune di Asti', 'AT', 'PIEMONTE', DATE '2026-01-02', DATE '2026-02-01', 'PROCEDURA APERTA', 2026),
        ('A4', 'Pulizia sede', NULL, '90910000-9', 'pulizia', 10000.0, 'SERVIZI',
         'Comune di Cuneo', 'CN', 'PIEMONTE', DATE '2026-11-02', DATE '2027-01-20', 'AFFIDAMENTO DIRETTO', 2026)
        ) t(cig, oggetto_lotto, oggetto_gara, cod_cpv, descrizione_cpv, importo_lotto, tipo_contratto,
            stazione_appaltante, provincia, regione, data_pubblicazione, data_scadenza_offerta, procedura, anno)""")
    c.execute("ALTER TABLE lotti ADD COLUMN esito VARCHAR")
    c.execute("""INSERT INTO lotti VALUES ('A5', 'Pulizia uffici gia aggiudicata', NULL, '90910000-9', 'pulizia', 90000.0,
        'SERVIZI', 'Comune di Alba', 'CN', 'PIEMONTE', DATE '2026-11-01', DATE '2027-03-01', 'PROCEDURA APERTA', 2026,
        'AGGIUDICATA')""")
    c.execute("CREATE TABLE aggiudicazioni AS SELECT 'A5' AS cig, 4.5 AS ribasso")
    c.execute("CREATE VIEW gare AS SELECT l.*, a.ribasso FROM lotti l LEFT JOIN aggiudicazioni a USING (cig)")
    return c


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM lotti",
    "WITH x AS (SELECT * FROM lotti) SELECT count(*) FROM x",
    "select regione, median(importo_lotto) from gare group by 1 order by 2 desc limit 3;",
])
def test_sql_allowed(con, sql):
    check_sql(con, sql)


@pytest.mark.parametrize("sql", [
    "DROP TABLE lotti",
    "DELETE FROM lotti WHERE true",
    "UPDATE lotti SET importo_lotto = 0",
    "SELECT 1; DROP TABLE lotti",
    "COPY lotti TO 'out.csv'",
    "ATTACH 'other.db'",
    "SET memory_limit='100GB'",
    "INSTALL httpfs",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM '/etc/passwd'",
    "SELECT getenv('GEMINI_API_KEY')",
    "SELECT * FROM duckdb_settings()",
    "CREATE TABLE x AS SELECT 1",
    "",
])
def test_sql_blocked(con, sql):
    with pytest.raises(UnsafeSQL):
        check_sql(con, sql)
    assert con.execute("SELECT count(*) FROM lotti").fetchall()[0][0] == 5   # nothing changed


def test_tools(con):
    tb = Toolbox(con, as_of=date(2026, 12, 19))
    assert len(tb.open) == 2                       # A3 closed, A4 direct award, A5 already awarded
    assert tb.find_tenders("pulizia", keywords_it=["pulizia", "uffici"])["results"][0]["cig"] == "A1"
    r = tb.find_tenders("pulizia uffici", region="Piemonte")
    assert [x["cig"] for x in r["results"]] == ["A1"]
    assert tb.find_tenders("pulizia", max_value=100000)["results"] == []
    assert tb.run_sql("DROP TABLE lotti")["blocked"]
    out = tb.run_sql("SELECT regione, count(*) n FROM lotti GROUP BY 1 ORDER BY 1")
    assert out["rows"] == [["EMILIA-ROMAGNA", 1], ["PIEMONTE", 4]]
    assert "error" in tb.run_sql("SELECT nope FROM lotti")
    assert "error" in tb.call("predict_tender", {"cig": "A1"})       # no models loaded
    assert "error" in tb.call("no_such_tool", {})


class FakeLLM:
    """Replays a fixed list of JSON replies: tests the loop without any API call."""
    model = "fake"

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def chat_json(self, prompt, validate=None, **kw):
        from gare_copilot.llm.client import LLMResult
        self.prompts.append(prompt)
        data = self.replies.pop(0)
        return LLMResult(data, "", 0.0)


def test_agent_loop(con):
    tb = Toolbox(con, as_of=date(2026, 12, 19))
    llm = FakeLLM([
        {"thought": "count", "tool": "run_sql", "args": {"query": "SELECT count(*) FROM lotti WHERE regione='PIEMONTE'"}},
        {"thought": "done", "tool": "final", "answer": "In Piemonte ci sono 3 lotti.", "out_of_scope": False},
    ])
    tr = Agent(llm, tb).run("Quanti lotti in Piemonte?")
    assert tr.tools_used == ["run_sql"] and tr.steps[0].observation["rows"] == [[4]]
    assert "<observation>" in llm.prompts[1] and tr.answer.endswith("3 lotti.")
    assert tr.llm_calls == 2


def test_agent_step_cap(con):
    tb = Toolbox(con, as_of=date(2026, 12, 19))
    llm = FakeLLM([{"thought": "", "tool": "run_sql", "args": {"query": "SELECT 1"}}] * 10)
    tr = Agent(llm, tb, max_steps=3).run("loop forever")
    assert len(tr.steps) == 3 and tr.error and not tr.answer


def test_agent_cache(con, tmp_path):
    tb = Toolbox(con, as_of=date(2026, 12, 19))
    reply = [{"thought": "", "tool": "final", "answer": "Posso aiutare solo con le gare.", "out_of_scope": True}]
    a = Agent(FakeLLM(reply), tb, cache=tmp_path / "c.json").run("Che tempo fa?")
    b = Agent(FakeLLM([]), tb, cache=tmp_path / "c.json").run("Che tempo fa?")   # empty fake: must use cache
    assert a.answer == b.answer and b.cached_calls == 1 and b.llm_calls == 0


def test_answer_checks():
    assert has_number("Sono stati pubblicati 12.345 lotti", 12345)
    assert has_number("There were 12,345 lots", 12345)
    assert has_number("media di 3,4 offerenti", 3.4) and has_number("average 3.4 bidders", 3.4)
    assert has_number("fino a 140.000 euro (art. 50)", 140000)
    assert not has_number("circa 13.000", 12345, rel=0.001)
    assert 2.0 in numbers_in("pari al 2 per cento")
    assert mentions("È la Provincia di Treviso.", "PROVINCIA DI TREVISO", 2)
    assert not mentions("Comune di Venezia", "PROVINCIA DI TREVISO", 2)


def test_sql_guard_on_views(con):
    con.execute("CREATE TABLE regioni AS SELECT 'TO' AS provincia, 'PIEMONTE' AS regione2")
    con.execute("CREATE VIEW lotti2 AS SELECT l.*, r.regione2 FROM lotti l LEFT JOIN regioni r USING (provincia)")
    with pytest.raises(UnsafeSQL):
        check_sql(con, "SELECT * FROM lotti2")              # not in the allow-list
    check_sql(con, "SELECT g.cig FROM gare g JOIN lotti l USING (cig) WHERE l.cig IN (SELECT cig FROM gare)")
    for bad in ["SELECT * FROM other.main.t", "SELECT * FROM range(10)", "SELECT * FROM main.lotti, x.y"]:
        with pytest.raises(UnsafeSQL):
            check_sql(con, bad)


def test_region_names_and_answer_language():
    from gare_copilot.geo import normalize_region
    from gare_copilot.match.text import detect_lang
    assert normalize_region("Piedmont") == "PIEMONTE" and normalize_region("emilia romagna") == "EMILIA-ROMAGNA"
    assert normalize_region("Regione Lombardia") == "LOMBARDIA" and normalize_region(None) is None
    for en in ["About 24,000 lots were published.", "The average was 5.95 bidders per tender.",
               "Found CIG BDF5943CE9 in Lombardy, worth 400,000 euros."]:
        assert detect_lang(en) == "en", en
    for it in ["La garanzia provvisoria è pari al 2% (art. 106).", "Ecco la gara: CIG BD7975CB63.",
               "Nel 2025 in Lombardia sono stati pubblicati 23.798 lotti."]:
        assert detect_lang(it) == "it", it


def test_answer_language_ignores_listed_titles():
    from gare_copilot.agent.tasks import answer_language
    a = ("I found 88 open tenders for road maintenance. Here are the top 2:\n"
         "1. CIG BDF74434E2: Riqualificazione intersezione stradale, Comune di Alghero (Sardegna), di 402.192 euro.\n"
         "2. CIG BE0086B80E: Manutenzione strade comunali, Comune di Santa Giusta (Sardegna).")
    assert answer_language(a) == "en"
    assert answer_language("CIG BE0086B80E: Manutenzione strade comunali e marciapiedi di Santa Giusta") == "it"
