from datetime import date

import pytest
from test_agent import con  # noqa: F401  (reuse the small DuckDB fixture)

from gare_copilot.agent import Toolbox
from gare_copilot.agent.agent import Step, Trace
from gare_copilot.app.services import Services, fmt_eur, fmt_pct, law_md, prediction_md, steps_md, tenders_table

PRED = {"cig": "A1", "value_eur": 200000.0, "procedure": "PROCEDURA APERTA", "region": "PIEMONTE",
        "p_discount_zero": 0.06, "discount_if_positive_p10_p50_p90": [0.0, 3.1, 13.0], "expected_discount_pct": 2.9,
        "expected_bidders": 1.8, "p_single_bidder": 0.58, "note": ""}


def test_formats():
    assert fmt_eur(1796321, "it") == "1.796.321 €" and fmt_eur(1796321, "en") == "€1,796,321"
    assert fmt_pct(2.9, "it") == "2,9%" and fmt_pct(2.9, "en") == "2.9%" and fmt_eur(None, "it") == "-"
    it, en = prediction_md(PRED, "it"), prediction_md(PRED, "en")
    assert "2,9%" in it and "13,0%" in it and "solo offerente" in it
    assert "2.9%" in en and "bidders on average" in en and "58%" in en
    many = dict(PRED, expected_bidders=2.7, p_single_bidder=0.78)
    assert "pulls the average up" in prediction_md(many, "en") and "pulls" not in en
    assert prediction_md({"error": "CIG X not found"}, "en").startswith("⚠️")
    law = law_md({"answer": "Il 2 per cento.", "citations": ["art. 106, c. 1-2"], "quote_it": "pari al 2 per cento",
                  "invalid_citations": []}, "it")
    assert "art. 106" in law and "> pari al 2 per cento" in law and "Non è una consulenza legale" in law


def test_table_and_steps():
    df = tenders_table([{"cig": "A1", "title": "Pulizia", "buyer": "Comune", "region": "PIEMONTE",
                         "value_eur": 1000.0, "deadline": "2027-01-15", "why": ["pulizia"]}], "en")
    assert list(df.columns)[:2] == ["CIG", "Title"] and df.iloc[0]["Region"] == "Piemonte"
    tr = Trace("q", steps=[Step("", "run_sql", {"query": "SELECT 1"}, {"rows": [[1]]})], answer="1", llm_calls=2)
    assert "data query" in steps_md(tr, "en") and "query sui dati" in steps_md(tr, "it")


def test_services_search_and_quota(con):  # noqa: F811
    s = Services(Toolbox(con, as_of=date(2026, 12, 19)), daily_limit=2)
    res = s.search("pulizia uffici", "Piemonte", None, None, None)
    assert [r["cig"] for r in res["results"]] == ["A1"] and "pulizia" in res["results"][0]["why"]
    assert s.take_llm_quota() and s.take_llm_quota() and not s.take_llm_quota()
    assert "error" in s.ask_law("Quanto è la garanzia?", "it")       # no LLM configured


def test_ui_builds_and_callbacks_work(con):  # noqa: F811
    gr = pytest.importorskip("gradio")
    from gare_copilot.app.ui import build_ui
    s = Services(Toolbox(con, as_of=date(2026, 12, 19)), data_date=date(2026, 12, 19))
    demo = build_ui(s)
    assert isinstance(demo, gr.Blocks)
    fns = {getattr(f.fn, "__name__", ""): f.fn for f in demo.fns.values()}
    assert fns["resolve_lang"] if "resolve_lang" in fns else True
    msg, table, rows, dd, _ = fns["on_search"]("pulizia uffici", "Piemonte", "—", "—", "auto")
    assert "1 gare aperte" in msg and table["value"].iloc[0]["CIG"] == "A1" and table["visible"]
    msg, table, rows, dd, _ = fns["on_search"]("pulizia uffici", "Piemonte", "—", "< 40.000 €", "it")
    assert rows == [] and not table["visible"]
    assert fns["on_predict"]("A1", "it").startswith("⚠️")            # no models in the test
    hist, _, _ = fns["on_ask"]("Ciao", [], "en")
    assert "not configured" in hist[-1]["content"]
    assert "not configured" in fns["on_law"]("What is the bid bond?", "en")


class FakeLLM:
    provider, model = "fake", "fake"

    def __init__(self):
        self.calls = 0

    def chat_json(self, prompt, schema=None, validate=None, **kw):
        from gare_copilot.llm.client import LLMResult
        self.calls += 1
        return LLMResult({"keywords_it": ["pulizia", "uffici"]}, "", 0.0)


def test_english_search_uses_italian_keywords_once(con, tmp_path):  # noqa: F811
    llm = FakeLLM()
    s = Services(Toolbox(con, as_of=date(2026, 12, 19)), llm=llm, cache_dir=tmp_path, daily_limit=5)
    res = s.search("office cleaning services for public buildings", None, None, None, None)
    assert res["keywords_it"] == "pulizia uffici" and res["results"][0]["cig"] == "A1"
    assert "pulizia" in res["results"][0]["why"]
    s.search("office cleaning services for public buildings", None, None, None, None)
    assert llm.calls == 1                                      # second time from the cache, no quota used
    assert s.search("pulizia uffici", None, None, None, None)["keywords_it"] is None   # Italian: no LLM
    assert llm.calls == 1


def test_law_answer_follows_chosen_language(con, tmp_path):  # noqa: F811
    seen = {}

    class Tools:
        def ask_law(self, question, question_it=None, lang=None):
            seen.update(question=question, question_it=question_it, lang=lang)
            return {"answerable": True, "answer": "ok", "citations": [], "invalid_citations": [], "quote_it": ""}

    s = Services(Tools(), llm=FakeLLM(), cache_dir=tmp_path)
    s.ask_law("Quanto deve essere la garanzia provvisoria?", "en")
    assert seen["lang"] == "en" and seen["question_it"] is None       # Italian question: no rewrite needed


def test_resolve_lang():
    pytest.importorskip("gradio")
    from gare_copilot.app.ui import resolve_lang
    assert resolve_lang("auto", "How large is the bid bond?") == "en"
    assert resolve_lang("auto", "Quanto è la garanzia provvisoria?") == "it"
    assert resolve_lang("en", "Quanto è la garanzia provvisoria?") == "en" and resolve_lang("auto", "") == "it"
