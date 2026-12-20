"""Runs the real streamlit_app.py page headless (Streamlit's AppTest), with the small test database."""
from datetime import date
from pathlib import Path

import pytest
from test_agent import con  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(con, monkeypatch, tmp_path):  # noqa: F811
    testing = pytest.importorskip("streamlit.testing.v1")
    from gare_copilot.agent import Toolbox
    from gare_copilot.app import services

    fake = services.Services(Toolbox(con, as_of=date(2026, 12, 19)), data_date=date(2026, 12, 19))
    monkeypatch.setattr(services, "load_services", lambda root=None: fake)
    monkeypatch.setenv("GARE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = testing.AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_page_and_search(app):
    assert "2 gare aperte" in app.caption[0].value
    app.text_input[0].input("pulizia uffici")
    app.selectbox[0].select("Piemonte")
    app.button[0].click()            # form submit: Cerca · Search
    app.run()
    assert not app.exception, app.exception
    assert "1 gare aperte" in app.markdown[0].value
    df = app.dataframe[0].value
    assert df.iloc[0]["CIG"] == "A1"


def test_ask_without_llm(app):
    ask_input = [w for w in app.text_input if "domanda" in w.label][0]
    ask_input.input("Quanti lotti in Piemonte?")
    [b for b in app.button if "Invia" in b.label][0].click()
    app.run()
    assert not app.exception, app.exception
    assert any("not configured" in m.markdown[0].value or "non è configurato" in m.markdown[0].value
               for m in app.chat_message)


def test_law_tab_with_llm(app):
    """Regression: a form key and a session_state key had the same name ("law") and the tab crashed."""
    from gare_copilot.app import services
    fake = services.load_services()
    fake.llm = object()                               # "configured"; the toolbox has no law index -> error text
    q = [w for w in app.text_input if "D.Lgs" in w.label][0]
    q.input("Quanto deve essere la garanzia provvisoria?")
    [b for b in app.button if "Rispondi" in b.label][0].click()
    app.run()
    assert not app.exception, app.exception
    texts = [m.value for m in app.markdown] + [w.value for w in app.warning]
    assert any("not loaded" in x or "⚠️" in x or "not configured" in x for x in texts), texts
    fake.llm = None


def test_no_widget_key_reused_as_state(app):
    import re
    src = (ROOT / "streamlit_app.py").read_text()
    forms = set(re.findall(r'st\.form\("([^"]+)"', src))
    states = set(re.findall(r'session_state(?:\.get\(|\.setdefault\(|\[)"([^"]+)"', src))
    assert forms and not forms & states, forms & states


def test_auto_language_follows_the_question(app):
    ask_input = [w for w in app.text_input if "domanda" in w.label][0]
    ask_input.input("How many open tenders are there in Piedmont?")
    [b for b in app.button if "Invia" in b.label][0].click()
    app.run()
    assert not app.exception, app.exception
    assert "not configured" in app.chat_message[-1].markdown[0].value     # English question -> English reply
