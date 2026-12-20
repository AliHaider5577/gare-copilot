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
