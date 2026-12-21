"""Gare Copilot on Streamlit (the public demo on Streamlit Community Cloud).

Same tools and texts as the Gradio app (src/gare_copilot/app); only the page layout is Streamlit.
Data: the slim demo copy (`gare-data demo`). Locally it's read from ./demo; on Streamlit Cloud it's downloaded
once from the Hugging Face dataset named in GARE_HF_DATASET.

Run locally:  streamlit run streamlit_app.py
"""

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
st.set_page_config(page_title="Gare Copilot", page_icon="🏛️", layout="wide")

# Secrets (Streamlit Cloud settings or .streamlit/secrets.toml) become environment variables for the LLM client
try:
    for k in ("GEMINI_API_KEY", "GEMINI_MODEL", "GARE_HF_DATASET", "GARE_DAILY_LLM_QUESTIONS"):
        if k in st.secrets and k not in os.environ:
            os.environ[k] = str(st.secrets[k])
except Exception:  # no secrets file: fine locally
    pass


@st.cache_resource(show_spinner=False)
def data_folder() -> Path:
    """Where the demo data lives. Must be decided BEFORE gare_copilot is imported (paths are read at import)."""
    if os.environ.get("GARE_DATA_DIR"):
        return Path(os.environ["GARE_DATA_DIR"]).parent
    local = ROOT / "demo"
    if (local / "data" / "clean" / "lotti.parquet").exists():
        return local
    from huggingface_hub import snapshot_download
    repo = os.environ.get("GARE_HF_DATASET", "AliHaider5577/gare-copilot-demo-data")
    return Path(snapshot_download(repo_id=repo, repo_type="dataset", local_dir=ROOT / "demo_download"))


with st.spinner("Carico i dati · Loading data (first start: about a minute)..."):
    base = data_folder()
    os.environ.setdefault("GARE_DATA_DIR", str(base / "data"))
    os.environ.setdefault("GARE_MODELS_DIR", str(base / "models"))
    os.environ.setdefault("GARE_OPEN_AS_OF", "data")

from gare_copilot.app.services import (  # noqa: E402
    CONTRACT_TYPES,
    EXAMPLES_EN,
    EXAMPLES_IT,
    REGION_CHOICES,
    VALUE_BANDS,
    info_md,
    law_md,
    load_services,
    prediction_md,
    steps_md,
    t,
    tenders_table,
)
from gare_copilot.match.text import detect_lang  # noqa: E402

ALL = "—"


@st.cache_resource(show_spinner=False)
def services():
    return load_services()   # one copy for all visitors: data, models, law index, LLM client


with st.spinner("Carico modelli e indice · Loading models and index..."):
    S = services()

# ---------------------------------------------------------------- header
st.title("🏛️ Gare Copilot")
st.caption("Gare d'appalto pubbliche italiane · Italian public tenders · "
           f"{len(S.tools.open):,} gare aperte al {S.tools.as_of} · open tenders on {S.tools.as_of}")
st.caption("🤖 Assistente basato su intelligenza artificiale (Gemini): le risposte sono generate automaticamente e possono contenere errori. Verifica sempre sui documenti ufficiali. · AI assistant (Gemini): answers are generated automatically and may contain errors. Always check the official documents.")
choice = st.radio("Lingua delle risposte · Answer language", ["auto", "it", "en"], horizontal=True,
                  format_func={"auto": "Auto (come la domanda · same as the question)", "it": "Italiano",
                               "en": "English"}.get)


def lang_for(text: str | None) -> str:
    """Auto: answer in the language the user wrote in. Otherwise the language they picked."""
    return choice if choice != "auto" else (detect_lang(text) if (text or "").strip() else "it")

tab_search, tab_ask, tab_law, tab_info = st.tabs(
    ["🔎 Cerca gare · Find tenders", "💬 Chiedi · Ask", "⚖️ Codice appalti · Law", "ℹ️ Info"])

# ---------------------------------------------------------------- search (no LLM)
with tab_search:
    with st.form("search_form"):
        c1, c2 = st.columns([3, 1])
        desc = c1.text_input("Cosa fa la tua impresa? · What does your company do?",
                             placeholder="es. pulizia di uffici e scuole · e.g. office and school cleaning")
        region = c2.selectbox("Regione · Region", [ALL] + [r.title() for r in REGION_CHOICES])
        c3, c4 = st.columns(2)
        ctype = c3.selectbox("Tipo · Type", [ALL] + [f"{v[0]} · {v[1]}" for v in CONTRACT_TYPES.values()])
        band = c4.selectbox("Importo · Value", list(VALUE_BANDS))
        go = st.form_submit_button("Cerca · Search", type="primary")
    if go:
        st.session_state["search_lang"] = lang_for(desc)
        if not desc.strip():
            st.warning(t("empty", lang_for(desc)))
        else:
            ct = None if ctype == ALL else next(k for k, v in CONTRACT_TYPES.items() if ctype.startswith(v[0]))
            lo, hi = VALUE_BANDS[band]
            st.session_state["results"] = S.search(desc, None if region == ALL else region, ct, lo, hi)
            st.session_state.pop("prediction", None)
    res = st.session_state.get("results")
    lg = st.session_state.get("search_lang", lang_for(desc))
    if res is not None:
        rows = res["results"]
        if not rows:
            st.info(t("no_results", lg))
        else:
            st.write(t("found", lg, n=res["open_lots_matching_filters"], k=len(rows)))
            if res.get("keywords_it"):
                st.caption(t("keywords", lg, kw=res["keywords_it"]))
            if not any(r["why"] for r in rows):
                st.warning(t("weak", lg))
            df = tenders_table(rows, lg)
            df = df[[df.columns[i] for i in (0, 1, 4, 5, 3, 2, 6)]]   # CIG, title, value, deadline, region, buyer, words
            st.dataframe(df, hide_index=True, use_container_width=True,
                         column_config={df.columns[1]: st.column_config.TextColumn(width="large")})
            options = {f"{r['cig']} · {r['title'][:80]}": r["cig"] for r in rows}
            c5, c6 = st.columns([3, 1])
            pick = c5.selectbox("Gara · Tender (CIG)", list(options))
            if c6.button("Prevedi ribasso e offerenti · Predict discount and bidders"):
                st.session_state["prediction"] = S.predict(options[pick])
            if st.session_state.get("prediction"):
                st.markdown(prediction_md(st.session_state["prediction"], lg), unsafe_allow_html=True)

# ---------------------------------------------------------------- agent (LLM)
with tab_ask:
    history = st.session_state.setdefault("chat", [])
    for m in history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    with st.form("ask_form", clear_on_submit=True):
        q = st.text_input("Fai una domanda · Ask a question",
                          placeholder=(EXAMPLES_EN if choice == "en" else EXAMPLES_IT)[0])
        sent = st.form_submit_button("Invia · Send", type="primary")
    with st.expander("Esempi · Examples"):
        st.markdown("\n".join(f"- {e}" for e in EXAMPLES_IT + EXAMPLES_EN))
    if sent and q.strip():
        lg = lang_for(q)
        history.append({"role": "user", "content": q})
        if S.agent is None:
            answer, steps = t("no_llm", lg), None
        elif not S.take_llm_quota():
            answer, steps = t("limit", lg), None
        else:
            with st.spinner("..."):
                tr = S.ask(q, lg)
            answer, steps = tr.answer or f"⚠️ {tr.error}", steps_md(tr, lg)
        history.append({"role": "assistant", "content": answer})
        st.session_state["steps"] = steps
        st.rerun()
    if st.session_state.get("steps"):
        with st.expander("Passaggi dell'agente · Agent steps"):
            st.markdown(st.session_state["steps"], unsafe_allow_html=True)

# ---------------------------------------------------------------- law (LLM)
with tab_law:
    with st.form("law_form"):
        lq = st.text_input("Domanda sul D.Lgs. 36/2023 · Question about D.Lgs. 36/2023",
                           placeholder="es. Quanto deve essere la garanzia provvisoria?")
        asked = st.form_submit_button("Rispondi · Answer", type="primary")
    if asked:
        lg = lang_for(lq)
        if not lq.strip():
            st.warning(t("empty", lg))
        elif S.llm is None:
            st.warning(t("no_llm", lg))
        elif not S.take_llm_quota():
            st.warning(t("limit", lg))
        else:
            with st.spinner("..."):
                st.session_state["law_answer"] = law_md(S.ask_law(lq, lg), lg)
    if st.session_state.get("law_answer"):
        st.markdown(st.session_state["law_answer"], unsafe_allow_html=True)

with tab_info:
    st.markdown(info_md(S))
