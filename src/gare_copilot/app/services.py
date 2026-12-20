"""Everything the app needs, loaded once, plus the functions that turn tool results into text for people.

The formatting functions are plain Python (no Gradio), so they are unit-tested like the rest of the project.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from ..geo import REGIONS

log = logging.getLogger("gare_copilot.app")
REGION_CHOICES = sorted(REGIONS)
CONTRACT_TYPES = {"LAVORI": ("Lavori", "Works"), "SERVIZI": ("Servizi", "Services"),
                  "FORNITURE": ("Forniture", "Supplies")}

T = {  # short UI texts in both languages
    "no_results": ("Nessuna gara aperta trovata con questi filtri.", "No open tenders found with these filters."),
    "found": ("{n} gare aperte rispettano i filtri; ecco le {k} più pertinenti.",
              "{n} open tenders pass the filters; here are the {k} most relevant."),
    "keywords": ("Parole italiane usate per la ricerca: {kw}", "Italian words used for the search: {kw}"),
    "weak": ("Poche parole in comune con i titoli delle gare: i risultati potrebbero essere poco pertinenti. "
             "Prova a descrivere l'attività con parole italiane.",
             "Few words in common with tender titles, so these results may not be relevant. "
             "Try describing the business in Italian words."),
    "no_llm": ("Questa funzione usa un modello linguistico (Gemini) che non è configurato: imposta GEMINI_API_KEY.",
               "This feature needs a language model (Gemini), which is not configured: set GEMINI_API_KEY."),
    "limit": ("Limite giornaliero di domande raggiunto per questa demo. Riprova domani.",
              "Daily question limit reached for this demo. Please try again tomorrow."),
    "empty": ("Scrivi una domanda.", "Please write a question."),
    "pick_cig": ("Scegli prima una gara dalla tabella.", "Pick a tender from the table first."),
    "disclaimer_law": ("Non è una consulenza legale. Fonte: Normattiva (testo non ufficiale; fa fede la Gazzetta Ufficiale).",
                       "Not legal advice. Source: Normattiva (unofficial text; the Gazzetta Ufficiale prevails)."),
}


VALUE_BANDS = {  # simpler than two number boxes, and matches the thresholds companies think in
    "—": (None, None),
    "< 40.000 €": (None, 40_000),
    "40.000 – 140.000 €": (40_000, 140_000),
    "140.000 – 1.000.000 €": (140_000, 1_000_000),
    "1 – 5,4 M €": (1_000_000, 5_382_000),
    "> 5,4 M € (soglia UE · EU threshold)": (5_382_000, None),
}

EXAMPLES_IT = [
    "Trova gare aperte per manutenzione del verde pubblico in Toscana e dimmi il ribasso previsto per la migliore.",
    "Quanti lotti competitivi di lavori sono stati pubblicati in Puglia nel 2025?",
    "Qual è la garanzia provvisoria richiesta per partecipare a una gara?",
]
EXAMPLES_EN = [
    "Find open tenders for IT security services in Lombardy.",
    "Which region had the most competitive tenders for cleaning services in 2025?",
    "Can a contracting authority directly award a 100,000 euro services contract?",
]


def t(key: str, lang: str, **kw) -> str:
    return T[key][0 if lang == "it" else 1].format(**kw)


def fmt_eur(v, lang: str) -> str:
    if v is None or pd.isna(v):
        return "-"
    s = f"{float(v):,.0f}"
    return f"{s.replace(',', '.')} €" if lang == "it" else f"€{s}"


def fmt_num(x, lang: str, nd: int = 1) -> str:
    if x is None or pd.isna(x):
        return "-"
    s = f"{float(x):,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".") if lang == "it" else s


def fmt_pct(x, lang: str, nd: int = 1) -> str:
    return "-" if x is None else f"{fmt_num(x, lang, nd)}%"


def tenders_table(results: list[dict], lang: str) -> pd.DataFrame:
    it = lang == "it"
    cols = ["CIG", "Oggetto" if it else "Title", "Stazione appaltante" if it else "Buyer",
            "Regione" if it else "Region", "Importo" if it else "Value", "Scadenza" if it else "Deadline",
            "Parole in comune" if it else "Shared words"]
    rows = [[r["cig"], r["title"][:110] + ("…" if len(r["title"]) > 110 else ""), r["buyer"], (r["region"] or "").title(), fmt_eur(r["value_eur"], lang),
             str(r["deadline"])[:10], ", ".join(r.get("why", []))] for r in results]
    return pd.DataFrame(rows, columns=cols)


def prediction_md(p: dict, lang: str) -> str:
    it = lang == "it"
    if "error" in p:
        return f"⚠️ {p['error']}"
    lo, mid, hi = p["discount_if_positive_p10_p50_p90"]
    lines = [
        f"### {'Previsione per' if it else 'Prediction for'} CIG {p['cig']}",
        f"{'Importo a base di gara' if it else 'Base value'}: **{fmt_eur(p['value_eur'], lang)}** · {p['procedure'].title()}",
        "",
        f"- **{'Ribasso vincente atteso' if it else 'Expected winning discount'}: {fmt_pct(p['expected_discount_pct'], lang)}**",
        f"- {'Se il ribasso è positivo, 8 casi su 10 tra' if it else 'If the discount is positive, 8 cases in 10 fall between'} "
        f"**{fmt_pct(lo, lang)}** {'e' if it else 'and'} **{fmt_pct(hi, lang)}** ({'mediana' if it else 'median'} {fmt_pct(mid, lang)})",
        f"- {'Probabilità di ribasso 0%' if it else 'Chance of a 0% discount'}: {fmt_pct(100 * p['p_discount_zero'], lang, 0)}",
        f"- **{'Probabilità di un solo offerente' if it else 'Chance of a single bidder'}: {fmt_pct(100 * p['p_single_bidder'], lang, 0)}** · "
        f"{'offerenti in media' if it else 'bidders on average'}: {fmt_num(p['expected_bidders'], lang)}",
    ]
    if p["p_single_bidder"] >= 0.5 and p["expected_bidders"] >= 2:
        lines.append(f"  <small>{'Spesso un solo offerente, ma le gare simili che attirano concorrenza ne hanno molti: per questo la media è più alta.' if it else 'Often a single bidder, but similar tenders that do attract competition get many bidders, which pulls the average up.'}</small>")
    if p.get("actual"):
        a = p["actual"]
        lines.append(f"- {'Esito reale' if it else 'Actual outcome'}: {fmt_pct(a['discount_pct'], lang)}, "
                     f"{a['bidders']} {'offerenti' if it else 'bidders'}")
    lines += ["", f"<small>{'Stima da un modello addestrato sulle gare competitive aggiudicate 2024-2026; non è una garanzia.' if it else 'Estimate from a model trained on competitive tenders awarded in 2024-2026; not a guarantee.'}</small>"]
    return "\n".join(lines)


def law_md(res: dict, lang: str) -> str:
    if "error" in res:
        return f"⚠️ {res['error']}"
    it = lang == "it"
    out = [res["answer"], ""]
    if res.get("citations"):
        out.append(f"**{'Fonti' if it else 'Sources'}:** D.Lgs. 36/2023, " + "; ".join(res["citations"]))
    if res.get("quote_it"):
        out.append(f"\n> {res['quote_it']}")
    if res.get("invalid_citations"):
        out.append(f"\n⚠️ {'Citazioni non verificate' if it else 'Unverified citations'}: {', '.join(res['invalid_citations'])}")
    out.append(f"\n<small>{t('disclaimer_law', lang)}</small>")
    return "\n".join(out)


TOOL_NAMES = {"find_tenders": ("ricerca gare", "tender search"), "predict_tender": ("previsione", "prediction"),
              "ask_law": ("codice appalti", "procurement code"), "run_sql": ("query sui dati", "data query")}


def steps_md(trace, lang: str) -> str:
    """The agent's steps, so a user can see where each number came from. Blank lines between items: Markdown
    would otherwise merge them into one paragraph."""
    it = lang == "it"
    if not trace.steps:
        return "_" + ("Nessuno strumento usato." if it else "No tools used.") + "_"
    blocks = []
    for i, s in enumerate(trace.steps, 1):
        name = TOOL_NAMES.get(s.tool, (s.tool, s.tool))[0 if it else 1]
        lines = [f"**{i}. {name}**", f"`{json.dumps(s.args, ensure_ascii=False)[:300]}`"]
        obs = s.observation or {}
        if "error" in obs:
            lines.append(f"⚠️ {obs['error']}")
        elif s.tool == "run_sql":
            rows = obs.get("rows", [])
            lines.append(f"→ {len(rows)} {'righe' if it else 'rows'}: `{json.dumps(rows[:3], ensure_ascii=False)[:200]}`")
        elif s.tool == "find_tenders":
            lines.append("→ " + ", ".join(r["cig"] for r in obs.get("results", [])))
        elif s.tool == "predict_tender" and "expected_discount_pct" in obs:
            lines.append(f"→ {'ribasso atteso' if it else 'expected discount'} {obs['expected_discount_pct']}%, "
                         f"{'offerenti' if it else 'bidders'} {obs['expected_bidders']}")
        elif s.tool == "ask_law" and obs.get("citations"):
            lines.append("→ " + "; ".join(obs["citations"]))
        blocks.append("  \n".join(lines))          # two spaces + newline = line break inside one block
    calls = trace.llm_calls + trace.cached_calls
    blocks.append(f"<small>{calls} {'chiamate al modello' if it else 'model calls'} · {trace.seconds:.1f} s</small>")
    return "\n\n".join(blocks)


@dataclass
class Services:
    tools: object                       # agent.Toolbox
    agent: object | None = None         # agent.Agent, None without an LLM
    llm: object | None = None
    cache_dir: Path | None = None
    data_date: date | None = None       # when the ANAC data was built
    daily_limit: int = int(os.environ.get("GARE_DAILY_LLM_QUESTIONS", "300"))
    _used: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # One DuckDB connection is shared by every visitor; a connection must not run two queries at once.
    db_lock: threading.RLock = field(default_factory=threading.RLock)

    def take_llm_quota(self) -> bool:
        """A public demo shares one free API key: cap the LLM questions per day so one visitor can't use it up."""
        with self._lock:
            today = date.today().isoformat()
            used = self._used.get(today, 0)
            if used >= self.daily_limit:
                return False
            self._used = {today: used + 1}
            return True

    def search(self, description: str, region: str | None, contract_type: str | None,
               min_value: float | None, max_value: float | None, k: int = 10) -> dict:
        keywords = self.italian_keywords(description)
        with self.db_lock:
            res = self.tools.find_tenders(description, keywords_it=keywords, region=region or None,
                                          contract_type=contract_type or None, min_value=min_value or None,
                                          max_value=max_value or None, k=k)
        corpus = self.tools.open
        pos = {c: i for i, c in enumerate(corpus.cig)}
        for r in res["results"]:
            r["why"] = self.tools.matcher.explain(keywords or description, pos[r["cig"]])[:6]
        res["keywords_it"] = keywords
        return res

    def italian_keywords(self, description: str) -> str | None:
        """English descriptions: one LLM call turns them into the words Italian tender titles use (notebook 02:
        English precision@10 went from 0.51 to 0.80). Italian descriptions need no LLM. Cached, and skipped
        (meaning-only search) if there's no LLM, the daily cap is reached, or the call fails."""
        from ..match.expand import expand_query
        from ..match.text import detect_lang
        if self.llm is None or detect_lang(description) != "en":
            return None
        cache = self.cache_dir / "expansions.json" if self.cache_dir else None
        try:
            if cache and cache.exists() and f"{self.llm.provider}:{self.llm.model}|{description}" in json.loads(cache.read_text()):
                return expand_query(self.llm, description, cache)        # cached: free, no quota used
            if not self.take_llm_quota():
                return None
            return expand_query(self.llm, description, cache)
        except Exception as e:    # search still works (meaning only); the reason goes to the server log
            log.warning("Italian keyword expansion failed: %s: %s", type(e).__name__, e)
            return None

    def predict(self, cig: str) -> dict:
        with self.db_lock:
            return self.tools.predict_tender(cig)

    def ask(self, question: str, lang: str):
        """Run the agent. The lock covers the whole run: its tools share the database connection."""
        with self.db_lock:
            return self.agent.run(question, lang=lang)

    def ask_law(self, question: str, lang: str) -> dict:
        from ..law.rag import translate_query
        if self.llm is None:
            return {"error": t("no_llm", lang)}
        from ..match.text import detect_lang
        q_it = None
        if detect_lang(question) == "en":     # the law is in Italian: search with an Italian rewrite
            q_it = translate_query(self.llm, question, self.cache_dir / "law_translations.json" if self.cache_dir else None)
        with self.db_lock:
            return self.tools.ask_law(question, question_it=q_it, lang=lang)   # answer in the chosen language


def info_md(s: Services) -> str:
    return f"""
### Gare Copilot

**IT:** assistente per le imprese che partecipano agli appalti pubblici italiani: trova gare aperte, stima il ribasso
vincente e il numero di concorrenti, risponde sul Codice dei contratti con le citazioni degli articoli.

**EN:** an assistant for companies bidding on Italian public tenders: it finds open tenders, estimates the winning
discount and the number of competitors, and answers questions on the procurement code with article citations.

| | |
|---|---|
| Tender data | ANAC open data (dati.anticorruzione.it), CC BY-SA 4.0 · built on **{s.data_date}** · 2024 onwards |
| Open tenders | **{len(s.tools.open):,}** competitive lots open on **{s.tools.as_of}** (deadline not passed, no outcome yet) |
| Law | D.Lgs. 36/2023 from Normattiva open data, CC BY 4.0 · unofficial text |
| Search | BM25 + multilingual-e5-small (local) |
| Predictions | scikit-learn gradient boosting, calibrated p10-p90 range (~80% coverage on 2026 tenders) |
| Language model | {getattr(s.llm, 'model', 'not configured')} · used only for the agent and the law tab |

**Limits:** predictions are estimates, not guarantees · law answers are not legal advice · ANAC data can be incomplete
or late (about 4% of lots with a future deadline were already awarded, so they are excluded).

Code and evaluation: [github.com/AliHaider5577/gare-copilot](https://github.com/AliHaider5577/gare-copilot)
"""


def load_services(root: Path | None = None) -> Services:
    """Load data, models, law index and (if a key is set) the LLM. Takes ~20 s the first time (embeddings are cached)."""
    from ..agent import Agent, Toolbox
    from ..db import connect
    from ..law.rag import LawIndex, load_chunks
    from ..llm import get_client, load_env_file
    from ..match.embed import Embedder, cached_encode
    from ..paths import CLEAN, DATA, MODELS, ROOT
    from ..predict import TenderModels

    root = root or ROOT
    load_env_file(root)
    cache = DATA / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    con = connect()
    emb = Embedder()
    models_path = MODELS / "tender_models.joblib"
    models = TenderModels.load(models_path) if models_path.exists() else None
    law_file = DATA / "law" / "dlgs36_2023.json"
    law_index = None
    if law_file.exists():
        chunks = load_chunks(law_file)
        law_index = LawIndex(chunks, cached_encode(emb, [c.text for c in chunks], cache, tag="law"), emb)
    try:
        llm = get_client()
    except ValueError:
        llm = None
    info = CLEAN / "build_info.json"
    built = (date.fromisoformat(json.loads(info.read_text())["data_date"]) if info.exists()
             else date.fromtimestamp((CLEAN / "lotti.parquet").stat().st_mtime))
    # A demo with a fixed data snapshot shows tenders open on the data date (otherwise the list empties over time);
    # with fresh data, "open" means open today.
    as_of = built if os.environ.get("GARE_OPEN_AS_OF") == "data" else date.today()
    tools = Toolbox(con, models=models, law_index=law_index, llm=llm, embedder=emb, cache_dir=cache, as_of=as_of)
    agent = Agent(llm, tools, cache=cache / "agent_llm.json") if llm else None
    return Services(tools, agent, llm, cache, built)
