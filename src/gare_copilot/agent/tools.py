"""The four tools the agent can use. Each one returns plain JSON-able data (what the LLM sees as an observation).

- find_tenders    open competitive tenders matching a description (the notebook 02 search)
- predict_tender  winning discount and bidders for one tender (the notebook 03 models)
- ask_law         answer from the procurement code with checked citations (the notebook 04 RAG)
- run_sql         read-only SQL over the ANAC tables, for counts, averages and rankings

The tools do the work and the checks; the LLM only decides which tool to call and writes the final answer.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..db import COMPETITIVE
from ..geo import normalize_region
from ..match.matcher import Matcher, load_corpus
from ..match.text import detect_lang

ALLOWED_TABLES = {"lotti", "gare", "aggiudicazioni", "partecipanti", "regioni"}
MAX_ROWS = 30
SQL_TIMEOUT = 30  # seconds

# Functions that read files, the network or settings. Blocked even inside a SELECT.
_BLOCKED_FN = re.compile(
    r"\b(read_\w+|glob|getenv|sniff_\w+|parquet_\w+|query|query_table|load|install|attach|copy|pragma_\w+|"
    r"duckdb_\w+|current_setting|which_secret|http_\w+)\s*\(", re.I)
_CTE = re.compile(r"(?:\bwith\s+(?:recursive\s+)?|,\s*)(\w+)\s+as\s*(?:not\s+materialized\s+|materialized\s+)?\(", re.I)


def open_condition(as_of: date) -> str:
    """SQL condition for a tender that is still open on `as_of`. The deadline alone isn't enough: about 4% of lots
    with a future deadline already have an outcome (awarded or cancelled) in the ANAC data."""
    return (f"data_scadenza_offerta >= DATE '{as_of.isoformat()}' AND esito IS NULL "
            f"AND cig NOT IN (SELECT cig FROM aggiudicazioni)")


class UnsafeSQL(ValueError):
    pass


def _referenced_tables(con, sql: str) -> set[str]:
    """Every table a query reads, from DuckDB's parse tree (json_serialize_sql). Parsing doesn't bind or run the
    query, so it works on views and can't touch any file. A table in another database ("other.main.t") or a
    file path ("'/etc/passwd'") shows up under its own name and fails the allow-list."""
    import json

    tree = json.loads(con.execute("SELECT json_serialize_sql(?)", [sql]).fetchall()[0][0])
    if tree.get("error"):
        raise UnsafeSQL(f"cannot parse: {tree.get('error_message', '')[:200]}")
    found: set[str] = set()

    def walk(o):
        if isinstance(o, dict):
            if o.get("type") == "BASE_TABLE":
                name = o.get("table_name", "")
                found.add(name.lower() if not (o.get("catalog_name") or o.get("schema_name") not in ("", "main"))
                          else f"{o.get('catalog_name')}.{o.get('schema_name')}.{name}")
            elif o.get("type") == "TABLE_FUNCTION":
                found.add("<table function>")
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(tree)
    return found


def check_sql(con, sql: str) -> str:
    """Raise UnsafeSQL unless `sql` is ONE read-only SELECT over the allowed tables. Returns the cleaned SQL.
    Three independent checks, so one mistake in a check doesn't open the database:
    1. DuckDB's own parser says it is a single SELECT statement (no INSERT, DROP, COPY, SET, ATTACH...)
    2. every table it reads is one of ours (no 'file.csv', no other databases)
    3. no function that reads files, the network or settings"""
    import duckdb

    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQL("empty query")
    try:
        stmts = con.extract_statements(sql)
    except duckdb.Error as e:
        raise UnsafeSQL(f"cannot parse: {str(e).splitlines()[0]}") from None
    if len(stmts) != 1:
        raise UnsafeSQL("only one statement is allowed")
    if stmts[0].type != duckdb.StatementType.SELECT:
        raise UnsafeSQL(f"only SELECT is allowed, got {stmts[0].type.name}")
    if m := _BLOCKED_FN.search(sql):
        raise UnsafeSQL(f"function not allowed: {m.group(1)}")
    tables = _referenced_tables(con, sql)    # from DuckDB's parse tree, without running anything
    ctes = {m.group(1).lower() for m in _CTE.finditer(sql)}
    bad = {t for t in tables if t != "<table function>"} - ALLOWED_TABLES - ctes
    if "<table function>" in tables:
        raise UnsafeSQL("table functions are not allowed")
    if bad:
        raise UnsafeSQL(f"tables not allowed: {', '.join(sorted(bad))}")
    return sql


def _num(x, nd=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), nd)


@dataclass
class Toolbox:
    con: object                      # DuckDB connection from gare_copilot.db.connect()
    models: object = None            # TenderModels (notebook 03)
    law_index: object = None         # LawIndex (notebook 04)
    llm: object = None               # used by ask_law only
    embedder: object = None          # multilingual e5; None = keyword search only
    cache_dir: Path | None = None
    as_of: date | None = None        # "open" = deadline on or after this day (default: today)

    def __post_init__(self):
        self.as_of = self.as_of or date.today()
        self.open = load_corpus(self.con, where=open_condition(self.as_of))
        vecs = None
        if self.embedder is not None:
            from ..match.embed import cached_encode
            vecs = cached_encode(self.embedder, self.open.text.tolist(), self.cache_dir, tag="open")
        self.matcher = Matcher(self.open, vecs, self.embedder if vecs is not None else None)

    # ------------------------------------------------------------------ find_tenders
    def find_tenders(self, description: str, keywords_it: str | None = None, region: str | None = None,
                     min_value: float | None = None, max_value: float | None = None,
                     contract_type: str | None = None, k: int = 5) -> dict:
        df = self.open
        mask = np.ones(len(df), bool)
        if region:
            mask &= (df.regione.fillna("") == normalize_region(region)).to_numpy()
        if min_value is not None:
            mask &= (df.importo_lotto.fillna(0) >= float(min_value)).to_numpy()
        if max_value is not None:
            mask &= (df.importo_lotto.fillna(np.inf) <= float(max_value)).to_numpy()
        if contract_type:
            mask &= (df.tipo_contratto.fillna("") == contract_type.strip().upper()).to_numpy()
        if isinstance(keywords_it, (list, tuple)):   # LLMs often send keywords as a list: accept it
            keywords_it = " ".join(map(str, keywords_it))
        method = "auto" if self.matcher.doc_vectors is not None else "bm25"
        kw = keywords_it or (description if detect_lang(description) == "it" else None)
        query = description if method == "auto" else (kw or description)
        idx = self.matcher.rank(query, method, k=int(min(max(k, 1), 10)), mask=mask, keyword_query=kw)
        rows = [{
            "cig": r.cig, "title": r.text[:160], "buyer": (r.stazione_appaltante or "")[:80],
            "region": r.regione, "province": r.provincia, "value_eur": _num(r.importo_lotto, 0),
            "contract_type": r.tipo_contratto, "cpv": r.cod_cpv, "deadline": str(r.data_scadenza_offerta),
        } for r in df.iloc[idx].itertuples()]
        return {"open_lots_matching_filters": int(mask.sum()), "results": rows,
                "note": f"open = deadline on or after {self.as_of} and no outcome yet; titles are data written by buyers"}

    # ------------------------------------------------------------------ predict_tender
    def predict_tender(self, cig: str) -> dict:
        from ..predict.data import FEATURE_SQL
        if self.models is None:
            return {"error": "prediction models not loaded"}
        cig = str(cig).strip().upper()
        df = self.con.execute(f"SELECT * FROM ({FEATURE_SQL}) WHERE cig = ?", [cig]).df()
        if df.empty:
            known = next(iter(self.con.execute("SELECT procedura FROM lotti WHERE cig = ?", [cig]).fetchall()), None)
            if known:
                return {"error": f"CIG {cig} is a '{known[0]}': the models cover competitive procedures only"}
            return {"error": f"CIG {cig} not found"}
        df["data_pubblicazione"] = pd.to_datetime(df["data_pubblicazione"])
        p = self.models.predict(df).iloc[0]
        r = df.iloc[0]
        out = {
            "cig": cig, "value_eur": _num(r.importo_lotto, 0), "procedure": r.procedura, "region": r.regione,
            "p_discount_zero": _num(p.p_zero, 2),
            "discount_if_positive_p10_p50_p90": [_num(p.disc_p10), _num(p.disc_p50), _num(p.disc_p90)],
            "expected_discount_pct": _num(p.expected_discount),
            "expected_bidders": _num(p.expected_bidders),
            "p_single_bidder": _num(p.p_single_bidder, 2),
            "note": "estimate from 2024-2026 awarded competitive lots; the p10-p90 range held ~80% of real discounts in 2026",
        }
        if r.esito == "AGGIUDICATA" and pd.notna(r.ribasso):
            out["actual"] = {"discount_pct": _num(r.ribasso), "bidders": int(r.n_offerenti)
                             if pd.notna(r.n_offerenti) else None}
        return out

    # ------------------------------------------------------------------ ask_law
    def ask_law(self, question: str, question_it: str | None = None, lang: str | None = None) -> dict:
        """lang: language of the ANSWER ("it"/"en"); default: the question's language. The search side always
        follows the question: an English question searches with its Italian rewrite (question_it)."""
        from ..law.rag import answer
        if self.law_index is None or self.llm is None:
            return {"error": "law index or LLM not loaded"}
        kw = question_it if detect_lang(question) == "en" else None
        ctx = self.law_index.search(question, "auto", k=5, keyword_query=kw)
        cache = self.cache_dir / "law_answers.json" if self.cache_dir else None
        res = answer(self.llm, question, ctx, cache, lang=lang or detect_lang(question))
        if not res.get("ok"):
            return {"error": res.get("error", "LLM call failed")}
        return {"answerable": res["answerable"], "answer": res["answer"], "citations": res["citations"],
                "invalid_citations": res["invalid_citations"], "quote_it": res["quote_it"][:400],
                "note": "D.Lgs. 36/2023, text from Normattiva; not legal advice"}

    # ------------------------------------------------------------------ run_sql
    def run_sql(self, query: str) -> dict:
        try:
            sql = check_sql(self.con, query)
        except UnsafeSQL as e:
            return {"error": f"blocked: {e}", "blocked": True}
        timer = threading.Timer(SQL_TIMEOUT, self.con.interrupt)
        timer.start()
        try:
            rel = self.con.sql(f"SELECT * FROM ({sql}) AS q LIMIT {MAX_ROWS + 1}")
            cols, rows = rel.columns, rel.fetchall()
        except Exception as e:  # a wrong column name etc.: the agent reads the error and fixes its query
            return {"error": str(e).splitlines()[0][:300]}
        finally:
            timer.cancel()
        clean = [[(_num(v, 3) if isinstance(v, float) else (str(v) if not isinstance(v, (int, type(None))) else v))
                  for v in row] for row in rows[:MAX_ROWS]]
        return {"columns": cols, "rows": clean, "truncated": len(rows) > MAX_ROWS}

    # ------------------------------------------------------------------
    def call(self, name: str, args: dict) -> dict:
        fn = {"find_tenders": self.find_tenders, "predict_tender": self.predict_tender,
              "ask_law": self.ask_law, "run_sql": self.run_sql}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            return fn(**(args or {}))
        except TypeError as e:   # wrong or missing arguments
            return {"error": f"bad arguments for {name}: {e}"}


SCHEMA = f"""Tables (DuckDB SQL). Text codes are UPPERCASE Italian.
lotti: one row per tender lot (CIG), published 2024 onwards.
  cig, oggetto_gara (tender title), oggetto_lotto (lot title), importo_lotto (base value, EUR), tipo_contratto
  ('LAVORI' works | 'SERVIZI' services | 'FORNITURE' supplies), procedura (e.g. 'PROCEDURA APERTA',
  'PROCEDURA NEGOZIATA SENZA PREVIA PUBBLICAZIONE', 'AFFIDAMENTO DIRETTO'), cod_cpv (sector code, e.g. '90910000-9';
  filter sectors with cod_cpv LIKE '909%'), descrizione_cpv, stazione_appaltante (buyer name), cf_stazione (buyer
  tax code), regione (e.g. 'LOMBARDIA', 'EMILIA-ROMAGNA'), provincia, data_pubblicazione (DATE),
  data_scadenza_offerta (offer deadline, DATE), anno (publication year), esito ('AGGIUDICATA' = awarded), pnrr (BOOLEAN)
aggiudicazioni: one row per awarded CIG: cig, data_aggiudicazione, criterio_aggiudicazione, importo_aggiudicazione,
  ribasso (winning discount, %), n_offerenti (number of bidders)
gare: lotti LEFT JOIN aggiudicazioni (all columns of both): start here for discounts and bidders.
partecipanti: cig, denominazione (company name), codice_fiscale, ruolo
"Competitive" tenders: {COMPETITIVE}. Use it unless the user asks about direct awards."""
