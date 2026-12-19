"""Find tenders that match a company profile: keyword (BM25), meaning (embeddings), or both (hybrid).

The same class serves the evaluation (a fixed sample of past tenders) and the app (open tenders only).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..db import COMPETITIVE
from .text import BM25Index, detect_lang, fold, rrf, tokenize, top_k


def lot_text(oggetto_lotto: str | None, oggetto_gara: str | None) -> str:
    """Title used for matching: the lot title, plus the tender title when it adds information."""
    a, b = (oggetto_lotto or "").strip(), (oggetto_gara or "").strip()
    if a and b and fold(b) not in fold(a) and fold(a) not in fold(b):
        return f"{a} | {b}"[:600]
    return (a or b)[:600]


def load_corpus(con, where: str = "", sample: int | None = None, seed: int = 42) -> pd.DataFrame:
    """Competitive lots with a usable title. `where` adds SQL conditions (e.g. dates, open tenders only)."""
    cond = f"{COMPETITIVE} AND coalesce(oggetto_lotto, oggetto_gara) IS NOT NULL" + (f" AND {where}" if where else "")
    sql = f"""SELECT cig, oggetto_lotto, oggetto_gara, cod_cpv, descrizione_cpv, importo_lotto, tipo_contratto,
                     stazione_appaltante, provincia, regione, data_pubblicazione, data_scadenza_offerta
              FROM lotti WHERE {cond}"""
    if sample:
        # DuckDB applies USING SAMPLE before WHERE, so sample from a subquery that is already filtered.
        sql = f"SELECT * FROM ({sql}) USING SAMPLE reservoir({int(sample)} ROWS) REPEATABLE ({seed})"
    df = con.sql(sql).df()
    df["text"] = [lot_text(a, b) for a, b in zip(df.oggetto_lotto, df.oggetto_gara)]
    return df.sort_values("cig").reset_index(drop=True)


@dataclass
class Matcher:
    corpus: pd.DataFrame
    doc_vectors: np.ndarray | None = None   # from Embedder.encode(corpus.text, "passage"); None = keyword only
    embedder: object = None

    def __post_init__(self):
        self.bm25 = BM25Index(self.corpus.text.tolist())

    def rank(self, query: str, method: str = "hybrid", k: int = 100, mask: np.ndarray | None = None,
             keyword_query: str | None = None) -> np.ndarray:
        """Indices of the k best documents, best first. method: bm25 | dense | hybrid | auto.
        auto: Italian query -> hybrid; English query -> dense only, unless Italian keywords are given
        (keyword_query, e.g. from the LLM), because English words rarely appear in Italian titles and keyword
        matches on them are mostly noise ("street lighting" -> "STREET FOOD").
        mask: boolean array; documents where it is False are never returned (filters like region or value).
        keyword_query: optional different text for the keyword part (e.g. LLM-expanded Italian keywords),
        while the embedding part still uses the user's own words."""
        kw = keyword_query or query
        n = len(self.corpus)
        if method == "auto":
            method = "hybrid" if (detect_lang(query) == "it" or keyword_query) else "dense"
        allowed = np.ones(n, bool) if mask is None else mask

        def ranked(scores):
            scores = np.where(allowed, scores, -np.inf)
            idx = top_k(scores, min(max(k, 200), n))
            return idx[np.isfinite(scores[idx])]   # drop documents excluded by the filters

        if method == "bm25":
            return ranked(self.bm25.scores(kw))[:k]
        if self.doc_vectors is None or self.embedder is None:
            raise ValueError("dense and hybrid search need doc_vectors and an embedder")
        q = self.embedder.encode([query], kind="query")[0]
        dense = ranked(self.doc_vectors @ q)
        if method == "dense":
            return dense[:k]
        if method == "hybrid":
            bm = ranked(self.bm25.scores(kw))
            fused = rrf([bm, dense], n=n)
            return ranked(np.where(fused > 0, fused, -np.inf))[:k]
        raise ValueError(f"unknown method {method!r}")

    def explain(self, query: str, idx: int) -> list[str]:
        """Words shared by the query and the tender title (after stemming): the 'why' shown to the user."""
        q = set(tokenize(query))
        seen, out = set(), []
        for w in self.corpus.text.iloc[idx].split():
            t = tokenize(w)
            if t and t[0] in q and t[0] not in seen:
                seen.add(t[0])
                out.append(w.strip(",.;:()").lower())
        return out
