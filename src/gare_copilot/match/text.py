"""Italian-aware text helpers and a fast BM25 keyword index.

Tender titles are Italian, uppercase, full of abbreviations and legal phrases ("AFFIDAMENTO DEL SERVIZIO DI...").
Keyword search needs three small steps to work on them:
1. remove accents (CAPACITÀ -> capacita) and lowercase,
2. drop very common words: Italian grammar words plus procurement boilerplate that appears in every title,
3. a light stemmer that cuts the last vowel, so servizio / servizi -> serviz and manutenzione / manutenzioni ->
   manutenzion. Crude, but it joins singular and plural, which is most of what matters for titles.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

STOP_GRAMMAR_IT = set("""
a ad al allo ai agli alla alle anche che chi ci col con contro cui da dal dallo dai dagli dalla dalle de dei del
dell della delle dello degli di e ed fra gli i il in la le lo ma ne nel nello nei negli nella nelle non o od per
piu po se senza si sia su sul sullo sui sugli sulla sulle tra un una uno questo questa quello quella cosi come
""".split())
# Words that appear in almost every TENDER TITLE ("affidamento del servizio di...") carry no information there.
# In the LAW they are the key terms ("affidamento diretto", "procedura aperta", "lotti"), so the law index must
# not drop them (notebook 04 found this the hard way).
STOP_TITLES_IT = set("""
affidamento affidamenti procedura procedure gara gare lotto lotti servizio servizi fornitura forniture lavori
lavoro appalto appalti anno anni periodo mesi mese durata ai sensi art comma lett lettera dlgs d lgs n nr
relativo relativa relativi relative presso diretto diretta aperta negoziata cig cup euro iva oltre ente comune
""".split())
STOP_IT = STOP_GRAMMAR_IT | STOP_TITLES_IT
STOP_EN = set("""a an the and or of to in on at for with is are we our you your us provide provides offer offers
company companies public bodies body including also such as from by all any other""".split())
STOP = STOP_IT | STOP_EN               # for tender titles
STOP_LAW = STOP_GRAMMAR_IT | STOP_EN   # for the procurement code

_word = re.compile(r"[a-z0-9]+")


def fold(text: str) -> str:
    """Lowercase and remove accents."""
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def stem(w: str) -> str:
    return w[:-1] if len(w) > 4 and w[-1] in "aeio" else w


_LAW_SUFFIXES = sorted("""amento amenti imento imenti azione azioni mente are ere ire ato ata ati ate ito ita iti ite
uto uta uti ute ando endo ante anti ente enti abile ibile ono ano""".split(), key=len, reverse=True)


def stem_law(w: str) -> str:
    """Stronger stemmer for the law text: questions use verbs ("affidare direttamente") where the law
    uses nouns ("affidamento diretto"). Both become "affid" + "dirett". Short words are left alone."""
    for suf in _LAW_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return stem(w[: -len(suf)])
    return stem(w)


def tokenize(text: str, stop: set[str] = STOP, stemmer=stem) -> list[str]:
    return [stemmer(w) for w in _word.findall(fold(text)) if w not in stop and len(w) > 1]


class BM25Index:
    """BM25 with an inverted index: a query only touches the documents that contain its words,
    so searching 100k titles takes milliseconds instead of a loop over every document."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75, stop: set[str] = STOP, stemmer=stem):
        self.k1, self.b, self.stop, self.stemmer = k1, b, stop, stemmer
        self.n = len(docs)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(self.n, dtype=np.float32)
        for i, d in enumerate(docs):
            toks = tokenize(d, self.stop, self.stemmer)
            lengths[i] = len(toks)
            for w, f in Counter(toks).items():
                self.postings[w].append((i, f))
        self.norm = self.k1 * (1 - self.b + self.b * lengths / max(lengths.mean(), 1e-9))
        self.idf = {w: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for w in set(tokenize(query, self.stop, self.stemmer)):
            p = self.postings.get(w)
            if not p:
                continue
            idx = np.fromiter((i for i, _ in p), dtype=np.int64, count=len(p))
            tf = np.fromiter((f for _, f in p), dtype=np.float32, count=len(p))
            s[idx] += self.idf[w] * tf * (self.k1 + 1) / (tf + self.norm[idx])
        return s


# "a" and "services" are left out: "a" is also Italian ("fino a"), "servizi"/"services" don't tell much.
_IT_HINTS = set("""di della delle dei degli del per con il lo la gli le un una e ed nel nella sono siamo offriamo
forniamo impresa si i al alla quale quali quanto quanta come cosa chi deve devono puo possono fino tra dopo
che non anche gara gare lotto lotti ribasso offerenti ecco previsto prevista stazione appaltante""".split())
_EN_HINTS = set("""the of and for with we our an to is are provide supply company what how when
which who can must does do apply rules between was were there this that these those has have been by from at on
or not only about it its than more most should would will be any each
tender tenders bidder bidders discount expected found worth euros lots buyer awarded contract""".split())


def detect_lang(text: str) -> str:
    """'it' or 'en' from common function words: enough to route a one-sentence profile, no library needed."""
    words = _word.findall(fold(text))
    it = sum(w in _IT_HINTS for w in words)
    en = sum(w in _EN_HINTS for w in words)
    return "en" if en > it else "it"


def rrf(rankings: list[np.ndarray], k: int = 60, n: int | None = None) -> np.ndarray:
    """Reciprocal Rank Fusion of several rankings (each an array of document indices, best first).
    Returns a score per document; only ranks matter, so scales of the original scores don't."""
    n = n or (max(int(r.max()) for r in rankings if len(r)) + 1)
    out = np.zeros(n, dtype=np.float32)
    for r in rankings:
        out[r] += 1.0 / (k + np.arange(1, len(r) + 1))
    return out


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]
