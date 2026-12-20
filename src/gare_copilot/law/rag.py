"""RAG over the procurement code: chunk by paragraph (comma), retrieve, answer with checked citations.

Chunking: Italian laws are numbered: article -> paragraphs ("commi", 1., 2., 3-bis.). A citation like
"art. 106, c. 1" is exactly what an Italian procurement officer expects, so chunks follow commi:
short articles stay whole; long ones are split into groups of consecutive commi (~1,500 characters).
Each chunk starts with the article number and title, which helps both search and the reader.

Answers: the LLM sees only the retrieved chunks and must cite their ids; code then checks every citation was really
retrieved. It answers in the language of the question (Italian or English) and quotes the Italian original, because
the law only exists in Italian and a translation is not legally binding.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..match.text import STOP_LAW, BM25Index, detect_lang, rrf, stem_law, top_k

_COMMA = re.compile(r"^(\d+(?:-[a-z]+)?)\.\s")


@dataclass
class Chunk:
    id: str          # e.g. "art. 106, c. 1-3"
    article: str     # e.g. "106" or "225-bis"
    heading: str
    text: str        # starts with "Art. 106 - heading"
    commi: tuple[str, ...] = ()   # paragraph numbers inside the chunk ("1", "2", "2-bis"); empty = whole article

    @property
    def body(self) -> str:
        return self.text.split("\n", 1)[1] if "\n" in self.text else self.text


def split_commi(text: str) -> list[tuple[str, str]]:
    """[(comma number, text)]. Lines before the first numbered comma belong to comma '0' (rare)."""
    commi: list[tuple[str, list[str]]] = []
    for line in text.split("\n"):
        m = _COMMA.match(line)
        if m or not commi:
            commi.append((m.group(1) if m else "0", [line]))
        else:
            commi[-1][1].append(line)
    return [(n, "\n".join(lines)) for n, lines in commi]


def chunk_article(rec: dict, max_chars: int = 1500) -> list[Chunk]:
    label, heading = rec["label"], rec.get("heading") or ""
    head = f"Art. {label} - {heading}".strip(" -")
    text = rec["text"].strip()
    if not text:
        return []
    if len(text) <= max_chars * 1.2:
        return [Chunk(f"art. {label}", label, heading, f"{head}\n{text}")]   # whole article: commi = ()
    chunks, group, size = [], [], 0

    def flush():
        if not group:
            return
        first, last = group[0][0], group[-1][0]
        cid = f"art. {label}, c. {first}" if first == last else f"art. {label}, c. {first}-{last}"
        chunks.append(Chunk(cid, label, heading, head + "\n" + "\n".join(t for _, t in group), tuple(n for n, _ in group)))

    for n, t in split_commi(text):
        if group and size + len(t) > max_chars:
            flush()
            group, size = [], 0
        if len(t) > max_chars * 2:   # one very long comma (e.g. lists of thresholds): split it in parts
            parts = [t[i:i + max_chars] for i in range(0, len(t), max_chars)]
            for j, part in enumerate(parts, 1):
                chunks.append(Chunk(f"art. {label}, c. {n} ({j}/{len(parts)})", label, heading, f"{head}\n{part}", (n,)))
            continue
        group.append((n, t))
        size += len(t)
    flush()
    return chunks


def load_chunks(path: Path, max_chars: int = 1500) -> list[Chunk]:
    data = json.loads(Path(path).read_text())
    out = []
    for rec in data["articles"]:
        out += chunk_article(rec, max_chars)
    return out


def fuse_with_floor(rankings: list[np.ndarray], n: int, k: int) -> list[int]:
    """Reciprocal rank fusion, but the FIRST result of every ranking is always kept.
    Plain RRF can drop a passage that one method ranks first and the other doesn't rank at all: 1/61 loses to two
    middling ranks (1/70 + 1/75). On the law that dropped art. 50, c. 1 (direct-award limits) for some wordings,
    even though keyword search had it first."""
    fused = [int(i) for i in top_k(rrf(rankings, n=n), k)]
    keep = []
    for r in rankings:
        if len(r) and int(r[0]) not in keep:
            keep.append(int(r[0]))
    out = keep + [i for i in fused if i not in keep]
    return out[:k]


class LawIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray | None = None, embedder=None):
        self.chunks, self.vectors, self.embedder = chunks, vectors, embedder
        self.bm25 = BM25Index([c.text for c in chunks], stop=STOP_LAW, stemmer=stem_law)
        self.by_id = {c.id: c for c in chunks}

    def search(self, query: str, method: str = "auto", k: int = 5, keyword_query: str | None = None) -> list[Chunk]:
        n = len(self.chunks)
        kw = _SELF_REF.sub(" ", keyword_query or query)
        if method == "auto":
            method = "hybrid" if (detect_lang(query) == "it" or keyword_query) else "dense"
        if method == "bm25":
            return [self.chunks[i] for i in top_k(self.bm25.scores(kw), k)]
        q = self.embedder.encode([query], kind="query")[0]
        dense = top_k(self.vectors @ q, max(k, 50))
        if method == "dense":
            return [self.chunks[i] for i in dense[:k]]
        bm = top_k(self.bm25.scores(kw), max(k, 50))
        rankings = [bm, dense]
        if keyword_query:   # an Italian translation exists: search its meaning too (Italian dense is the stronger one)
            q_it = self.embedder.encode([keyword_query], kind="query")[0]
            rankings.append(top_k(self.vectors @ q_it, max(k, 50)))
        return [self.chunks[i] for i in fuse_with_floor(rankings, n, k)]


# --------------------------------------------------------------------------- LLM steps

TRANSLATE_PROMPT = """Rewrite this question about Italian public procurement as a short Italian search query using the
legal vocabulary of the Codice dei contratti pubblici (D.Lgs. 36/2023). Keep the technical terms
(e.g. garanzia provvisoria, subappalto, soglie di rilevanza europea, affidamento diretto, offerta anormalmente bassa).
Do not add the name of the code or "D.Lgs. 36/2023": every article is in it, so it doesn't help the search.

Question: \"\"\"{q}\"\"\"

Reply only with JSON: {{"query_it": "..."}}"""

ANSWER_PROMPT = """You answer questions about the Italian public procurement code (D.Lgs. 36/2023) using ONLY the
sources below. Each source has an id like "art. 106, c. 1-3".

Rules:
- Answer in the SAME LANGUAGE as the question ({lang}). Be concise: 1-4 sentences, include the exact numbers
  (percentages, euro amounts, days) that the sources give.
- Cite the ids of the sources you used in "citations", exactly as written. Never cite anything not listed.
- "quote_it": copy the most relevant Italian sentence from the sources, word for word (max 40 words).
- If the sources do not contain the answer, set "answerable": false, leave "answer" as a short statement that the code
  sources provided don't cover it, and give no citations. Do not use outside knowledge.

Question: \"\"\"{q}\"\"\"

Sources:
{sources}

Reply only with JSON: {{"answerable": true/false, "answer": "...", "citations": ["..."], "quote_it": "..."}}"""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answerable": {"type": "boolean"}, "answer": {"type": "string"},
                   "citations": {"type": "array", "items": {"type": "string"}}, "quote_it": {"type": "string"}},
    "required": ["answerable", "answer", "citations"],
}


def _cache_get(path: Path | None, key: str):
    if path and Path(path).exists():
        return json.loads(Path(path).read_text()).get(key)
    return None


def _cache_put(path: Path | None, key: str, value) -> None:
    if not path:
        return
    p = Path(path)
    data = json.loads(p.read_text()) if p.exists() else {}
    data[key] = value
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1))


_CIT = re.compile(r"art\.?\s*(\d+(?:-[a-z]+)?)(?:\s*,\s*c(?:omma|\.)?\s*([\w\-]+)(?:\s*-\s*([\w\-]+))?)?", re.I)


def _comma_key(c: str) -> tuple[int, int]:
    order = {"": 0, "bis": 1, "ter": 2, "quater": 3, "quinquies": 4, "sexies": 5}
    num, _, suf = c.partition("-")
    return (int(num) if num.isdigit() else -1, order.get(suf, 9))


# The code's own name ("D.Lgs. 36/2023", "codice dei contratti") says nothing about WHICH article: as keywords
# it only matches articles that cite other decrees. Translations often add it, so it is removed before BM25.
_SELF_REF = re.compile(r"\bd\.?\s*lgs\.?\s*(?:n\.?\s*)?36\s*/\s*2023\b|\bcodice\s+dei\s+contratti(?:\s+pubblici)?\b", re.I)


def citation_supported(citation: str, chunks: list[Chunk]) -> bool:
    """A citation is supported if it names a retrieved chunk, or a paragraph INSIDE a retrieved chunk.
    The model often cites more precisely than our chunk ids ("art. 108, c. 5" from chunk "art. 108, c. 5-6"),
    which is good for the user, not an invention."""
    if citation in {c.id for c in chunks}:
        return True
    m = _CIT.search(citation)
    if not m:
        return False
    art, first, last = m.group(1), m.group(2), m.group(3) or m.group(2)
    for c in chunks:
        if c.article != art:
            continue
        if not first or not c.commi:            # whole-article citation, or a chunk holding the whole article
            return True
        if first in c.commi and last in c.commi:
            return True
        keys = [_comma_key(x) for x in c.commi]
        if _comma_key(first) >= min(keys) and _comma_key(last) <= max(keys):
            return True
    return False


def translate_query(client, question: str, cache: Path | None = None) -> str:
    key = f"tr|{client.model}|{question}"
    if (hit := _cache_get(cache, key)) is not None:
        return hit
    res = client.chat_json(TRANSLATE_PROMPT.format(q=question), schema={
        "type": "object", "properties": {"query_it": {"type": "string"}}, "required": ["query_it"]},
        validate=lambda d: None if isinstance(d.get("query_it"), str) and d["query_it"] else "query_it missing")
    if res.data is None:
        raise RuntimeError(f"translation failed: {res.error}")
    _cache_put(cache, key, res.data["query_it"])
    return res.data["query_it"]


def answer(client, question: str, chunks: list[Chunk], cache: Path | None = None, lang: str | None = None) -> dict:
    """Ask the LLM; then check citations in code. Returns the answer plus checks and cost.
    lang: "it" / "en" to force the answer language (in the app it comes from the user's language setting);
    default: detected from the question."""
    forced = lang
    lang = {"it": "Italian", "en": "English"}[lang or detect_lang(question)]
    ids = [c.id for c in chunks]
    key = f"ans|{client.model}|{question}|{'|'.join(ids)}" + (f"|{lang}" if forced else "")
    if (hit := _cache_get(cache, key)) is not None:
        hit = dict(hit)          # the checks run in code, so re-run them: old cache entries get the current rules
        hit["invalid_citations"] = [c for c in hit["citations"] if not citation_supported(c, chunks)]
        hit["narrowed_citations"] = [c for c in hit["citations"] if c not in ids and citation_supported(c, chunks)]
        return hit
    sources = "\n\n".join(f"[{c.id}]\n{c.text}" for c in chunks)

    def check(d):
        if not isinstance(d.get("answerable"), bool) or not isinstance(d.get("answer"), str):
            return "answerable (bool) and answer (string) are required"
        if not isinstance(d.get("citations", []), list):
            return "citations must be a list"
        return None

    res = client.chat_json(ANSWER_PROMPT.format(q=question, lang=lang, sources=sources), schema=ANSWER_SCHEMA,
                           validate=check)
    if res.data is None:
        return {"ok": False, "error": res.error}   # failures are not cached: they are retried next time
    d = res.data
    cited = [c.strip() for c in d.get("citations", [])]
    out = {"ok": True, "answerable": d["answerable"], "answer": d["answer"], "quote_it": d.get("quote_it", ""),
           "citations": cited, "invalid_citations": [c for c in cited if not citation_supported(c, chunks)],
           "narrowed_citations": [c for c in cited if c not in ids and citation_supported(c, chunks)], "retrieved": ids,
           "seconds": round(res.seconds, 2), "tokens_in": res.input_tokens, "tokens_out": res.output_tokens}
    _cache_put(cache, key, out)
    return out


_UNITS = r"\s*(%|per\s*cento|percent|per\s*mille|giorni|days|anni|years|mesi|months|euro|€)"


def key_found(text: str, keys: tuple[str, ...]) -> bool:
    """True if any key fact appears in text. Short numbers ("2", "10") must be followed by a unit, so "art. 2"
    doesn't count as the fact "2%"."""
    t = (text or "").lower()
    for k in keys:
        k = k.lower()
        if k.isdigit() and len(k) <= 2:
            if re.search(rf"(?<![\d.,]){re.escape(k)}{_UNITS}", t):
                return True
        elif re.search(rf"(?<![\d]){re.escape(k)}(?![\d])", t):
            return True
    return False
