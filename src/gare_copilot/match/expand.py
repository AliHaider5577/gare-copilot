"""Query expansion with an LLM: turn a company profile (any language) into the Italian words buyers actually
write in tender titles.

Why: keyword search (BM25) only finds words that are literally in the title. An English profile ("street lighting")
shares no words with "ILLUMINAZIONE PUBBLICA", and even an Italian profile may use different words from the
bureaucratic ones in titles ("pulizia" vs "servizio di igiene ambientale"). One cheap LLM call per profile
(not per tender) gives the keyword search the right vocabulary. Results are cached, so it costs nothing to re-run.
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA = {
    "type": "object",
    "properties": {"keywords_it": {"type": "array", "items": {"type": "string"}}},
    "required": ["keywords_it"],
}

PROMPT = """You help a company find Italian public tenders (gare d'appalto) that match its business.

Company profile (may be in English or Italian):
\"\"\"{profile}\"\"\"

Write 10 to 15 short Italian keywords or phrases that typically appear in the TITLES of Italian tenders this
company would bid on. Use the vocabulary of Italian public procurement (for example "servizio di", "fornitura di",
"lavori di", technical terms, common synonyms). Do not include place names, years or generic words like "gara".

Reply only with JSON: {{"keywords_it": ["...", "..."]}}"""


def expand_query(client, profile: str, cache_path: Path | None = None) -> str:
    """Return the expanded Italian query (keywords joined by spaces). Uses and updates a JSON cache file."""
    cache = {}
    if cache_path and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text())
    key = f"{client.provider}:{client.model}|{profile}"
    if key in cache:
        return cache[key]

    def check(d):
        kw = d.get("keywords_it")
        return None if isinstance(kw, list) and kw and all(isinstance(x, str) for x in kw) else "keywords_it must be a list of strings"

    res = client.chat_json(PROMPT.format(profile=profile), schema=SCHEMA, validate=check)
    if res.data is None:
        raise RuntimeError(f"LLM expansion failed: {res.error}")
    text = " ".join(res.data["keywords_it"])
    if cache_path:  # only successful answers are cached
        cache[key] = text
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False, indent=1))
    return text
