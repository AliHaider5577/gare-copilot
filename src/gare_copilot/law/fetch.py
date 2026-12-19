"""Download the procurement code (D.Lgs. 31 marzo 2023, n. 36, current text) from Normattiva's open data API.

Source: dati.normattiva.it, licence CC BY 4.0 (from 1 Jan 2026), credit: Presidenza del Consiglio dei ministri and
Istituto Poligrafico e Zecca dello Stato. Normattiva texts are not official: the Gazzetta Ufficiale prevails.

The API returns one article per request: idArticolo = article number, sottoArticolo = 1 for the article itself,
2 for "-bis", 3 for "-ter"... (e.g. 225 / 2 = art. 225-bis). The current version is returned by default.

Be polite: the API rate-limits bursts (we got blocked after ~400 parallel requests while exploring). So: one request
at a time, a pause between them, retries with growing waits, and every article saved to disk as soon as it arrives,
so an interrupted download resumes where it stopped.
"""

from __future__ import annotations

import html
import json
import re
import time
from html.parser import HTMLParser
from pathlib import Path

import requests

API = "https://api.normattiva.it/t/normattiva.api/bff-opendata/v1/api/v1/atto/dettaglio-atto"
ACT = {"dataGU": "2023-03-31", "codiceRedazionale": "23G00044"}   # D.Lgs. 36/2023 (Codice dei contratti pubblici)
LAST_ARTICLE = 229
SUFFIX = {1: "", 2: "-bis", 3: "-ter", 4: "-quater", 5: "-quinquies", 6: "-sexies"}
HEADERS = {"User-Agent": "gare-copilot (portfolio project; github.com/AliHaider5577)", "Content-Type": "application/json"}


class _TextExtractor(HTMLParser):
    """HTML of one article -> (number, heading, text with one line per paragraph)."""

    def __init__(self):
        super().__init__()
        self.num, self.heading, self.parts = [], [], []
        self._where = None

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class", "")
        if "article-num-akn" in cls:
            self._where = "num"
        elif "article-heading-akn" in cls:
            self._where = "heading"
        elif tag in ("br", "p", "div", "li"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("h2", "div") and self._where in ("num", "heading"):
            self._where = None

    def handle_data(self, data):
        {"num": self.num, "heading": self.heading}.get(self._where, self.parts).append(data)


def parse_article(article_html: str) -> dict:
    p = _TextExtractor()
    p.feed(html.unescape(article_html))
    clean = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
    lines = [clean(x) for x in "".join(p.parts).split("\n")]
    text = "\n".join(x for x in lines if x)
    if "IL PRESIDENTE DELLA REPUBBLICA" in text:          # article 1 also carries the decree's preamble
        cut = text.find("Art. 1.") if "Art. 1." in text else text.find("Articolo 1.")
        text = text[cut:] if cut >= 0 else text
        text = re.sub(r"^(Art\. 1\.|Articolo 1\.)\s*Principio del risultato\.?\s*", "", text)
    heading = clean("".join(p.heading)).strip("() ").strip()
    if not heading and "Principio del risultato" in "".join(p.parts)[:6000]:
        heading = "Principio del risultato"
    return {"num": clean("".join(p.num)), "heading": heading, "text": text.replace("((", "").replace("))", "")}


def _get(session: requests.Session, art: int, sub: int, retries: int = 5) -> dict | None:
    body = {**ACT, "idArticolo": art, "sottoArticolo": sub, "versione": 0}
    for attempt in range(retries):
        try:
            r = session.post(API, json=body, headers=HEADERS, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()["data"]["atto"]
        except (requests.RequestException, ValueError, KeyError) as e:
            wait = 5 * 2 ** attempt
            print(f"  art {art}/{sub}: {e} -> retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Normattiva API keeps failing for article {art}/{sub}; run the command again later")


def download_code(out_dir: Path, pause: float = 1.0) -> Path:
    """Fetch every article into out_dir/articles/*.json, then merge into out_dir/dlgs36_2023.json."""
    art_dir = out_dir / "articles"
    art_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    for art in range(1, LAST_ARTICLE + 1):
        for sub in range(1, 7):
            f = art_dir / f"{art:03d}_{sub}.json"
            missing = art_dir / f"{art:03d}_{sub}.none"
            if f.exists() or missing.exists():
                if missing.exists():
                    break
                continue
            data = _get(session, art, sub)
            time.sleep(pause)
            if data is None:
                missing.touch()
                break
            parsed = parse_article(data["articoloHtml"])
            label = f"{art}{SUFFIX.get(sub, f'.{sub}')}"
            rec = {"id": f"art. {label}", "article": art, "sub": sub, "label": label, **parsed,
                   "in_force_from": data.get("articoloDataInizioVigenza")}
            f.write_text(json.dumps(rec, ensure_ascii=False))
            print(f"art. {label:12} {parsed['heading'][:70]}")
    records = [json.loads(p.read_text()) for p in sorted(art_dir.glob("*.json"))]
    out = out_dir / "dlgs36_2023.json"
    meta = {"act": "D.Lgs. 31 marzo 2023, n. 36 - Codice dei contratti pubblici (testo vigente)",
            "source": "Normattiva open data (dati.normattiva.it), CC BY 4.0, Presidenza del Consiglio dei ministri - "
                      "Istituto Poligrafico e Zecca dello Stato. Testo non ufficiale: fa fede la Gazzetta Ufficiale.",
            "downloaded": time.strftime("%Y-%m-%d"), "articles": records}
    out.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return out
