"""Which ANAC files to download.

ANAC publishes its open data through a CKAN portal (dati.anticorruzione.it/opendata). Each dataset ("package")
lists its files ("resources"). We ask the portal's API for the list instead of hard-coding URLs, because new
monthly files appear every month.

Datasets we use (all CSV, zipped, ';'-separated):
- cig-2024, cig-2025 : one file per month, every tender lot (CIG) published that year  (full snapshot, Jan 2026)
- cig                : monthly "delta" files with new and updated CIG since that snapshot (covers 2026)
- aggiudicazioni     : awards (value, discount, number of bidders): one full file + monthly deltas
- partecipanti       : companies taking part in each CIG: one full file + monthly deltas

Licence: CC BY-SA 4.0, source ANAC. Never commit these files to git.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import requests

API = "https://dati.anticorruzione.it/opendata/api/3/action/package_show"
HEADERS = {"User-Agent": "gare-copilot (portfolio project; github.com/AliHaider5577)"}

# dataset name -> CKAN packages that hold its files
DATASETS: dict[str, list[str]] = {
    "cig": ["cig-2024", "cig-2025", "cig"],
    "aggiudicazioni": ["aggiudicazioni"],
    "partecipanti": ["partecipanti"],
}

# Delta files older than this are already contained in the full snapshots of January 2026.
DELTA_FROM = 20260201

_DATE_PREFIX = re.compile(r"^(\d{8})-")


@dataclass
class Resource:
    dataset: str      # cig / aggiudicazioni / partecipanti
    name: str         # e.g. cig_csv_2025_01 or 20261201-cig_csv
    url: str
    size: int | None  # bytes of the zip, as reported by the portal (may be missing or wrong)
    order: int        # yyyymmdd; a higher value is a newer snapshot (used to keep the latest version of a row)

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


def _order_of(res: dict) -> int:
    m = _DATE_PREFIX.match(res.get("name", ""))
    if m:
        return int(m.group(1))
    date = (res.get("last_modified") or res.get("created") or "1970-01-01")[:10]
    return int(date.replace("-", ""))


def select_resources(dataset: str, package_json: dict, delta_from: int = DELTA_FROM) -> list[Resource]:
    """Pick the CSV zip files of one CKAN package that we need (pure function, easy to test)."""
    out = []
    for r in package_json["result"]["resources"]:
        url = r.get("url", "")
        if not url.endswith(".zip") or "csv" not in (r.get("format", "") + r.get("name", "")).lower():
            continue
        is_delta = bool(_DATE_PREFIX.match(r.get("name", "")))
        order = _order_of(r)
        if is_delta and order < delta_from:
            continue
        try:
            size = int(r["size"]) if r.get("size") else None
        except (TypeError, ValueError):
            size = None
        if size is not None and size < 0:  # the portal reports negative sizes for some files over 2 GB
            size = None
        out.append(Resource(dataset, r["name"], url, size, order))
    return sorted(out, key=lambda x: (x.order, x.name))


def fetch_package(package: str, session: requests.Session | None = None) -> dict:
    s = session or requests.Session()
    resp = s.get(API, params={"id": package}, headers=HEADERS, timeout=60)
    try:
        data = resp.json()
    except ValueError:
        raise RuntimeError(
            f"ANAC portal did not return JSON for package {package!r} (HTTP {resp.status_code}, "
            f"content-type {resp.headers.get('content-type')!r}). Start of the answer:\n{resp.text[:400]}"
        ) from None
    if not data.get("success"):
        raise RuntimeError(f"ANAC portal returned an error for package {package}: {data.get('error')}")
    return data


def plan(datasets: list[str] | None = None) -> list[Resource]:
    """Ask the portal for the current list of files to download."""
    session = requests.Session()
    resources: list[Resource] = []
    for ds in datasets or list(DATASETS):
        for pkg in DATASETS[ds]:
            resources += select_resources(ds, fetch_package(pkg, session))
    return resources
