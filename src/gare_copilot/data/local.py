"""Use ANAC zip files downloaded by hand in a browser.

Why: the ANAC portal sits behind a web firewall that rejects scripts (Python, curl) with "Request Rejected".
It serves the same open-data files to normal browsers, so we download them in the browser and convert them here.

The file name tells us which dataset it is and how new it is:
    cig_csv_2025_01.zip             -> cig, yearly snapshot (published Jan 2026)
    20261201-cig_csv.zip            -> cig, monthly update of 1 Dec 2026
    aggiudicazioni_csv.zip          -> awards, full file (Jan 2026)
    20261201-aggiudicazioni_csv.zip -> awards, monthly update
    partecipanti_csv.zip / 20261201-partecipanti_csv.zip -> participants
"""

from __future__ import annotations

import re
from pathlib import Path

from .catalog import Resource

# Publication dates of the full snapshots on the portal (used to order them before the monthly updates).
FULL_SNAPSHOT_ORDER = {"cig": 20260116, "aggiudicazioni": 20260115, "partecipanti": 20260123}

_YEARLY = re.compile(r"^cig_csv_(\d{4})_(\d{2})\.zip$")
_DELTA = re.compile(r"^(\d{8})-(cig|aggiudicazioni|partecipanti)_csv\.zip$")
_FULL = re.compile(r"^(aggiudicazioni|partecipanti)_csv\.zip$")


def resource_from_file(path: Path) -> Resource | None:
    """Recognise an ANAC CSV zip by its name; None for anything else (JSON zips, other files)."""
    name = path.name
    # Browsers add " (1)" to repeated downloads: ignore that suffix.
    name = re.sub(r" \(\d+\)(?=\.zip$)", "", name)
    if m := _YEARLY.match(name):
        return Resource("cig", name[:-4], path.as_uri(), path.stat().st_size, FULL_SNAPSHOT_ORDER["cig"])
    if m := _DELTA.match(name):
        return Resource(m.group(2), name[:-4], path.as_uri(), path.stat().st_size, int(m.group(1)))
    if m := _FULL.match(name):
        ds = m.group(1)
        return Resource(ds, name[:-4], path.as_uri(), path.stat().st_size, FULL_SNAPSHOT_ORDER[ds])
    return None


def scan(folder: Path) -> tuple[list[tuple[Path, Resource]], list[Path]]:
    """Return (recognised zips with their Resource, other files ignored)."""
    found, ignored = [], []
    for p in sorted(folder.expanduser().glob("*")):
        if not p.is_file():
            continue
        r = resource_from_file(p)
        (found.append((p, r)) if r else ignored.append(p))
    return sorted(found, key=lambda x: (x[1].dataset, x[1].order, x[1].name)), ignored
