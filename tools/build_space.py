"""Assemble the folder that is uploaded to a Hugging Face Docker Space:  python tools/build_space.py

    space/
      README.md        Space card (HF reads the YAML header: Docker SDK, port 7860)
      Dockerfile, .dockerignore, app.py, pyproject.toml, LICENSE, src/
      demo/            slim data, models and caches (run `gare-data demo` first)

Then upload it (you log in yourself; the token stays on your computer):
    hf auth login
    hf upload <your-hf-username>/gare-copilot space . --repo-type=space
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "space"

CARD = """---
title: Gare Copilot
emoji: 🏛️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
license: cc-by-sa-4.0
short_description: Italian public tenders - search, predictions, law, agent
---

# Gare Copilot

**IT:** assistente per le imprese che partecipano agli appalti pubblici italiani. Trova gare aperte, stima il ribasso
vincente e il numero di concorrenti, risponde sul Codice dei contratti (D.Lgs. 36/2023) con le citazioni degli
articoli. Risposte in italiano o in inglese.

**EN:** an assistant for companies bidding on Italian public tenders. It finds open tenders, estimates the winning
discount and the number of competitors, and answers questions on the procurement code with article citations.

- Code, notebooks and evaluation: https://github.com/AliHaider5577/gare-copilot
- Tender data: ANAC open data (dati.anticorruzione.it), CC BY-SA 4.0. This Space contains a slim derived copy
  (same licence) as of {data_date}: tenders are shown as open on that date. Bidder companies are left out (personal data).
- Law: Normattiva open data, CC BY 4.0. Unofficial text; the Gazzetta Ufficiale prevails. Not legal advice.
- Predictions are estimates from a model trained on 2024-2026 awards, not guarantees.
- Questions to the agent and the law tab are sent to Google Gemini (free tier); don't type confidential information.
"""


def main():
    demo = ROOT / "demo"
    if not (demo / "data" / "clean" / "lotti.parquet").exists():
        sys.exit("No demo data: run `gare-data demo` first.")
    import json
    data_date = json.loads((demo / "data" / "clean" / "build_info.json").read_text())["data_date"]
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    for f in ("Dockerfile", ".dockerignore", "app.py", "pyproject.toml", "LICENSE"):
        shutil.copy2(ROOT / f, OUT / f)
    shutil.copytree(ROOT / "src", OUT / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    shutil.copytree(demo, OUT / "demo")
    (OUT / "README.md").write_text(CARD.format(data_date=data_date))
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"space/ ready: {size:.0f} MB (data as of {data_date})")
    print("Upload:  hf auth login   then   hf upload <your-hf-username>/gare-copilot space . --repo-type=space")


if __name__ == "__main__":
    main()
