"""Generates the teaching notebooks in notebooks/ from plain Python, so they stay clean in git.

Run:  python tools/build_notebooks.py
Warning: re-running overwrites the notebooks, including their outputs.
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

SETUP = """\
# --- Setup ---
import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import matplotlib.pyplot as plt
from gare_copilot.db import connect, COMPETITIVE

pd.set_option("display.max_colwidth", 80)
RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
con = connect()
q = lambda sql: con.sql(sql).df()   # run SQL, get a pandas table
print("Tables ready:", [r[0] for r in con.execute("SHOW TABLES").fetchall()])"""


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def save(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.mkdir(exist_ok=True)
    nbf.write(nb, OUT / name)
    print("wrote", OUT / name)


nb01 = [
    md("""
# 01. Explore Italian public tenders (ANAC open data)

**Goal:** understand the data before building anything: how much there is, what kinds of tenders, how complete the
fields are, and whether the two things we want to predict (winning **discount** and **number of bidders**) are
really there.

**Source:** ANAC, Autorità Nazionale Anticorruzione, open data portal (dati.anticorruzione.it), licence CC BY-SA 4.0.
Created with `gare-data fetch` and `gare-data build` (see README).

**Italian words you will see** (the data is in Italian):

| Italian | English |
|---|---|
| CIG (codice identificativo gara) | ID of one tender lot |
| gara / lotto | tender / lot (one tender can have many lots) |
| stazione appaltante | buyer (public body) |
| procedura aperta / negoziata | open / negotiated procedure |
| affidamento diretto | direct award (no competition) |
| importo | amount (EUR) |
| aggiudicazione | award |
| ribasso | discount the winner offered on the base price, in % |
| offerenti | bidders |
| lavori / forniture / servizi | works / supplies / services |
| CPV | EU code for what is bought (e.g. 72000000 = IT services) |
"""),
    code(SETUP),
    md("## 1. How much data?"),
    code("""
overview = q(\"\"\"
    SELECT anno, count(*) AS lots, round(sum(importo_lotto) / 1e9, 1) AS value_bn_eur,
           count(DISTINCT cf_stazione) AS buyers
    FROM lotti GROUP BY anno ORDER BY anno
\"\"\")
overview
"""),
    code("""
monthly = q("SELECT date_trunc('month', data_pubblicazione) AS month, count(*) AS lots FROM lotti GROUP BY 1 ORDER BY 1")
monthly.plot(x="month", y="lots", figsize=(10, 3), legend=False, title="Tender lots published per month")
plt.ylabel("lots"); plt.show()
"""),
    md("""
**Look for:** a drop in the last months. Recent tenders are still being processed by ANAC, so the newest months are
incomplete. We must remember this when we test models on 2026.
"""),
    md("## 2. What kind of procedures? (the most important split)"),
    code("""
proc = q(\"\"\"
    SELECT procedura, count(*) AS lots, round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct_lots,
           round(100.0 * sum(importo_lotto) / sum(sum(importo_lotto)) OVER (), 1) AS pct_value
    FROM lotti GROUP BY procedura ORDER BY lots DESC LIMIT 15
\"\"\")
proc
"""),
    md("""
**Why this matters:** most lots are usually **direct awards** (small, one company, no competition), but most of the
**money** goes through open and negotiated procedures. Our discount and bidder models only make sense for
competitive procedures, so we filter with `COMPETITIVE` (defined in `src/gare_copilot/db.py`).
"""),
    code("""
q(f\"\"\"
    SELECT {COMPETITIVE} AS competitive, count(*) AS lots, round(sum(importo_lotto)/1e9, 1) AS value_bn_eur
    FROM lotti GROUP BY 1
\"\"\")
"""),
    md("## 3. Works, supplies or services, and how big"),
    code("""
q(\"\"\"
    SELECT tipo_contratto, count(*) AS lots, round(median(importo_lotto)) AS median_eur,
           round(quantile_cont(importo_lotto, 0.9)) AS p90_eur
    FROM lotti GROUP BY 1 ORDER BY lots DESC
\"\"\")
"""),
    code("""
import numpy as np
vals = q(f"SELECT importo_lotto FROM lotti WHERE importo_lotto > 0 AND {COMPETITIVE} USING SAMPLE 200000")
plt.figure(figsize=(8, 3))
plt.hist(np.log10(vals.importo_lotto), bins=60)
plt.xlabel("log10(base value in EUR)   (4 = 10k, 5 = 100k, 6 = 1M)"); plt.ylabel("lots")
plt.title("Base value of competitive lots (sample)"); plt.show()
"""),
    md("""
Values span from a few thousand euro to hundreds of millions, so models will use **log(value)**, not the raw amount.
"""),
    md("## 4. Are the prediction targets there? (fill rates)"),
    code("""
fill = q(f\"\"\"
    SELECT procedura,
           count(*) AS lots,
           round(100.0 * count(importo_aggiudicazione) / count(*), 1) AS pct_awarded,
           round(100.0 * count(ribasso) / count(*), 1)              AS pct_with_discount,
           round(100.0 * count(n_offerenti) / count(*), 1)          AS pct_with_bidders
    FROM gare WHERE {COMPETITIVE}
    GROUP BY procedura HAVING count(*) > 1000 ORDER BY lots DESC
\"\"\")
fill
"""),
    md("""
**Read this carefully.** A model can only learn from lots that have a discount and a bidder count. If a procedure
type has very low fill rates, we either drop it or treat it separately. We write the decision in LEARNING.md.
"""),
    md("## 5. The winning discount (ribasso)"),
    code("""
rib = q(f\"\"\"
    SELECT tipo_contratto, ribasso FROM gare
    WHERE {COMPETITIVE} AND ribasso IS NOT NULL USING SAMPLE 300000
\"\"\")
print("Share of discounts that are impossible (<0 or >100):", round(((rib.ribasso < 0) | (rib.ribasso > 100)).mean() * 100, 2), "%")
ok = rib[(rib.ribasso >= 0) & (rib.ribasso <= 100)]
fig, ax = plt.subplots(figsize=(9, 3))
for t, g in ok.groupby("tipo_contratto"):
    ax.hist(g.ribasso, bins=100, range=(0, 60), histtype="step", label=t, density=True)
ax.set_xlabel("winning discount (%)"); ax.legend(); ax.set_title("Winning discount by contract type"); plt.show()
ok.groupby("tipo_contratto").ribasso.describe(percentiles=[.1, .5, .9]).round(1)
"""),
    md("""
**Look for:** a big spike at 0% (often a data-entry habit, or awards on quality only), and differences between
works, supplies and services. Spikes and impossible values decide our cleaning rules for the model.
"""),
    md("## 6. How many companies bid?"),
    code("""
bid = q(f\"\"\"
    SELECT least(n_offerenti, 30) AS bidders, count(*) AS lots FROM gare
    WHERE {COMPETITIVE} AND n_offerenti IS NOT NULL GROUP BY 1 ORDER BY 1
\"\"\")
bid.plot.bar(x="bidders", y="lots", figsize=(10, 3), legend=False, title="Number of bidding companies (30 = 30 or more)")
plt.show()
q(f"SELECT round(avg(n_offerenti),1) AS mean, median(n_offerenti) AS median, round(100.0*avg((n_offerenti = 1)::int),1) AS pct_single_bidder FROM gare WHERE {COMPETITIVE} AND n_offerenti > 0")
"""),
    md("""
**Single-bidder tenders** are a known red flag in procurement research (less competition, higher prices).
It's a useful extra signal for the app: "tenders from this buyer often get only one bid".
"""),
    code("""
# More bidders -> bigger discount? (a first look at a relationship the model will learn)
q(f\"\"\"
    SELECT least(n_offerenti, 20) AS bidders, round(median(ribasso), 1) AS median_discount, count(*) AS lots
    FROM gare WHERE {COMPETITIVE} AND ribasso BETWEEN 0 AND 100 AND n_offerenti > 0
    GROUP BY 1 ORDER BY 1
\"\"\")
"""),
    md("## 7. Where? (regions)"),
    code("""
reg = q(\"\"\"
    SELECT replace(sezione_regionale, 'SEZIONE REGIONALE ', '') AS region, count(*) AS lots,
           round(sum(importo_lotto)/1e9, 1) AS value_bn_eur
    FROM lotti GROUP BY 1 ORDER BY lots DESC
\"\"\")
reg.head(25)
"""),
    md("""
"CENTRALE" is national bodies (ministries, Consip...). Note that **province** is also available, so statistics can be
local, not only national (one of the gaps we found in BandiRadar).
"""),
    md("## 8. What is bought? (CPV divisions)"),
    code("""
q(\"\"\"
    SELECT substr(cod_cpv, 1, 2) AS cpv_division, any_value(descrizione_cpv) AS example_description,
           count(*) AS lots, round(sum(importo_lotto)/1e9, 1) AS value_bn_eur
    FROM lotti WHERE cod_cpv IS NOT NULL GROUP BY 1 ORDER BY lots DESC LIMIT 15
\"\"\")
"""),
    code("""
# Example: IT services (CPV 72) in Veneto. The kind of query the app will run for a user.
q(\"\"\"
    SELECT data_pubblicazione, stazione_appaltante, oggetto_lotto, importo_lotto, procedura
    FROM lotti
    WHERE cod_cpv LIKE '72%' AND sezione_regionale = 'SEZIONE REGIONALE VENETO'
    ORDER BY data_pubblicazione DESC LIMIT 10
\"\"\")
"""),
    md("## 9. Which tenders are still open?"),
    code("""
snapshot = q("SELECT max(data_pubblicazione) AS d FROM lotti").d[0]
print("Newest publication date in the data:", snapshot)
q(f\"\"\"
    SELECT tipo_contratto, count(*) AS open_lots, round(sum(importo_lotto)/1e6) AS value_m_eur
    FROM lotti WHERE data_scadenza_offerta >= current_date AND {COMPETITIVE}
    GROUP BY 1 ORDER BY open_lots DESC
\"\"\")
"""),
    md("""
These are lots whose offer deadline is still in the future **as of the last monthly file**. Between monthly updates
this list goes stale; that's why the README mentions ANAC's PVL feed as a later improvement for live tenders.
"""),
    md("## 10. PNRR and data quality checks"),
    code("""
q(\"\"\"
    SELECT pnrr, count(*) AS lots, round(sum(importo_lotto)/1e9, 1) AS value_bn_eur FROM lotti GROUP BY 1
\"\"\")
"""),
    code("""
checks = q(f\"\"\"
    SELECT
      count(*)                                                        AS lots,
      count(*) FILTER (WHERE importo_lotto IS NULL OR importo_lotto <= 0) AS no_value,
      count(*) FILTER (WHERE cod_cpv IS NULL)                         AS no_cpv,
      count(*) FILTER (WHERE provincia IS NULL)                       AS no_province,
      count(*) FILTER (WHERE data_scadenza_offerta < data_pubblicazione AND {COMPETITIVE}) AS deadline_before_publication_competitive,
      count(*) FILTER (WHERE oggetto_lotto IS NULL AND oggetto_gara IS NULL) AS no_title
    FROM lotti
\"\"\").T.rename(columns={0: "count"})
checks["pct"] = (100 * checks["count"] / checks.loc["lots", "count"]).round(2)
checks
"""),
    md("""
**Why check this:** a deadline before the publication date usually means the CIG was registered after the tender
(normal for direct awards, odd for competitive ones). Missing CPV or value removes a lot from matching or modelling.
Every rule we apply later should point back to a number in this table.
"""),
    md("## 11. Save a summary (used in the README)"),
    code("""
summary = {
    "lots": int(overview.lots.sum()),
    "years": overview.anno.tolist(),
    "competitive_lots": int(q(f"SELECT count(*) AS n FROM lotti WHERE {COMPETITIVE}").n[0]),
    "competitive_with_discount": int(q(f"SELECT count(*) AS n FROM gare WHERE {COMPETITIVE} AND ribasso BETWEEN 0 AND 100").n[0]),
    "competitive_with_bidders": int(q(f"SELECT count(*) AS n FROM gare WHERE {COMPETITIVE} AND n_offerenti > 0").n[0]),
    "newest_publication": str(snapshot),
}
(RESULTS / "01_data_summary.json").write_text(json.dumps(summary, indent=2))
summary
"""),
    md("""
## What we learned (fill in after running)

Write 3–5 sentences in your own words, e.g.:
- how many competitive lots have a usable discount and bidder count,
- which procedure types to keep for the models,
- how big the 0% spike is and what we'll do about it,
- how many tenders were open at the last snapshot.

**Next notebook (02):** matching tenders to a company profile, in Italian and English.
"""),
]

if __name__ == "__main__":
    save("01_explore_data.ipynb", nb01)
