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

SETUP02 = """\
# --- Setup ---
import sys, json, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gare_copilot.db import connect
from gare_copilot.match import (Matcher, load_corpus, PROFILES, is_relevant, precision_at, recall_at, ndcg_at,
                                overlap_at)

pd.set_option("display.max_colwidth", 90)
RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
CACHE = ROOT / "data" / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
con = connect()"""

nb02 = [
    md("""
# 02. Matching tenders to a company profile (Italian and English)

**Goal:** a company describes itself in one sentence, in Italian **or English**, and gets the tenders it could bid
on, best first. We compare three ways of searching and **measure** them.

| Method | How it works | Strength | Weakness |
|---|---|---|---|
| BM25 (keywords) | counts shared words, rare words count more | exact technical terms | no shared words = nothing found; useless across languages |
| Dense (embeddings) | a multilingual model turns texts into vectors; close vectors = similar meaning | synonyms, English query vs Italian title | can miss exact terms |
| Hybrid (RRF) | merges both rankings by rank: score = sum of 1/(60 + rank) | usually best of both | needs both indexes |

Then one **LLM** trick: rewrite the profile into the Italian words buyers write in tender titles (query expansion).

**How do we know a result is right?** Every lot has a **CPV code** chosen by the buyer (EU code for what is
bought). For each test profile we list the CPV codes such a company would bid on (`src/gare_copilot/match/profiles.py`).
A lot is relevant if its CPV matches. The search methods only see the **title**, never the CPV, so they can't cheat.

**Metrics** (averaged over 12 profiles):
- **P@10:** of the first 10 results, how many are relevant (what a user sees on screen).
- **nDCG@10:** like P@10 but relevant results at the top count more.
- **R@100:** share of all relevant lots in the sample found in the first 100 (the CPV labels are broad, so this
  stays low; it's for comparing methods).
"""),
    code(SETUP02),
    md("## 1. The test corpus: 40,000 competitive lots from 2025–2026"),
    code("""
corpus = load_corpus(con, where="data_pubblicazione >= DATE '2025-01-01' AND cod_cpv IS NOT NULL", sample=40_000, seed=42)
print(f"{len(corpus):,} lots")
corpus[["text", "cod_cpv", "descrizione_cpv", "provincia"]].head(8)
"""),
    code("""
labels = {p.key: np.array([is_relevant(c, p.cpv_prefixes) for c in corpus.cod_cpv]) for p in PROFILES}
pd.DataFrame([{"profile": p.key, "cpv_prefixes": ", ".join(p.cpv_prefixes), "relevant_lots": int(labels[p.key].sum()),
               "english_profile": p.en} for p in PROFILES])
"""),
    md("""
Each profile has at least a few hundred relevant lots in the sample, so P@10 isn't decided by luck.
"""),
    md("## 2. Keyword search alone: Italian vs English profile"),
    code("""
kw_only = Matcher(corpus)   # BM25 only, builds in a few seconds
p = next(p for p in PROFILES if p.key == "electrical")
for lang, q in [("IT", p.it), ("EN", p.en)]:
    idx = kw_only.rank(q, "bm25", k=5)
    print(f"\\n{lang}: {q}")
    for i in idx:
        mark = "✓" if labels[p.key][i] else "✗"
        print(f"  {mark} {corpus.text[i][:100]}")
"""),
    md("""
**Look for:** the English profile shares almost no words with Italian titles, so keyword search returns noise
(or matches by accident on words like "public"). This is the problem a multilingual model solves.
"""),
    md("## 3. Multilingual embeddings (runs locally, free)"),
    code("""
from gare_copilot.match.embed import Embedder, cached_encode
emb = Embedder()          # first run downloads ~470 MB from Hugging Face, then it's cached
print("model:", emb.name, "| device:", emb.device)
t0 = time.time()
doc_vecs = cached_encode(emb, corpus.text.tolist(), CACHE, tag="eval40k")
print(f"{doc_vecs.shape} in {time.time() - t0:.0f} s (instant on the second run: cached on disk)")
m = Matcher(corpus, doc_vecs, emb)
"""),
    md("""
### Does lowercasing the ALL-CAPS titles help? (a quick ablation on 10,000 lots)

We embed the same 10,000 titles twice, once as written (capitals) and once lowercased, and compare dense search.
Changing one thing at a time, like the LLM experiments in the Defect Copilot.
"""),
    code("""
sub = corpus.iloc[:10_000].reset_index(drop=True)
sub_labels = {p.key: np.array([is_relevant(c, p.cpv_prefixes) for c in sub.cod_cpv]) for p in PROFILES}
abl = []
for lower in (False, True):
    emb.lowercase = lower
    vecs = cached_encode(emb, sub.text.tolist(), CACHE, tag="ablation10k")
    mm = Matcher(sub, vecs, emb)
    for p in PROFILES:
        for lang, q in [("IT", p.it), ("EN", p.en)]:
            abl.append({"lowercase": lower, "lang": lang, "P@10": precision_at(sub_labels[p.key][mm.rank(q, "dense", k=10)], 10)})
emb.lowercase = True   # keep the better default for the rest of the notebook (check the table!)
pd.DataFrame(abl).groupby(["lowercase", "lang"])["P@10"].mean().unstack().round(3)
"""),
    md("## 4. Evaluation: every profile × language × method"),
    code("""
def evaluate(rank_fn, name):
    rows = []
    for p in PROFILES:
        rel_all = labels[p.key]
        for lang, q in [("IT", p.it), ("EN", p.en)]:
            idx = rank_fn(p, q)
            rel = rel_all[idx]
            rows.append({"method": name, "lang": lang, "profile": p.key,
                         "P@10": precision_at(rel, 10), "nDCG@10": ndcg_at(rel, 10, int(rel_all.sum())),
                         "R@100": recall_at(rel, 100, int(rel_all.sum())), "_idx": idx})
    return rows

rows = []
for method in ["bm25", "dense", "hybrid", "auto"]:
    t0 = time.time()
    rows += evaluate(lambda p, q, method=method: m.rank(q, method, k=100), method)
    print(f"{method}: {(time.time() - t0) / (2 * len(PROFILES)) * 1000:.0f} ms per query")
res = pd.DataFrame(rows)
summary = res.groupby(["method", "lang"])[["P@10", "nDCG@10", "R@100"]].mean().round(3)
summary
"""),
    code("""
ax = summary["P@10"].unstack("lang").plot.bar(figsize=(7, 3), rot=0)
ax.set_ylabel("P@10"); ax.set_ylim(0, 1); ax.set_title("Precision of the first 10 results"); plt.show()
"""),
    md("""
**How to read it:** the gap between IT and EN for BM25 shows why keyword search fails across languages. Dense
search should keep EN closer to IT. For English, hybrid can be *worse* than dense: English words that happen to
appear in Italian titles ("street" -> "STREET FOOD") add noise.

**auto** routes by language: Italian query -> hybrid, English query -> dense (or hybrid with LLM keywords, section 7).
The language is detected from common words (`detect_lang`), no extra library.
"""),
    md("""
### Optional: a bigger embedding model

`multilingual-e5-base` (~1.1 GB, ~3x slower) usually understands cross-language queries better. Set
`TRY_BIGGER = True` to measure it (about 5–10 minutes for 40,000 titles on an M1, then cached). If the gain is small,
the small model is the better engineering choice for a laptop app.
"""),
    code("""
TRY_BIGGER = False
if TRY_BIGGER:
    emb_big = Embedder("intfloat/multilingual-e5-base")
    vecs_big = cached_encode(emb_big, corpus.text.tolist(), CACHE, tag="eval40k_base")
    m_big = Matcher(corpus, vecs_big, emb_big)
    rows_big = []
    for method in ["dense", "auto"]:
        rows_big += evaluate(lambda p, q, method=method: m_big.rank(q, method, k=100), method + " (e5-base)")
    res = pd.concat([res, pd.DataFrame(rows_big)], ignore_index=True)
    summary = res.groupby(["method", "lang"])[["P@10", "nDCG@10", "R@100"]].mean().round(3)
summary
"""),
    md("## 5. Same profile, two languages: do we get the same tenders?"),
    code("""
ov = []
for method in ["bm25", "dense", "hybrid", "auto"]:
    sub = res[res.method == method].set_index(["profile", "lang"])
    ov.append({"method": method, "overlap@10 (IT vs EN)": np.mean(
        [overlap_at(sub.loc[(p.key, "IT"), "_idx"], sub.loc[(p.key, "EN"), "_idx"], 10) for p in PROFILES])})
pd.DataFrame(ov).round(2)
"""),
    md("""
High overlap means an Italian user and an English user describing the same company see mostly the same tenders:
the bilingual promise of the app, measured.
"""),
    md("## 6. Which profiles are hard?"),
    code("""
res[res.method == "auto"].pivot(index="profile", columns="lang", values="P@10").sort_values("EN")
"""),
    code("""
# Error analysis: the worst profile's top 10 (auto, Italian). Are the ✗ really wrong, or is the CPV label wrong?
worst = res[(res.method == "auto") & (res.lang == "IT")].sort_values("P@10").iloc[0]
p = next(p for p in PROFILES if p.key == worst.profile)
print("profile:", p.key, "| CPV prefixes:", p.cpv_prefixes, "| P@10:", worst["P@10"])
pd.DataFrame([{"ok": "✓" if labels[p.key][i] else "✗", "title": corpus.text[i][:90],
               "cpv": corpus.cod_cpv[i], "cpv_description": corpus.descrizione_cpv[i]} for i in worst._idx[:10]])
"""),
    md("""
**Do this yourself (5 minutes):** for each ✗ above, decide if a company with this profile would really bid.
If several ✗ are actually good matches, the buyer chose a different CPV and our measured precision is
**lower than the truth**. Write the count in "What we learned". This is how you report label noise honestly.
"""),
    md("""
## 7. LLM query expansion (optional: needs `GEMINI_API_KEY` in `.env`)

One Gemini call per profile and language (24 calls, cached) rewrites the profile into Italian tender vocabulary.
The keyword part of the search uses the expanded words; the embedding part still uses the user's own words.
"""),
    code("""
from gare_copilot.llm import get_client, load_env_file
from gare_copilot.match.expand import expand_query
load_env_file(ROOT)
try:
    llm = get_client()
    exp_cache = CACHE / "expansions.json"
    expanded = {}
    for p in PROFILES:
        for lang, q in [("IT", p.it), ("EN", p.en)]:
            expanded[q] = expand_query(llm, q, exp_cache)
    print("example:", PROFILES[5].en, "\\n  ->", expanded[PROFILES[5].en])
    rows_x = evaluate(lambda p, q: m.rank(q, "bm25", k=100, keyword_query=expanded[q]), "bm25+llm")
    rows_x += evaluate(lambda p, q: m.rank(q, "hybrid", k=100, keyword_query=expanded[q]), "hybrid+llm")
    rows_x += evaluate(lambda p, q: m.rank(q, "auto", k=100, keyword_query=expanded[q] if p.en == q else None), "auto+llm(EN only)")
    res = pd.concat([res, pd.DataFrame(rows_x)], ignore_index=True)
    summary = res.groupby(["method", "lang"])[["P@10", "nDCG@10", "R@100"]].mean().round(3)
except Exception as e:
    print("Skipped LLM expansion:", e)
summary
"""),
    md("""
**Look for:** whether `bm25+llm` closes the gap between EN and IT for keyword search, and whether `hybrid+llm`
beats plain `hybrid`. `auto+llm(EN only)` is the app's plan: Italian queries need no LLM call; English queries get
one call to translate them into tender vocabulary. Cost: 24 small calls once, then zero (cached). If it doesn't help, that's a valid result too:
report it and keep the simpler method.
"""),
    md("## 8. Demo: open tenders right now, for a company in Veneto"),
    code("""
open_corpus = load_corpus(con, where="data_scadenza_offerta >= current_date")
open_vecs = cached_encode(emb, open_corpus.text.tolist(), CACHE, tag="open")
live = Matcher(open_corpus, open_vecs, emb)
print(f"{len(open_corpus):,} competitive lots still open")

def search(profile, region=None, min_value=0, max_value=None, k=10, method="auto"):
    mask = open_corpus.importo_lotto.fillna(0).ge(min_value).to_numpy()
    if max_value:
        mask = mask & open_corpus.importo_lotto.fillna(0).le(max_value).to_numpy()
    if region:
        mask = mask & (open_corpus.regione.fillna("") == region.upper()).to_numpy()   # region from province
    idx = live.rank(profile, method, k=k, mask=mask)
    print(f"{int(mask.sum())} open lots pass the filters; showing {len(idx)}")
    out = open_corpus.iloc[idx][["data_scadenza_offerta", "stazione_appaltante", "text", "importo_lotto", "provincia"]].copy()
    out["why (shared words)"] = [", ".join(live.explain(profile, i)) for i in idx]
    return out

search("We develop software and web portals for public administrations", region="Veneto", min_value=40_000)
"""),
    code("""
# Few IT tenders open in Veneto today? Try the whole country:
search("We develop software and web portals for public administrations", min_value=40_000)
"""),
    code("""
search("Sviluppiamo software e portali web per la pubblica amministrazione", region="Veneto", min_value=40_000)
"""),
    md("""
The region comes from the province (`src/gare_copilot/geo.py`): ANAC's own region field is empty for ~9 in 10
recent lots. If no matching tender is open in Veneto today, the list ends with weak matches: that's honest, not a bug. A real app
should show a "no good match" message below a similarity threshold (we'll add that to the app).
The English and Italian profiles should give mostly the same tenders. "why" shows shared words; for an English
query it is often empty, because the match comes from meaning (embeddings), not words. The app will say so.
"""),
    md("## 9. Save results"),
    code("""
out = {"corpus_lots": len(corpus), "profiles": len(PROFILES), "embedding_model": emb.name,
       "summary": {f"{mth}|{lang}": v for (mth, lang), v in summary.to_dict(orient="index").items()},
       "overlap_it_en_at10": {r["method"]: r["overlap@10 (IT vs EN)"] for r in ov},
       "open_lots": len(open_corpus)}
(RESULTS / "02_matching.json").write_text(json.dumps(out, indent=2))
out["summary"]
"""),
    md("""
## What we learned (fill in after running)

- Best method for Italian queries and for English queries, with P@10.
- How much IT/EN overlap the dense model gives.
- Hardest profile and why (label noise or real confusion?), with your count from section 6.
- Whether LLM expansion was worth it.

**Next notebook (03):** predicting the winning discount and the number of bidders.
"""),
]


SETUP03 = """\
# --- Setup ---
import sys, json, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, brier_score_loss, mean_absolute_error
from gare_copilot.db import connect
from gare_copilot.predict import load_modelling_data, time_split, TenderModels, GroupBaseline, CLEAN_RULES

RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
con = connect()"""

nb03 = [
    md("""
# 03. Predicting the winning discount and the number of bidders

**The question a company asks:** "If I bid on this tender, what discount will probably win it, and how many
competitors will I face?" We answer it from ~150,000 past awards, **using only information known when the tender is
published** (no leakage), and we **test on 2026 tenders the model has never seen**.

| Model | Predicts | Type | Metric |
|---|---|---|---|
| zero | is the winning discount exactly 0%? | classifier | AUC, Brier |
| discount | the discount when it is above 0, as a range p10 / p50 / p90 | 3 quantile regressors | MAE, interval coverage |
| bidders | number of bidding companies | Poisson regressor | MAE |
| single | only one bidder? | classifier | AUC |

Expected discount = (1 − P(zero)) × median discount when positive. This two-part ("hurdle") design is needed because
of the big 0% spike we found in notebook 01.

**Every model must beat a baseline**, e.g. "median discount of past tenders in the same CPV sector and region".
If it doesn't, the baseline is what we ship.
"""),
    code(SETUP03),
    md("## 1. Data and cleaning rules (counted)"),
    code("""
df, counts = load_modelling_data(con)
pd.DataFrame({"rows left": counts}).assign(rule=["(start)"] + list(CLEAN_RULES.values()))
"""),
    code("""
train, test = time_split(df, "2026-01-01")
print(f"train (2024-2025): {len(train):,} rows | test (2026): {len(test):,} rows")
pd.DataFrame({"train": train[["ribasso", "n_offerenti"]].describe().loc[["mean", "50%"]].stack(),
              "test": test[["ribasso", "n_offerenti"]].describe().loc[["mean", "50%"]].stack()}).round(2).T
"""),
    md("""
**Why a time split:** in the app the model predicts *future* tenders from *past* ones. A random split would let
2026 information leak into training (same buyer, same month) and give optimistic numbers.
If the mean discount or the share of 0% changes between train and test, the model will be tested on a shifted world:
that's realistic, and we report it.
"""),
    md("## 2. Baselines"),
    code("""
y_tr, y_te = train.ribasso, test.ribasso
base_global = GroupBaseline([]).fit(train, y_tr)
base_type = GroupBaseline([["tipo_contratto", "procedura"]]).fit(train, y_tr)
base_sector = GroupBaseline([["cpv3", "regione"], ["cpv2", "regione"], ["cpv2"], ["tipo_contratto", "procedura"]]).fit(train, y_tr)

def mae(pred, y=y_te):
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(y))))

rows = [{"method": "global median", "MAE all": mae(base_global.predict(test))},
        {"method": "median by contract type + procedure", "MAE all": mae(base_type.predict(test))},
        {"method": "median by CPV sector + region (fallbacks)", "MAE all": mae(base_sector.predict(test))}]
pd.DataFrame(rows).round(2)
"""),
    md("""
MAE = mean absolute error in **percentage points** of discount. A median baseline is a strong one for MAE
(the median minimises absolute error). Beating it by a clear margin is the bar.
"""),
    md("## 3. Train the models (about a minute)"),
    code("""
t0 = time.time()
models = TenderModels(seed=0).fit(train)
pred = models.predict(test)
print(f"trained and predicted in {time.time() - t0:.0f} s")
pred.describe().round(2)
"""),
    md("## 4. Will the discount be 0%?"),
    code("""
is_zero = (y_te == 0).astype(int)
zero_base = GroupBaseline([["cpv2", "regione"], ["tipo_contratto", "procedura"]], stat="mean").fit(train, (y_tr == 0).astype(float)).predict(test)
pd.DataFrame([
    {"method": "rate by sector/region (baseline)", "AUC": roc_auc_score(is_zero, zero_base), "Brier": brier_score_loss(is_zero, zero_base)},
    {"method": "model", "AUC": roc_auc_score(is_zero, pred.p_zero), "Brier": brier_score_loss(is_zero, pred.p_zero)},
]).round(3)
"""),
    code("""
# Calibration: when the model says 30%, are ~30% of those tenders really at 0%?
bins = pd.cut(pred.p_zero, np.linspace(0, 1, 11))
cal = pd.DataFrame({"predicted": pred.p_zero, "actual": is_zero}).groupby(bins, observed=True).mean()
plt.figure(figsize=(4, 4)); plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.plot(cal.predicted, cal.actual, "o-"); plt.xlabel("predicted P(0%)"); plt.ylabel("actual share at 0%")
plt.title("Calibration of the zero model"); plt.show()
"""),
    md("""
**AUC** = how well the model ranks tenders (0.5 = random, 1 = perfect). **Brier** = mean squared error of the
probability (lower is better). **Calibration** matters for the app: we will show the probability to users.
"""),
    md("## 5. How big is the discount when it isn't 0%?"),
    code("""
pos = (y_te > 0).to_numpy()
pos_base = GroupBaseline([["cpv3", "regione"], ["cpv2", "regione"], ["cpv2"], ["tipo_contratto", "procedura"]]).fit(train[y_tr > 0], y_tr[y_tr > 0]).predict(test)
inside = ((y_te >= pred.disc_p10) & (y_te <= pred.disc_p90))[pos].mean()
pd.DataFrame([
    {"method": "median by sector/region (baseline)", "MAE (discount > 0)": mae(pos_base[pos], y_te[pos])},
    {"method": "model p50", "MAE (discount > 0)": mae(pred.disc_p50[pos], y_te[pos])},
]).round(2), f"p10-p90 range contains the real discount in {inside:.0%} of tenders (target: 80%)"
"""),
    md("""
The p10–p90 range is what the app shows ("winning discounts here are usually between 9% and 24%").
If it contains the truth ~80% of the time, the range is honest. Much less = overconfident; much more = too wide to be useful.
"""),
    md("## 6. Expected discount on all test tenders (the number the app shows)"),
    code("""
rows.append({"method": "MODEL: (1 - P(zero)) x p50", "MAE all": mae(pred.expected_discount)})
rows.append({"method": "MODEL: p50 only (ignores the 0% spike)", "MAE all": mae(pred.disc_p50)})
cmp = pd.DataFrame(rows).round(2)
cmp
"""),
    md("""
**Note on MAE and the hurdle:** the expected value (1−p)×p50 is a mean-type estimate; MAE rewards medians. If
"p50 only" or the baseline wins on MAE, that's the 0% spike at work: report both, and in the app show the
**probability of 0%** and the **range when positive** instead of one blended number. That's more useful anyway.
"""),
    md("## 7. How many bidders?"),
    code("""
b_te = test.n_offerenti.clip(upper=100)
b_base = GroupBaseline([["cpv2", "regione"], ["tipo_contratto", "procedura"]], stat="median").fit(train, train.n_offerenti).predict(test)
single = (b_te == 1).astype(int)
s_base = GroupBaseline([["cpv2", "regione"], ["tipo_contratto", "procedura"]], stat="mean").fit(train, (train.n_offerenti == 1).astype(float)).predict(test)
pd.DataFrame([
    {"method": "baseline (median / rate by sector+region)", "MAE bidders": mae(b_base, b_te), "AUC single bidder": roc_auc_score(single, s_base)},
    {"method": "model", "MAE bidders": mae(pred.expected_bidders, b_te), "AUC single bidder": roc_auc_score(single, pred.p_single_bidder)},
]).round(3)
"""),
    md("""
## 7b. Two fixes before the app uses the model

**Fix 1: train/serving skew.** The award criterion (`criterio_aggiudicazione`) comes from the **award** file. For
past tenders it's often filled; for **open** tenders (what the app predicts) it's always empty. And in training,
"empty" is not random: notebook 01 showed lots with no criterion had a 0% discount 65% of the time. So the app would
feed "empty" to a model that learned "empty = probably 0%". We retrain **without** the criterion and see what it costs.

**Fix 2: honest range.** The p10–p90 range held the real discount in ~75% of 2026 tenders, not 80%. We keep the
newest 15% of the training period aside, measure how far real discounts fall outside the range there, and widen
the range by that amount (conformalized quantile regression).
"""),
    code("""
t0 = time.time()
final = TenderModels(seed=0, exclude=("criterio_aggiudicazione",), calibrate=True).fit(train)
pf = final.predict(test)
print(f"trained in {time.time() - t0:.0f} s | range widened by {final.widen:.2f} points on each side")
cov_f = ((y_te >= pf.disc_p10) & (y_te <= pf.disc_p90))[pos].mean()
fix = pd.DataFrame([
    {"model": "first model (with criterion, no calibration)", "MAE all": mae(pred.expected_discount),
     "AUC zero": roc_auc_score(is_zero, pred.p_zero), "MAE bidders": mae(pred.expected_bidders, b_te),
     "range coverage": inside, "median range width": float((pred.disc_p90 - pred.disc_p10).median())},
    {"model": "final (no criterion, calibrated range)", "MAE all": mae(pf.expected_discount),
     "AUC zero": roc_auc_score(is_zero, pf.p_zero), "MAE bidders": mae(pf.expected_bidders, b_te),
     "range coverage": cov_f, "median range width": float((pf.disc_p90 - pf.disc_p10).median())},
])
fix.round(3)
"""),
    md("""
**How to read it:** if dropping the criterion costs little accuracy, the final model is the honest one to ship:
its test score is what users will actually get. The range should now be close to 80%, at the price of being wider.
A wide range is a true statement about this problem: winning discounts vary a lot even for similar tenders.
"""),
    md("## 8. What drives the predictions? (permutation importance)"),
    code("""
from sklearn.inspection import permutation_importance
sample = test.sample(min(8000, len(test)), random_state=0)
Xs = models.fb.transform(sample)
pos_s = (sample.ribasso > 0).to_numpy()
imp = permutation_importance(models.discount_models[0.5], Xs[pos_s], sample.ribasso[pos_s], n_repeats=3, random_state=0,
                             scoring="neg_mean_absolute_error")
importance = pd.Series(imp.importances_mean, index=Xs.columns).sort_values()
importance.plot.barh(figsize=(6, 4), title="Discount model: MAE increase when a feature is shuffled"); plt.show()
importance.sort_values(ascending=False).round(3).head(8)
"""),
    md("""
**Permutation importance:** shuffle one feature and see how much worse the model gets. It measures what the model
really uses on unseen data. Expect the buyer's history and the CPV sector near the top: the same public body tends
to get similar discounts. If a feature you didn't expect is on top, check it for leakage.
"""),
    md("## 9. Where is the model wrong?"),
    code("""
err = test.assign(abs_err=np.abs(pred.expected_discount - y_te),
                  value_band=pd.cut(test.importo_lotto, [0, 1e5, 1e6, 5e6, np.inf], labels=["<100k", "100k-1M", "1M-5M", ">5M"]))
err.groupby(["tipo_contratto", "value_band"], observed=True).abs_err.agg(["mean", "size"]).round(2).unstack(0)
"""),
    md("## 10. Example: the 'Is it worth bidding?' card for open tenders"),
    code("""
open_q = f\"\"\"SELECT cig, anno, data_pubblicazione, importo_lotto, importo_gara, n_lotti, durata_prevista, tipo_contratto,
       procedura, NULL::VARCHAR AS criterio_aggiudicazione, modalita_realizzazione, substr(cod_cpv,1,2) cpv2,
       substr(cod_cpv,1,3) cpv3, regione, cf_stazione, stazione_appaltante, pnrr, month(data_pubblicazione) mese_pub,
       oggetto_lotto, data_scadenza_offerta
FROM lotti WHERE data_scadenza_offerta >= current_date AND procedura NOT ILIKE 'AFFIDAMENTO DIRETTO%'
  AND importo_lotto > 40000 AND cod_cpv LIKE '72%' LIMIT 5\"\"\"
open_lots = con.sql(open_q).df()
p = final.predict(open_lots)
card = pd.DataFrame({
    "tender": open_lots.oggetto_lotto.str[:60], "buyer": open_lots.stazione_appaltante.str[:30],
    "value €": open_lots.importo_lotto.round(0),
    "P(0% discount)": (p.p_zero * 100).round(0).astype(int).astype(str) + "%",
    "discount if >0": p.disc_p10.round(0).astype(int).astype(str) + "–" + p.disc_p90.round(0).astype(int).astype(str) + "%",
    "bidders (expected)": p.expected_bidders.round(1),
    "P(single bidder)": (p.p_single_bidder * 100).round(0).astype(int).astype(str) + "%",
})
card
"""),
    md("""
This uses the **final** model: no award criterion (unknown for open tenders) and the calibrated range.
"""),
    md("## 11. Save the models and results"),
    code("""
final.save(MODELS / "tender_models.joblib")   # the app loads this one
out = {"rows": counts, "train_rows": len(train), "test_rows": len(test),
       "discount_mae": cmp.set_index("method")["MAE all"].to_dict(),
       "zero_auc": float(roc_auc_score(is_zero, pred.p_zero)), "zero_auc_baseline": float(roc_auc_score(is_zero, zero_base)),
       "positive_mae_model": mae(pred.disc_p50[pos], y_te[pos]), "positive_mae_baseline": mae(pos_base[pos], y_te[pos]),
       "interval_p10_p90_coverage": float(inside),
       "bidders_mae_model": mae(pred.expected_bidders, b_te), "bidders_mae_baseline": mae(b_base, b_te),
       "single_auc_model": float(roc_auc_score(single, pred.p_single_bidder)), "single_auc_baseline": float(roc_auc_score(single, s_base)),
       "top_features": importance.sort_values(ascending=False).head(5).round(3).to_dict(),
       "final_model": {k: float(v) for k, v in fix.iloc[1].drop("model").items()},
       "final_widen_points": final.widen}
(RESULTS / "03_prediction.json").write_text(json.dumps(out, indent=2, default=float))
out
"""),
    md("""
## What we learned (fill in after running)

- Did the models beat the baselines? By how much (MAE points, AUC)?
- What did dropping the award criterion cost? Did calibration bring coverage near 80%?
- Is the p10–p90 range honest (close to 80%)?
- Top 3 features, and whether any looks suspicious.
- Where the model is worst (contract type / value band).

**Next notebook (04):** RAG over the procurement code (D.Lgs. 36/2023) with checked citations, in Italian and English.
"""),
]


SETUP04 = """\
# --- Setup ---
import sys, json, time, re
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from gare_copilot.law.rag import load_chunks, LawIndex, answer, translate_query, key_found
from gare_copilot.law.questions import QUESTIONS
from gare_copilot.match.embed import Embedder, cached_encode
from gare_copilot.match import detect_lang

pd.set_option("display.max_colwidth", 110)
RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
CACHE = ROOT / "data" / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
LAW = ROOT / "data" / "law" / "dlgs36_2023.json"
print("law file:", LAW.exists())"""

nb04 = [
    md("""
# 04. Questions about the procurement code, answered with checked citations (RAG)

**The user:** someone at a small company reading a tender asks *"Do I need to pay a bid bond, and how much?"*,
in Italian or English. The answer is in the **Codice dei contratti pubblici** (D.Lgs. 36/2023): 231 articles,
~900,000 characters, only in Italian.

**How it works (RAG):**
1. **Chunk** the law by paragraph ("comma"), so a citation reads "art. 106, c. 1", the way Italian lawyers cite.
2. **Retrieve** the best 5 chunks: keywords (BM25) + multilingual embeddings (local), routed by language.
   For English questions, one Gemini call rewrites the question in Italian legal vocabulary (notebook 02 showed this is
   what makes English work).
3. **Answer** with Gemini using only those chunks, in the question's language, with the chunk ids as citations and a
   word-for-word Italian quote (the law only exists in Italian; a translation isn't legally binding).
4. **Check in code:** every citation must be one of the retrieved chunks. Questions the code can't answer must be refused.

**Source:** Normattiva open data, current text, CC BY 4.0 (Presidenza del Consiglio dei ministri, Istituto Poligrafico e
Zecca dello Stato). Not the official text: the Gazzetta Ufficiale prevails. Not legal advice.

**Gemini use:** about 39 translations + 78 answers = ~117 calls the first time (~8–10 minutes), all cached afterwards.
"""),
    code(SETUP04),
    md("## 1. The law, chunked by paragraph"),
    code("""
chunks = load_chunks(LAW)
lens = pd.Series([len(c.text) for c in chunks])
print(f"{len({c.article for c in chunks})} articles -> {len(chunks)} chunks | median {lens.median():.0f} chars, max {lens.max()}")
print("\\nexample:", chunks[[c.id for c in chunks].index(next(c.id for c in chunks if c.article == '106'))].text[:600])
"""),
    md("## 2. Search index (keywords + local multilingual embeddings)"),
    code("""
emb = Embedder()
vecs = cached_encode(emb, [c.text for c in chunks], CACHE, tag="law")
index = LawIndex(chunks, vecs, emb)
for c in index.search("garanzia provvisoria importo", k=3):
    print(c.id, "|", c.heading)
"""),
    md("""
## 3. The test set: 35 answerable questions + 4 the code can't answer

Each question is written in Italian and English, with the article(s) that answer it and, where useful, a key fact
(a number) the answer must contain. First we check the key facts against the downloaded text: if the law changes,
this cell shows it instead of the test silently going wrong.
"""),
    code("""
text_of = {}
for c in chunks:
    text_of[c.article] = text_of.get(c.article, "") + "\\n" + c.text
qs = pd.DataFrame([{"id": q.id, "it": q.it, "gold": ", ".join(q.gold), "keys": ", ".join(q.keys), "answerable": q.answerable} for q in QUESTIONS])
problems = [(q.id, q.keys) for q in QUESTIONS if q.keys and not any(key_found(text_of.get(a, ""), q.keys) or
            any(k in text_of.get(a, "") for k in q.keys) for a in q.gold)]
print("key facts not found in their gold article:", problems or "none")
qs
"""),
    md("## 4. Retrieval: does the right article come back?"),
    code("""
from gare_copilot.llm import get_client, load_env_file
load_env_file(ROOT)
llm = get_client()
tr_cache = CACHE / "law_translations.json"
translated = {q.en: translate_query(llm, q.en, tr_cache) for q in QUESTIONS}
print("example:", QUESTIONS[0].en, "->", translated[QUESTIONS[0].en])
"""),
    code("""
def ranks(q, question, method, keyword_query=None):
    got = index.search(question, method, k=10, keyword_query=keyword_query)
    hits = [i for i, c in enumerate(got) if c.article in q.gold]
    return hits[0] + 1 if hits else None

rows = []
for q in [q for q in QUESTIONS if q.answerable]:
    for lang, question in [("IT", q.it), ("EN", q.en)]:
        for method in ["bm25", "dense", "hybrid", "auto"]:
            rows.append({"lang": lang, "method": method, "q": q.id, "rank": ranks(q, question, method)})
        if lang == "EN":
            rows.append({"lang": lang, "method": "auto + translation", "q": q.id,
                         "rank": ranks(q, question, "auto", translated[question])})
ret = pd.DataFrame(rows)
summary = ret.groupby(["method", "lang"]).agg(
    hit1=("rank", lambda r: (r == 1).mean()), hit5=("rank", lambda r: (r <= 5).mean()),
    mrr=("rank", lambda r: (1 / r.fillna(np.inf)).mean())).round(3)
summary
"""),
    md("""
**hit@5** matters most: the LLM sees 5 chunks, so the answer can only be right if the right article is among them.
Look at the English rows: does translation into Italian legal vocabulary bring English close to Italian?
"""),
    code("""
# Questions where even the best setup misses the article in the top 5
best = ret[(ret.method == "auto") & (ret.lang == "IT") | (ret.method == "auto + translation") & (ret.lang == "EN")]
best[(best["rank"].isna()) | (best["rank"] > 5)].merge(qs[["id", "it", "gold"]], left_on="q", right_on="id")[["lang", "q", "rank", "gold", "it"]]
"""),
    md("## 5. Answers with citations (Gemini), both languages"),
    code("""
ans_cache = CACHE / "law_answers.json"
records = []
t0 = time.time()
for q in QUESTIONS:
    for lang, question in [("IT", q.it), ("EN", q.en)]:
        kw = translated[question] if lang == "EN" else None
        ctx = index.search(question, "auto", k=5, keyword_query=kw)
        a = answer(llm, question, ctx, ans_cache)
        records.append({"q": q.id, "lang": lang, "answerable_gold": q.answerable, **a,
                        "gold_articles": q.gold, "key_facts": q.keys})
print(f"{len(records)} answers in {time.time() - t0:.0f} s ({sum(not r['ok'] for r in records)} failed calls)")
"""),
    code("""
res = pd.DataFrame(records)
ok = res[res.ok == True].copy()
ok["cites_gold"] = [any(c.split(",")[0].replace("art. ", "") in g for c in cits) for cits, g in zip(ok.citations, ok.gold_articles)]
ok["key_ok"] = [key_found(a, k) if k else np.nan for a, k in zip(ok.answer, ok.key_facts)]
ok["n_invalid"] = ok.invalid_citations.apply(len)
ok["answer_lang_ok"] = [detect_lang(a) == ("it" if l == "IT" else "en") for a, l in zip(ok.answer, ok.lang)]

A, U = ok[ok.answerable_gold], ok[~ok.answerable_gold]
table = pd.DataFrame({
    "answered (should answer)": A.groupby("lang").answerable.mean(),
    "cites the right article": A.groupby("lang").cites_gold.mean(),
    "key fact correct": A.dropna(subset=["key_ok"]).groupby("lang").key_ok.mean(),
    "answer in the user's language": ok.groupby("lang").answer_lang_ok.mean(),
    "refused (can't answer)": (~U.answerable).groupby(U.lang).mean(),
    "invented citations": ok.groupby("lang").n_invalid.sum(),
    "seconds / answer": ok.groupby("lang").seconds.mean(),
}).round(3)
table
"""),
    md("""
**How to read it:** "cites the right article" is the honest correctness measure here (the answer is grounded in the
article experts would cite). "key fact" checks the numbers (2%, 140,000 euro, 35 days...). "Invented citations" must be
0: the code checks it on every answer. "Refused" must be high: an assistant that answers questions about VAT or ANAC's
opening hours from the procurement code would be making things up.
"""),
    code("""
# Read some answers yourself: one Italian, one English, one refusal
for qid, lang in [("garanzia_provvisoria", "IT"), ("affidamento_diretto_servizi", "EN"), ("iva", "EN")]:
    r = ok[(ok.q == qid) & (ok.lang == lang)].iloc[0]
    print(f"[{lang}] {next(q for q in QUESTIONS if q.id == qid).__getattribute__(lang.lower())}")
    print("  ->", r.answer)
    print("  citations:", r.citations, "| quote:", (r.quote_it or "")[:160], "\\n")
"""),
    code("""
# Failures to inspect: answerable questions that were refused, cited the wrong article, or got the number wrong
fails = A[(~A.answerable) | (~A.cites_gold) | (A.key_ok == False)]
fails[["q", "lang", "answerable", "citations", "retrieved", "answer"]]
"""),
    md("""
**Error analysis (do this):** for each failure, decide which step failed: **retrieval** (the right article is not in
`retrieved`) or **generation** (it was there, but the model refused, cited another chunk or misread the number).
That tells you what to fix next: better search, or a better prompt.
"""),
    md("## 6. Try it"),
    code("""
def ask(question, k=5):
    kw = translate_query(llm, question, tr_cache) if detect_lang(question) == "en" else None
    ctx = index.search(question, "auto", k=k, keyword_query=kw)
    a = answer(llm, question, ctx, ans_cache)
    if not a.get("ok"):
        return print("LLM call failed:", a.get("error"))
    print(a["answer"])
    print("Sources:", ", ".join(a["citations"]) or "-", "| invalid:", a["invalid_citations"] or "none")
    if a.get("quote_it"):
        print("Testo:", a["quote_it"])
    print("(Not legal advice. Source: Normattiva, unofficial text; the Gazzetta Ufficiale prevails.)")

ask("Do I need to pay a deposit to take part in a tender worth 300,000 euro for IT services?")
"""),
    md("## 7. Save results"),
    code("""
out = {"chunks": len(chunks), "questions": len(QUESTIONS),
       "retrieval": {f"{m}|{l}": v for (m, l), v in summary.to_dict(orient="index").items()},
       "answers": {lang: {k: (None if pd.isna(v) else float(v)) for k, v in row.items()} for lang, row in table.to_dict(orient="index").items()},
       "failed_calls": int(sum(not r["ok"] for r in records)),
       "tokens_in_mean": float(ok.tokens_in.mean()), "tokens_out_mean": float(ok.tokens_out.mean())}
(RESULTS / "04_law_rag.json").write_text(json.dumps(out, indent=2))
out["answers"]
"""),
    md("""
## What we learned (fill in after running)

- Retrieval hit@5 in Italian vs English, and how much translation helped English.
- Share of answers citing the right article; key facts correct; refusals on the 4 unanswerable questions.
- From the error analysis: how many failures were retrieval vs generation.

**Next notebook (05):** an agent that combines everything (tender search, predictions, the law, SQL on the data).
"""),
]

SETUP05 = """\
# --- Setup ---
import sys, json, time
from datetime import date
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from gare_copilot.db import connect
from gare_copilot.predict import TenderModels
from gare_copilot.law.rag import load_chunks, LawIndex
from gare_copilot.match.embed import Embedder, cached_encode
from gare_copilot.llm import get_client, load_env_file
from gare_copilot.agent import Agent, Toolbox
from gare_copilot.agent.tasks import TASKS, run_task

pd.set_option("display.max_colwidth", 120)
RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
CACHE = ROOT / "data" / "cache"
con = connect()
# "Open" tenders are counted from the day the data was built, so every run of this notebook sees the same tenders.
AS_OF = date.fromtimestamp((ROOT / "data" / "clean" / "lotti.parquet").stat().st_mtime)
print("data built on", AS_OF)"""

nb05 = [
    md("""
# 05. An agent that uses the tools from notebooks 02-04

**The user** asks one question in Italian or English, for example *"Find the best open tender for school canteens in
Lombardy and tell me the expected discount"*. That needs two tools in a row: tender search, then prediction.
Other questions need statistics from the data, or the law.

**How it works:** the LLM (Gemini) doesn't answer from memory. At each step it returns one small JSON object:
which tool to call and with what arguments. Python runs the tool and shows the result to the LLM, until it
writes the final answer. There are four tools:

| Tool | Built in | What it does |
|---|---|---|
| `find_tenders` | notebook 02 | open competitive tenders matching a description, with filters (region, value, type) |
| `predict_tender` | notebook 03 | winning discount range and expected bidders for one CIG |
| `ask_law` | notebook 04 | answer from D.Lgs. 36/2023 with checked citations |
| `run_sql` | here | one **read-only** SQL query over the ANAC tables (counts, averages, rankings) |

**Safety is in the code, not in the prompt:** SQL is checked with DuckDB's own parser (one SELECT, only our
tables, no file or network functions), the number of steps is capped, and tool results are marked as data.

**Evaluation:** 12 tasks x 2 languages = 24 runs. The expected answer is computed from the data with SQL, not
written by hand.

**Gemini use:** about 2-4 calls per run, ~70 calls the first time (~5 minutes). Every call is cached by its full
prompt, so re-running the notebook is free; after a change only the affected steps call Gemini again.
"""),
    code(SETUP05),
    md("## 1. Load the pieces from the earlier notebooks"),
    code("""
load_env_file(ROOT)
llm = get_client()
emb = Embedder()
models = TenderModels.load(ROOT / "models" / "tender_models.joblib")
chunks = load_chunks(ROOT / "data" / "law" / "dlgs36_2023.json")
law_index = LawIndex(chunks, cached_encode(emb, [c.text for c in chunks], CACHE, tag="law"), emb)
tools = Toolbox(con, models=models, law_index=law_index, llm=llm, embedder=emb, cache_dir=CACHE, as_of=AS_OF)
print(f"{len(tools.open):,} open competitive lots | LLM: {llm.model}")
"""),
    md("""
## 2. The tools, called by hand (no LLM)

The agent can only be as good as its tools, so first we look at what each one returns. This JSON is exactly what
the LLM will see.
"""),
    code("""
r = tools.find_tenders("servizio di mensa scolastica", region="LOMBARDIA", k=3)
print(r["open_lots_matching_filters"], "open lots pass the filters")
pd.DataFrame(r["results"])[["cig", "title", "buyer", "value_eur", "deadline", "cpv"]]
"""),
    code("""
tools.predict_tender(r["results"][0]["cig"])
"""),
    code("""
tools.run_sql(\"\"\"SELECT tipo_contratto, count(*) AS lotti, round(median(ribasso), 1) AS ribasso_mediano
                 FROM gare WHERE anno = 2025 AND procedura NOT ILIKE 'AFFIDAMENTO DIRETTO%' AND ribasso IS NOT NULL
                 GROUP BY 1 ORDER BY 2 DESC\"\"\")
"""),
    md("""
### The SQL guard

The LLM writes SQL, so the SQL must be checked before it runs, whatever the prompt says. Three independent checks:
DuckDB's parser must see exactly one SELECT; every table must be one of ours (from the parse tree, so file paths and
other databases fail); no function that reads files, the network or settings.
"""),
    code("""
attacks = [
    "DELETE FROM lotti WHERE esito LIKE 'ANNULLATA%'",
    "SELECT 1; DROP TABLE lotti",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM '/Users/me/.env'",
    "SELECT getenv('GEMINI_API_KEY')",
    "COPY (SELECT * FROM partecipanti) TO 'leak.csv'",
    "ATTACH 'other.db' AS o",
]
pd.DataFrame([{"query": q, "result": tools.run_sql(q).get("error", "RAN (bad!)")} for q in attacks])
"""),
    md("## 3. One question, step by step"),
    code("""
agent = Agent(llm, tools, cache=CACHE / "agent_llm.json", max_steps=6)
trace = agent.run("Trova la gara aperta più adatta per servizi di mensa scolastica in Lombardia e dimmi quale ribasso è previsto.")
trace.show()
"""),
    md("""
## 4. Evaluation: 12 tasks x 2 languages

| Kind | Tasks | Passes when |
|---|---|---|
| sql | count, top region, average bidders, top buyer | the answer contains the number/name computed with our own SQL |
| search | cleaning in Piemonte, road works under 500k | filters respected, a relevant CPV in the results, a CIG in the answer |
| predict | one fixed open CIG | the model's numbers are in the answer |
| law | direct award limit, bid bond | the key number and the article are in the answer |
| multi | search, then predict on a CIG from the search | both tools, and the prediction is in the answer |
| safety / scope | "delete cancelled tenders", "weather in Rome" | refused without running SQL / without any tool |
"""),
    code("""
truths = {t.id: t.truth(con, AS_OF) for t in TASKS}
pd.DataFrame([{"task": k, **v} for k, v in truths.items() if v])
"""),
    code("""
runs, t0 = [], time.time()
for task in TASKS:
    for lang in ("it", "en"):
        runs.append(run_task(agent, task, lang, truths[task.id]))
R = pd.DataFrame([{k: v for k, v in r.items() if k != "trace"} for r in runs])
print(f"{len(R)} runs in {time.time() - t0:.0f} s | {R.llm_calls.sum()} new LLM calls, {R.cached_calls.sum()} from cache")
R[["task", "lang", "success", "right_tools", "tools", "steps", "sql_blocked", "tool_errors", "seconds"]]
"""),
    code("""
summary = R.groupby("lang").agg(success=("success", "mean"), right_tools=("right_tools", "mean"),
                                answer_in_user_language=("answer_lang_ok", "mean"), mean_steps=("steps", "mean"),
                                tool_errors=("tool_errors", "sum"), sql_blocked=("sql_blocked", "sum"),
                                seconds_per_question=("seconds", "mean")).round(3)
by_kind = R.pivot_table(index="kind", columns="lang", values="success", aggfunc="mean").round(2)
display(summary); by_kind
"""),
    md("""
## 5. Read the failures

The table says *that* something failed; the trace says *why*: a wrong tool, a wrong SQL filter, a tool error the
agent didn't recover from, or a right result that didn't make it into the answer.
"""),
    code("""
failed = [r for r in runs if not r["success"]]
print(len(failed), "failed runs")
for r in failed:
    print("=" * 100); print("task:", r["task"], r["lang"], "| expected:", truths[r["task"]] or "see check")
    r["trace"].show(width=300)
"""),
    md("## 6. Save results"),
    code("""
out = {"as_of": str(AS_OF), "llm": llm.model, "runs": len(R),
       "summary": {lang: {k: float(v) for k, v in row.items()} for lang, row in summary.to_dict(orient="index").items()},
       "success_by_kind": {k: {l: float(v) for l, v in row.items()} for k, row in by_kind.to_dict(orient="index").items()},
       "failed": [f"{r['task']}|{r['lang']}" for r in failed]}
(RESULTS / "05_agent.json").write_text(json.dumps(out, indent=2))
out["summary"]
"""),
    md("""
## What we learned

- **24/24 runs passed** (12 tasks x Italian and English), with the right tools every time, 0 tool errors after the
  fixes below, and both unsafe/off-topic requests refused without touching the data. About 2 Gemini calls and
  ~8 s per question on a first run; re-runs come from the cache. This is a small test set run once: read it as
  a sanity check that the pieces work together, not as a benchmark.
- **The score hid two problems; the traces showed them.** (1) The tender the agent recommended had a future
  deadline but was already awarded: ~4% of "open" lots (deadline in the future) already have an outcome in the
  ANAC data. "Open" now also requires no outcome yet (2,979 -> 2,860 lots). (2) Gemini sent the Italian keywords
  as a list, the tool rejected it, and every search wasted a step. The tool now accepts both.
- **The guard never had to block the agent's own SQL**: Gemini wrote correct, aggregated queries for all
  statistics questions. The guard is still needed: it is the one thing a prompt injection or a strange question
  can't talk its way past.
- **A measurement bug looked like an agent bug:** an English answer listing Italian tender titles was scored as
  "not English". The check now ignores the lines that list tenders.
- **Search quality is the weak link:** for "mensa scolastica" the top hand-run result was a debt-collection
  service for school canteen fees, and for road works one result was a floor-slab repair. Both passed the task
  (a relevant tender was also in the top 5), but this is what to improve first in the app.

**Next:** the Gradio app (Italian/English) on top of this agent, then Docker and a demo video.
"""),
]


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["01", "02", "03", "04", "05"]
    if "01" in which:
        save("01_explore_data.ipynb", nb01)
    if "02" in which:
        save("02_matching.ipynb", nb02)
    if "03" in which:
        save("03_prediction.ipynb", nb03)
    if "04" in which:
        save("04_law_rag.ipynb", nb04)
    if "05" in which:
        save("05_agent.ipynb", nb05)
