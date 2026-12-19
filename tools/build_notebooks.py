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


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["01", "02"]
    if "01" in which:
        save("01_explore_data.ipynb", nb01)
    if "02" in which:
        save("02_matching.ipynb", nb02)
