# LEARNING.md: why each decision

Read before an interview. Each point answers "why did you do it this way?".

## Step 1–2: data

### 1. Why ANAC data?
It's the official national database of public contracts (every lot has a CIG code), it's updated monthly, and it's
open (CC BY-SA 4.0). The award file has the two things we want to predict: the winning discount (`ribasso`) and the
number of bidding companies.

### 2. Why CSV and not the OCDS JSON?
OCDS is an international standard, which is nice, but ANAC's OCDS file is about 3.2 GB **per month** and its contract
records don't carry the bidder count. The CSV files hold the fields we need at about 1/30 of the size.
Choosing the smaller source that answers the question is an engineering decision worth saying out loud.

### 3. Why read the CSV straight out of the zip?
An 8 GB laptop with ~18 GB of free disk can't unzip everything. `pyarrow` reads the CSV from inside the zip in
16 MB blocks and writes Parquet as it goes, so memory stays flat and the disk only ever holds one zip.

### 4. Why keep every column as text first?
Real public data has odd values (empty strings, "7.0" in an integer column, dates in the wrong field). If the
converter guessed types, one bad row could crash a 2-hour download. Text in, then types in one SQL step
(`TRY_CAST`): bad values become NULL and are counted, not hidden.

### 5. Why "newest version wins"?
ANAC publishes a yearly snapshot and then monthly "delta" files with new and **changed** lots (for example, when
the outcome is added). The same CIG appears several times; we keep the row from the newest file (`_order`).
Without this step, counts would be inflated and outcomes out of date.

### 6. Why only 2024 onwards?
The new procurement code (D.Lgs. 36/2023) applies from July 2023. Rules on thresholds and direct awards changed, so
older data follows different rules. 2024 is the first full year under the new code.

### 7. Why separate competitive procedures from direct awards?
Direct awards (`affidamento diretto`) have one company and almost always a 0% discount. If we left them in, a model
predicting "0% and one bidder" would look very accurate while being useless for real competitive tenders.
The filter lives in one place: `COMPETITIVE` in `src/gare_copilot/db.py`.

### 8. Why test with synthetic files?
Tests must run in seconds, without internet and without licensed data, including on GitHub Actions. The fake files
copy the real header and include the tricky cases: doubled quotes, a title with a newline, a broken row,
two versions of the same lot.

### 9. Licences (say this in interviews)
ANAC data is CC BY-SA 4.0: free to use with credit, and anything we share that is built from it must keep the same
licence. So the code is MIT, the data stays out of git, and any published processed data is CC BY-SA with credit
to ANAC. The portal labels the OCDS files CC BY but the files themselves say CC BY-SA, so we follow the stricter one.

### 10. Why download in the browser instead of a script?
The ANAC portal is behind a web firewall (F5) that answers scripts with "Request Rejected", while browsers get the
files. We could fake a browser's headers, but deliberately getting around a site's bot protection is not
something to do, even for open data. So the code supports both: `gare-data fetch` for direct download where it's
allowed, and `gare-data import` for zips downloaded by hand. The file name tells the code which dataset it is and
how new it is. Real data projects often have this kind of obstacle; adapting the pipeline is part of the job.

## Notebook 02: matching

### 11. How do you evaluate search without hand-labelling?
Every lot has a CPV code chosen by the buyer. For each test profile we wrote down the CPV prefixes a real company
would bid on; a result is relevant if its CPV matches. The search only sees the title, never the CPV, so it can't
cheat. Weakness: buyers sometimes choose a wrong or generic CPV, so labels are noisy. Good for comparing methods,
not for claiming an exact number. We check the false positives by hand to estimate the noise.

### 12. Why P@10 and nDCG@10?
A user looks at the first screen of results. P@10 = how many of those 10 are useful. nDCG@10 also rewards putting the
good ones at the very top. Recall@100 is reported but stays low because a CPV like "IT services" covers thousands
of lots: no user wants all of them.

### 13. Why a local multilingual embedding model?
Titles are Italian; users may write English. multilingual-e5-small maps both languages into the same vector space,
runs on the laptop (no API cost, no rate limit, data stays local) and embeds 40k titles in minutes. Gemini
embeddings would work too, but 40k calls on the free tier would take hours.

### 14. Why hybrid search again?
Same reason as in the Defect Copilot: keywords catch exact technical terms, embeddings catch meaning and other
languages. RRF merges them by rank, so their different score scales don't matter.

### 15. Why an inverted index for BM25?
The Defect Copilot BM25 looped over every document (fine for 34 manual sections). Here the corpus is 40k titles:
an inverted index only touches documents containing the query words, so a query takes milliseconds.

### 16. Why LLM query expansion and not an LLM per tender?
Asking an LLM to judge 40k tenders would cost hours on the free tier. Instead, one call per profile turns it into
the Italian words buyers write ("illuminazione pubblica", "servizio di igiene ambientale"), and fast keyword search
does the rest. Cached, so re-running costs nothing. The notebook measures if it actually helps.

### 17. Bilingual = measured, not claimed
The same profile is written in Italian and English; we report results for both and the overlap of their top 10.

### 18. Three bugs the first run of notebook 02 caught (good interview story)
1. **Sample before filter.** DuckDB applies `USING SAMPLE` right after `FROM`, before `WHERE`. Asking for 40,000
   competitive lots gave 4,201 (40,000 random lots of any kind, then filtered). Fix: sample from a filtered subquery.
   Lesson: always print the size of what you built.
2. **Filters leaking.** When fewer documents passed the filters than results requested, excluded ones filled the
   list (Rome and Cosenza in a "Veneto" search). Fix: drop excluded documents after ranking; a test now checks it.
3. **Wrong label definition, not wrong search.** For "electrical installation and maintenance" 7 of 9 "errors" were
   street-lighting and electrical maintenance lots coded CPV 50232/50711, which the profile didn't list. The
   error analysis found it in five minutes. Lesson: look at the errors before trying to fix the model.

### 19. ALL CAPS hurts embeddings
ANAC titles are uppercase. Sub-word tokenizers split capitals into rare pieces the model saw little in training.
We lowercase before embedding, and notebook 02 measures the difference on 10,000 titles instead of assuming it.

### 20. Results after the fixes (40,000 lots, 12 profiles)
- Lowercasing ALL-CAPS titles before embedding: P@10 EN 0.37 -> 0.43, IT 0.61 -> 0.68 (measured on 10,000 titles).
- Italian queries: dense 0.83, hybrid 0.81, keywords 0.79. All good; keywords alone are already strong in Italian.
- English queries: dense 0.49, hybrid 0.37, keywords 0.18. For English, adding keywords HURTS: English words that
  appear in Italian titles by chance ("STREET FOOD" for "street lighting") pull in noise.
- Decision: route by language ("auto"): Italian -> hybrid, English -> dense, or hybrid with LLM-translated keywords.

### 21. Missing region field
ANAC's `sezione_regionale` is empty for ~9 in 10 recent lots, but `provincia` is filled. We map all 114 province
names that appear in the data (including old Sardinian provinces) to the 20 regions (`geo.py`). Lesson: check
field completeness on the data you'll actually serve (open tenders), not only on the historical data.

### 22. Label noise, round two
"security" had P@10 0.1 in Italian, but 7 of 9 "errors" were armed guarding coded CPV 98341 (building guarding,
porters), not 7971. Two profiles out of twelve had incomplete CPV lists. Each fix came from reading 10 results.

### 23. One LLM call fixes English search (final notebook 02 results)
P@10 on 40,000 lots, 12 profiles:

| Method | Italian | English |
|---|---|---|
| keywords (BM25) | 0.87 | 0.20 |
| embeddings (e5-small, lowercased) | 0.84 | 0.51 |
| hybrid | 0.86 | 0.38 |
| auto (IT -> hybrid, EN -> embeddings) | 0.86 | 0.51 |
| **auto + LLM keywords for English** | **0.86** | **0.80** |

Gemini turns "Installation and maintenance of electrical systems and public street lighting" into the words buyers
write ("manutenzione impianti elettrici, pubblica illuminazione, efficientamento energetico..."), and the keyword
search does the rest. Cost: one call per English search, none for Italian; 24 calls for the whole evaluation,
cached. Note that keyword search with LLM keywords alone (0.83 for EN) is almost as good: the LLM supplies the
vocabulary, BM25 supplies precision.

Catering errors were half real (meal vouchers, "buoni pasto", are not catering) and half label noise (CPV 55300,
general restaurant services). The 0.6 is honest; the true value is a bit higher.

## Notebook 03: prediction

### 24. Leakage: only what is known at publication
Award value, offers received, max/min discount are known only after the award. Using them would make test scores
look great and the app useless. Features: base value, type, procedure, award criterion, CPV, region, duration, lots,
PNRR, month, and the buyer's PAST behaviour.

### 25. Buyer history without cheating (out-of-fold target encoding)
"This buyer usually gets 20% discounts" is a strong signal. But if a training row's own discount is part of its
buyer's average, the model sees the answer. So training rows get averages computed on the other 4 of 5 folds; new
tenders get the full training average. Small buyers are shrunk toward the global mean (2 tenders are weak evidence).

### 26. Time split, not random split
Train 2024-2025, test 2026: the way the model is used. A random split lets the same buyer and month appear on both
sides and gives optimistic numbers.

### 27. Hurdle model for the 0% spike
A third of awards report exactly 0%. One regression would predict a blurred middle value, wrong for both groups.
Model 1: probability of 0%. Model 2: discount when above 0 (as p10/p50/p90). The app shows both, which is more
useful than one blended number.

### 28. Quantile regression for an honest range
Three models predict the 10th, 50th and 90th percentile. If the p10-p90 range contains the real discount ~80% of the
time on 2026 tenders, the range is calibrated. We report the coverage instead of claiming it.

### 29. Why scikit-learn HistGradientBoosting and not LightGBM / XGBoost
Same family (gradient-boosted trees, histogram-based, native categories and missing values), fast on 100k+ rows,
and no system library to install (LightGBM wheels on Apple Silicon often need `brew install libomp`). For this data
size the difference in accuracy is small; the simpler install wins for a portfolio others should run.

### 30. Baselines first
Each model is compared to "median (or rate) of past tenders in the same CPV sector and region", with fallbacks for
small groups. That's what a careful analyst does in Excel. A model that can't beat it doesn't ship.

### 31. Train/serving skew (found in the first real run of notebook 03)
The award criterion was the 5th most important feature. But it comes from the AWARD file: for open tenders, which
the app predicts, it's always empty, and in training "empty" meant something (no-criterion awards had 0% discount
65% of the time). The model would read every open tender as "probably 0%". Fix: train without it, measure the cost,
ship that model. Rule: a feature must be available, with the same meaning, at prediction time.

### 32. Conformal calibration of the range
Quantile models trained on 2024-2025 covered 75% of 2026 discounts with their p10-p90 range, not 80%: the future
shifted (mean discount fell from 14.7% to 12.7%). Fix: hold out the newest 15% of training as a calibration set,
measure how far real values fall outside the range there, widen by that amount. Simple, no assumptions about the
distribution, and the notebook reports the new coverage and the new width (wider = honest about uncertainty).
First version kept the calibration months out of training for good: the bidder model got worse (MAE 2.37 -> 2.72)
because it lost the months closest to 2026. Fix: measure the widening on the held-out months, then retrain every
model on the full training period and keep the widening.

### 33. Final prediction numbers, and what the criterion really cost
After refitting on all of 2024-2025: discount MAE 9.18 (baseline 9.97), AUC for 0% 0.91 (baseline 0.83), bidders MAE
2.66 (baseline 3.10), range coverage 79.6%. Bidders stayed worse than the first model (2.39), so that cost came from
dropping the award criterion, not from calibration: the criterion (price only vs quality) really does affect how many
companies bid. We pay it on purpose, because the app can't know the criterion for open tenders. If a future
version reads it from the tender notice, it can come back.

## Notebook 04: questions about the law (RAG)

### 34. Check the test answers against the source, not memory
While writing the test set, I wrote that a contract can be signed 35 days after the award (the old code's rule).
The current text (art. 18, c. 3) says 32 days. Every key fact in the test set was checked against the downloaded
text, and notebook 04 re-checks them automatically: if the law changes, the check fails visibly.

### 35. Be polite to public APIs
Exploring Normattiva's API with ~460 parallel requests got us rate-limited. The downloader asks for one article at a
time with a pause, retries with growing waits, and saves each article as it arrives, so it can resume.

### 36. Chunk the way the domain cites
Italian lawyers cite "art. 106, comma 1". Chunks follow commi: short articles whole, long ones in groups of
consecutive commi (~1,500 characters), each starting with the article number and title. The chunk id is the
citation the user sees.

### 37. Answer in the user's language, quote the original
The law exists only in Italian, and a translation isn't legally binding. So the answer is in the user's language,
the citation is the Italian article, and a word-for-word Italian quote is included. English questions are first
rewritten into Italian legal vocabulary (one call), like the English tender search in notebook 02.

### 38. Stopwords belong to a corpus, not to a language
For tender titles, words like "affidamento", "procedura" and "lotti" appear almost everywhere, so they were dropped.
Reusing that list on the law removed its most important words: "affidamento diretto" questions never found
art. 50. The law index now has its own list (grammar words only) and a stronger stemmer, so "affidare
direttamente" matches "affidamento diretto". Keyword search hit@5 in Italian: 0.83 -> 0.91.

### 39. Read the failures before changing the model
The first run reported 10 "invented" citations in English. Reading them: Gemini cited "art. 108, c. 5" when it had
been given "art. 108, c. 5-6". That's more precise, not invented. The check now accepts a paragraph inside a
retrieved passage, and still flags articles that were never retrieved: 12 -> 2.

### 40. Test the small helpers on the real inputs
"Fino a quale importo si possono affidare direttamente i lavori?" was detected as English (the word list counted
"a" as English). The question was routed to the English search and answered in English. A test now runs language
detection on every question in both languages.

### 41. Translations can add noise
Gemini's translations added "D.Lgs. 36/2023". Every article is in that decree, so as a keyword it only matched
articles citing other decrees. It's now removed before keyword search, and English questions also get a meaning
search on their Italian translation (Italian embeddings were stronger: 0.91 vs 0.83). English hit@5: 0.91 -> 0.97.
Cached answers and translations were reused, so each fix cost only a few Gemini calls.

## Notebook 05: the agent

### 42. An agent is a loop, not a framework
Each step the LLM returns one JSON object: a tool name and its arguments, or the final answer. Python runs the
tool and adds the result to the prompt. About 60 lines, works with any LLM that returns JSON, and every step is
in the trace. No LangChain needed to understand, test or debug it.

### 43. Put safety in code, not in the prompt
The prompt says "read-only", but the SQL is also checked before it runs: DuckDB's own parser must see one
SELECT, every table must be one of ours (read from the parse tree, so a file path or another database fails),
and functions that read files, the network or settings are blocked. A prompt can be talked around; this can't.

### 44. A perfect score can hide real problems: read the traces
24/24 passed, but the traces showed that the recommended tender was already awarded (about 4% of lots with a
future deadline already have an outcome in ANAC data), and that every search wasted a step because the LLM sent
keywords as a list. Both were fixed in the tools, not the prompt.

### 45. Check the checker
An English answer that listed Italian tender titles was scored "not English". The bug was in the evaluation,
not the agent. Tests are code too, and they need their own tests (the fake-LLM tests run the scoring on real data
before spending any Gemini calls).

