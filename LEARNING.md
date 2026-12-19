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
