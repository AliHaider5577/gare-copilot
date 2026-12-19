"""Download one ANAC zip and turn it into a Parquet file.

Why Parquet: a 100 MB zipped CSV becomes a ~60 MB Parquet file that DuckDB reads in seconds, column by column.

How (memory-safe on an 8 GB laptop):
- the CSV is read straight out of the zip in blocks of rows (it is never unpacked to disk),
- every column is kept as text here; types (numbers, dates) are set later in one place (build.py),
- broken rows are skipped and counted, not silently lost,
- the zip is deleted after a successful conversion (unless keep_zip=True), so the disk only ever holds one zip.
"""

from __future__ import annotations

import csv
import io
import json
import time
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import requests

from .catalog import HEADERS, Resource

BLOCK = 16 << 20  # 16 MB of CSV text per block

# Rows we don't need are dropped while converting, to save disk (the 2026 delta files also contain updates
# to old tenders). Text comparison works because years and ISO dates sort like text.
FROM_YEAR = "2024"
ROW_FILTERS = {
    "cig": lambda b: pc.greater_equal(b.column("anno_pubblicazione"), FROM_YEAR),
    "aggiudicazioni": lambda b: pc.or_kleene(pc.is_null(b.column("data_aggiudicazione_definitiva")),
                                             pc.greater_equal(b.column("data_aggiudicazione_definitiva"), FROM_YEAR)),
}


def download(res: Resource, dest_dir: Path, retries: int = 4, progress=None) -> Path:
    """Download res into dest_dir (resumes after a failed attempt is not supported: it restarts)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / res.filename
    if target.exists() and zipfile.is_zipfile(target):
        return target
    tmp = target.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(res.url, headers=HEADERS, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        if progress:
                            progress(len(chunk))
            if not zipfile.is_zipfile(tmp):
                raise OSError("downloaded file is not a valid zip")
            tmp.rename(target)
            return target
        except (requests.RequestException, OSError) as e:
            if attempt == retries:
                raise
            wait = 10 * attempt
            print(f"  download failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _csv_member(zf: zipfile.ZipFile) -> str:
    names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
    if len(names) != 1:
        raise ValueError(f"expected one CSV inside the zip, found {names}")
    return names[0]


def _header(zf: zipfile.ZipFile, member: str) -> list[str]:
    with zf.open(member) as f:
        first = io.TextIOWrapper(f, encoding="utf-8-sig", newline="").readline()
    cols = next(csv.reader([first], delimiter=";", quotechar='"'))
    return [c.strip().lower() for c in cols]


def zip_to_parquet(zip_path: Path, out_path: Path, res: Resource, filter_rows: bool = True) -> dict:
    """Convert one zipped CSV to Parquet. Returns a small report (rows kept, rows dropped, broken rows, seconds)."""
    t0 = time.time()
    skipped = 0
    dropped = 0
    row_filter = ROW_FILTERS.get(res.dataset) if filter_rows else None

    def on_bad_row(row):
        nonlocal skipped
        skipped += 1
        return "skip"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.part")
    rows = 0
    with zipfile.ZipFile(zip_path) as zf:
        member = _csv_member(zf)
        cols = _header(zf, member)
        read = pacsv.ReadOptions(column_names=cols, skip_rows=1, block_size=BLOCK, encoding="utf8")
        parse = pacsv.ParseOptions(delimiter=";", quote_char='"', double_quote=True,
                                   newlines_in_values=True, invalid_row_handler=on_bad_row)
        conv = pacsv.ConvertOptions(column_types={c: pa.string() for c in cols}, strings_can_be_null=True,
                                    null_values=[""], quoted_strings_can_be_null=True)
        extra = {"_source": res.name, "_order": res.order}
        with zf.open(member) as f:
            reader = pacsv.open_csv(f, read_options=read, parse_options=parse, convert_options=conv)
            schema = reader.schema.append(pa.field("_source", pa.string())).append(pa.field("_order", pa.int32()))
            with pq.ParquetWriter(tmp, schema, compression="zstd") as w:
                for batch in reader:
                    if row_filter is not None:
                        before = batch.num_rows
                        batch = batch.filter(pc.fill_null(row_filter(batch), False))
                        dropped += before - batch.num_rows
                    n = batch.num_rows
                    if n == 0:
                        continue
                    arrays = [*batch.columns, pa.array([extra["_source"]] * n, pa.string()),
                              pa.array([extra["_order"]] * n, pa.int32())]
                    w.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
                    rows += n
    tmp.rename(out_path)
    report = {"resource": res.name, "rows": rows, "dropped_old_rows": dropped, "skipped_rows": skipped,
              "seconds": round(time.time() - t0, 1), "parquet_mb": round(out_path.stat().st_size / 1e6, 1)}
    out_path.with_suffix(".json").write_text(json.dumps(report))
    return report
