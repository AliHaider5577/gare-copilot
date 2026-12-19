"""Command line: download ANAC data and build the clean tables.

    gare-data plan                 # list the files that would be downloaded, with sizes
    gare-data fetch                # download + convert every file, one at a time (zips deleted after)
    gare-data fetch --only cig     # just one dataset (cig, aggiudicazioni, partecipanti)
    gare-data build                # deduplicate and type the data -> data/clean/*.parquet

Run it again any time: files already converted are skipped, so a broken connection only costs the current file.
"""

from __future__ import annotations

import argparse
import shutil
import sys

from tqdm import tqdm

from ..paths import CLEAN, PARQUET, RAW
from .build import build
from .catalog import DATASETS, plan
from .convert import download, zip_to_parquet


def _fmt_mb(b):
    return "?" if b is None else f"{b / 1e6:,.0f} MB"


def cmd_plan(args) -> list:
    resources = plan(args.only)
    todo = [r for r in resources if not (PARQUET / r.dataset / f"{r.name}.parquet").exists()]
    for r in resources:
        done = "done" if r not in todo else "todo"
        print(f"{done:4}  {r.dataset:15} {r.name:32} {_fmt_mb(r.size):>10}")
    total = sum(r.size or 0 for r in todo)
    print(f"\n{len(todo)} of {len(resources)} files to download, about {total / 1e9:.1f} GB in total "
          f"(one at a time: the disk holds at most one zip).")
    free = shutil.disk_usage(PARQUET.parent if PARQUET.parent.exists() else ".").free
    print(f"Free disk space: {free / 1e9:.1f} GB")
    return todo


def cmd_fetch(args) -> None:
    todo = cmd_plan(args)
    failed = []
    for i, r in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {r.dataset}/{r.name}")
        try:
            with tqdm(total=r.size, unit="B", unit_scale=True, desc="download") as bar:
                zip_path = download(r, RAW / r.dataset, progress=bar.update)
            rep = zip_to_parquet(zip_path, PARQUET / r.dataset / f"{r.name}.parquet", r)
            print(f"  converted: {rep['rows']:,} rows kept, {rep['dropped_old_rows']:,} pre-2024 rows dropped, "
                  f"{rep['skipped_rows']} broken rows skipped, "
                  f"{rep['parquet_mb']} MB Parquet, {rep['seconds']} s")
            if not args.keep_zips:
                zip_path.unlink()
        except Exception as e:  # keep going: one bad file shouldn't stop a 2-hour download
            print(f"  FAILED: {e}")
            failed.append(r.name)
    if failed:
        print("\nFailed files (run the same command again to retry):", ", ".join(failed))
        sys.exit(1)
    print("\nAll files converted. Next: gare-data build")


def cmd_build(args) -> None:
    build(memory_limit=args.memory)
    print(f"\nClean tables in {CLEAN}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="gare-data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "fetch"):
        s = sub.add_parser(name)
        s.add_argument("--only", nargs="+", choices=list(DATASETS), help="limit to these datasets")
        if name == "fetch":
            s.add_argument("--keep-zips", action="store_true", help="don't delete zips after conversion")
    b = sub.add_parser("build")
    b.add_argument("--memory", default="3GB", help="DuckDB memory limit (default 3GB, fine on an 8 GB Mac)")
    args = p.parse_args(argv)
    {"plan": cmd_plan, "fetch": cmd_fetch, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
