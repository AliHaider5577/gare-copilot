"""Command line: get ANAC data and build the clean tables.

The ANAC portal blocks scripts with a web firewall, so the normal path is:
    1. open docs/download_links.html in your browser and download a batch of zips (to ~/Downloads)
    2. gare-data import ~/Downloads --delete-after     # convert them; zips deleted after conversion
    3. repeat for the next batch, then:
    gare-data build                                     # deduplicate and type -> data/clean/*.parquet
    gare-data law                                       # procurement code text from Normattiva (~5 min)

Direct download (works only if the portal lets scripts through, e.g. from another network):
    gare-data plan / gare-data fetch [--only cig]

Files already converted are skipped, so you can run any command again safely.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from tqdm import tqdm

from ..paths import CLEAN, PARQUET, RAW
from .build import build
from .catalog import DATASETS, plan
from .convert import download, zip_to_parquet
from .local import scan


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


def cmd_import(args) -> None:
    folder = args.folder.expanduser()
    found, _ignored = scan(folder)
    if not found:
        print(f"No ANAC CSV zips found in {folder}. Download them from docs/download_links.html first.")
        sys.exit(1)
    failed = []
    for i, (path, r) in enumerate(found, 1):
        out = PARQUET / r.dataset / f"{r.name}.parquet"
        if out.exists():
            print(f"[{i}/{len(found)}] {path.name}: already converted, skipping")
            continue
        print(f"[{i}/{len(found)}] {path.name} ({r.size / 1e6:,.0f} MB) -> {r.dataset}")
        try:
            rep = zip_to_parquet(path, out, r)
            print(f"  {rep['rows']:,} rows kept, {rep['dropped_old_rows']:,} pre-2024 rows dropped, "
                  f"{rep['skipped_rows']} broken rows skipped, {rep['parquet_mb']} MB, {rep['seconds']} s")
            if args.delete_after:
                path.unlink()
        except Exception as e:
            print(f"  FAILED: {e}  (if the browser download was cut off, download this file again)")
            failed.append(path.name)
    free = shutil.disk_usage(PARQUET).free if PARQUET.exists() else shutil.disk_usage(".").free
    print(f"\nDone. Free disk space: {free / 1e9:.1f} GB")
    if failed:
        print("Failed:", ", ".join(failed))
        sys.exit(1)


def cmd_law(args) -> None:
    from ..law.fetch import download_code
    from ..paths import DATA
    out = download_code(DATA / "law", pause=args.pause)
    n = len(__import__("json").loads(out.read_text())["articles"])
    print(f"\n{n} articles saved to {out}")


def cmd_build(args) -> None:
    build(memory_limit=args.memory)
    print(f"\nClean tables in {CLEAN}")


def cmd_demo(args) -> None:
    from ..paths import DATA, MODELS
    from .demo import build_demo
    info = build_demo(args.out.expanduser(), DATA, MODELS)
    for f, mb in info["files_mb"].items():
        print(f"  {f:<55} {mb:>7} MB")
    print(f"\nDemo data for {info['data_date']}: {info['total_mb']} MB in {args.out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="gare-data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "fetch"):
        s = sub.add_parser(name)
        s.add_argument("--only", nargs="+", choices=list(DATASETS), help="limit to these datasets")
        if name == "fetch":
            s.add_argument("--keep-zips", action="store_true", help="don't delete zips after conversion")
    im = sub.add_parser("import", help="convert ANAC zips downloaded in a browser")
    im.add_argument("folder", type=Path, nargs="?", default=Path("~/Downloads"), help="folder with the zips (default ~/Downloads)")
    im.add_argument("--delete-after", action="store_true", help="delete each zip after it is converted (saves disk)")
    lw = sub.add_parser("law", help="download the procurement code (D.Lgs. 36/2023) from Normattiva")
    lw.add_argument("--pause", type=float, default=1.0, help="seconds between requests (be polite)")
    b = sub.add_parser("build")
    b.add_argument("--memory", default="3GB", help="DuckDB memory limit (default 3GB, fine on an 8 GB Mac)")
    dm = sub.add_parser("demo", help="slim copy of data, models and caches for the public demo (Docker)")
    dm.add_argument("--out", type=Path, default=Path("demo"), help="output folder (default ./demo)")
    args = p.parse_args(argv)
    {"plan": cmd_plan, "fetch": cmd_fetch, "import": cmd_import, "build": cmd_build, "law": cmd_law,
     "demo": cmd_demo}[args.cmd](args)


if __name__ == "__main__":
    main()
