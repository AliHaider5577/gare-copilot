"""Project folders. Everything under data/ is git-ignored (licensed data, large files)."""

from pathlib import Path


def project_root() -> Path:
    """The folder that contains pyproject.toml (works from notebooks/ too)."""
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists() and (p / "src" / "gare_copilot").exists():
            return p
    return Path(__file__).resolve().parents[2]


ROOT = project_root()
DATA = ROOT / "data"
RAW = DATA / "raw"          # downloaded zip files (deleted after conversion by default)
PARQUET = DATA / "parquet"  # one Parquet file per downloaded resource, all columns as text
CLEAN = DATA / "clean"      # deduplicated, typed tables used by notebooks and the app
