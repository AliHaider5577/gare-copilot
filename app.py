"""Start the Gare Copilot web app: python app.py  (same as the `gare-app` command)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from gare_copilot.app.ui import main  # noqa: E402

if __name__ == "__main__":
    main()
