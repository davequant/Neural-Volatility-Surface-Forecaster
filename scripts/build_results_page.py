"""Write the self-contained results page. Usage: python scripts/build_results_page.py [out.html]"""

from __future__ import annotations

import sys
from pathlib import Path

from nvsf.config import REPO_ROOT, load_config
from nvsf.webpage import render_page


def main(out: str = "web/build/index.html") -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.toml")
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_page(cfg, REPO_ROOT / "web" / "results_page.html"), encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(*sys.argv[1:])
