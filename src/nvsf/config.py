"""Load the TOML research configuration."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.toml"


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    root: Path

    def __getitem__(self, key: str) -> dict[str, Any]:
        return self.raw[key]

    @property
    def cache_dir(self) -> Path:
        p = Path(self.raw["data"]["cache_dir"])
        return p if p.is_absolute() else self.root / p

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    # Relative paths resolve against the repository root, not the shell's cwd.
    root = path.resolve().parent.parent if path.resolve().parent.name == "configs" else Path.cwd()
    return Config(raw=raw, root=root)
