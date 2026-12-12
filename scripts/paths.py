"""Centralized repository path and external-tool configuration.

Resolution order for the project root directory:
1. Environment variable ``ECHOAUDIT_ROOT``
2. ``root`` key in ``config.yaml`` at the repository root (if present)
3. The parent directory of ``scripts/`` (repository root)

Resolution order for the Rscript executable (optional, used only for R parity
checks and ``.rda`` / ``.rds`` signature export):
1. Environment variable ``ECHOAUDIT_RSCRIPT``
2. ``rscript`` key in ``config.yaml`` at the repository root (if present)
3. ``Rscript`` found on ``PATH``
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def _read_simple_yaml(path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    if not path.exists():
        return cfg
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, val = line.split(":", 1)
        val = val.strip().strip('"').strip("'")
        if val:
            cfg[key.strip()] = val
    return cfg


_REPO_DEFAULT = Path(__file__).resolve().parents[1]
_CFG = _read_simple_yaml(_REPO_DEFAULT / "config.yaml")


def get_root() -> Path:
    env_root = os.environ.get("ECHOAUDIT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    cfg_root = _CFG.get("root", "").strip()
    if cfg_root:
        return Path(cfg_root).expanduser().resolve()
    return _REPO_DEFAULT


def get_rscript() -> str:
    env_r = os.environ.get("ECHOAUDIT_RSCRIPT", "").strip()
    if env_r:
        return env_r
    cfg_r = _CFG.get("rscript", "").strip()
    if cfg_r:
        return cfg_r
    found = shutil.which("Rscript")
    if found:
        return found
    raise FileNotFoundError(
        "Rscript executable not found on PATH. Install R or set ECHOAUDIT_RSCRIPT "
        "(or `rscript` in config.yaml)."
    )


def literature_dir(root: Path) -> Path:
    """Locate the source papers without guessing between multiple manifests."""
    configured = os.environ.get("ECHOAUDIT_LITERATURE", "").strip() or _CFG.get("literature")
    if configured:
        path = Path(configured).expanduser()
        return (path if path.is_absolute() else root / path).resolve()

    folder = root / "data" / "signatures"
    default = folder / "literature"
    if (default / "MANIFEST.csv").is_file():
        return default
    sources = [item.parent for item in folder.glob("*/MANIFEST.csv") if item.is_file()]
    if len(sources) > 1:
        raise ValueError("Found multiple study manifests. Set ECHOAUDIT_LITERATURE to select one.")
    return sources[0] if sources else default


ROOT = get_root()
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MANUSCRIPT = ROOT / "manuscript"
FIGURES = MANUSCRIPT / "figures"
TABLES = MANUSCRIPT / "tables"
