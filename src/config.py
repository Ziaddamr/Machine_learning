"""Loads config.yaml once and exposes absolute paths."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

SEED = CONFIG["seed"]
RAW_DATA = PROJECT_ROOT / CONFIG["paths"]["raw_data"]
PROCESSED_DIR = PROJECT_ROOT / CONFIG["paths"]["processed_dir"]
OUTPUTS_DIR = PROJECT_ROOT / CONFIG["paths"]["outputs_dir"]
ARTIFACTS_DIR = PROJECT_ROOT / CONFIG["paths"]["artifacts_dir"]


def out_dir(*parts) -> Path:
    """outputs/<parts...>, created on demand."""
    p = OUTPUTS_DIR.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
