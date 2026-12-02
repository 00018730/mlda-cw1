"""Central project settings and paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

STATE = "NH"
YEAR = 2024
# 1 = loan originated (approved), 3 = application denied
ACTIONS = (1, 3)

RAW_FILE = DATA_RAW / f"hmda_{STATE.lower()}_{YEAR}.csv"
RANDOM_STATE = 42
