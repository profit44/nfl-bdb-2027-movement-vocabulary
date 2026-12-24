"""Shared paths and constants for the Movement Vocabulary pipeline (NFL Big Data Bowl 2027)."""
import os
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input/nfl-big-data-bowl-2027")
LOCAL_INPUT = Path("/workspace/nfl-bdb-2027-audit/mirror/nfl-big-data-bowl-2027")
DATA_DIR = KAGGLE_INPUT if KAGGLE_INPUT.exists() else LOCAL_INPUT

ON_KAGGLE = KAGGLE_INPUT.exists()
ROOT = Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("BDB_ROOT", "/workspace/nfl-bdb-2027"))
WORK = ROOT / "data_work"      # intermediate parquet
OUT = ROOT / "results"         # tables / json
FIG = ROOT / "figures"         # figures
for d in (WORK, OUT, FIG):
    d.mkdir(parents=True, exist_ok=True)

HZ = 10.0
DT = 1.0 / HZ
MIN_SPEED_DIR = 0.5     # yd/s: below this, heading (and hence curvature) is undefined
SEASONS = (2023, 2024, 2025)
POSITIONS = ("WR", "TE", "DB", "OL", "DL")
SKILLS = ["launch", "top_speed", "braking", "turn", "reaccel", "lateral"]
SKILL_LABEL = {
    "launch": "Launch Burst",
    "top_speed": "Top-End Speed",
    "braking": "Hard Braking",
    "turn": "Turn Sharpness",
    "reaccel": "Re-Acceleration",
    "lateral": "Lateral Quickness",
}
SKILL_UNIT = {
    "launch": "yd/s\u00b2", "top_speed": "yd/s", "braking": "yd/s\u00b2",
    "turn": "yd/s\u00b2", "reaccel": "yd/s\u00b2", "lateral": "yd/s",
}
SEED = 2027
N_BOOT = 1000
