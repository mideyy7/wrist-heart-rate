"""Constants shared by every stage. The C++ library mirrors the signal ones."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "cache"
RESULTS_DIR = ROOT / "results"

LIGHT_HZ = 64.0
MOTION_HZ = 32.0
COMMON_HZ = 64.0
SLOW_HZ = 16.0  # nothing above 4 Hz survives the band-pass, so 64 Hz is wasted work

WINDOW_S = 8.0
STEP_S = 2.0

BAND_LOW_HZ = 0.5
BAND_HIGH_HZ = 4.0
BPM_MIN = 30
BPM_MAX = 240

SUBJECTS = tuple(range(1, 16))
ACTIVITIES = {
    0: "transition",
    1: "sitting",
    2: "stairs",
    3: "table soccer",
    4: "cycling",
    5: "driving",
    6: "lunch",
    7: "walking",
    8: "working",
}
