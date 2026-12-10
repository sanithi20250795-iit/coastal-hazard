"""Central settings. Edit values here, not inside the other files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"              # put the Matara .xlsx file here
CACHE = DATA / "cache"          # raw API responses are cached here
PROC = DATA / "processed"       # cleaned tables, metrics, thresholds
LOG = DATA / "forecast_log"     # every daily forecast pull is stored here
MODELS = ROOT / "models"        # trained models
for _p in (RAW, CACHE, PROC, LOG, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# Matara buoy location used for the Open-Meteo requests (the API snaps to the nearest grid cell)
LAT, LON = 5.94, 80.55
LOCAL_TZ = "Asia/Colombo"

# Clock of the Matara buoy files (hours ahead of UTC).
# The tide check (python -m src.check_tide_clock) found the clock is NOT Sri Lanka time (5.5):
# the best evidence so far implies about 8.5 (possibly China time, UTC+8). After any change here rerun:
#   src.tide, src.check_tide_clock (should say "No change needed"), src.dataset, src.train_stage1, src.train_stage2
BUOY_UTC_OFFSET_H = 8.5

# Beaches shown on the dashboard. Only Matara is validated (the buoy is there). The others reuse the Matara model
# on their own forecast and are labelled "extension, not validated". Coordinates are approximate.
SPOTS = {
    "Matara": {"lat": 5.94, "lon": 80.55, "validated": True},
    "Weligama": {"lat": 5.97, "lon": 80.43, "validated": False},
    "Midigama": {"lat": 5.97, "lon": 80.38, "validated": False},
    "Hikkaduwa": {"lat": 6.14, "lon": 80.10, "validated": False},
}

SKILLS = ("beginner", "intermediate", "advanced")
LEVEL_NAMES = {0: "LOW", 1: "MODERATE", 2: "HIGH"}

# Initial hazard cut-offs (percentiles of the measured Buoy 2 wave height) per skill level.
# These are a STARTING POINT. Instructors/lifeguards review data/processed/thresholds.json
# and the values there are what the models use.
HAZARD_PERCENTILES = {
    "beginner": (60, 85),
    "intermediate": (80, 93),
    "advanced": (90, 98),
}
LONG_PERIOD_PERCENTILE = 80     # long-period swell bumps the level up by one step

# Live forecast behaviour
FORECAST_DAYS = 3
SHOW_HOURS = 48
STALE_AFTER_H = 24
