"""Scheduled job: pull and store today's forecast for every beach (retries are built into the request helper)."""
from config import SPOTS
from src import live

if __name__ == "__main__":
    failed = 0
    for spot in SPOTS:
        try:
            m = live.run(spot)["meta"]
            print(f"{spot}: mode={m['mode']} fetched_at={m['fetched_at_utc']} age_h={m['age_hours']}")
            if m["mode"] != "live":
                print("   WARNING: using stored data:", m["error"])
                failed += 1
        except Exception as exc:
            print(f"{spot}: FAILED ({exc})")
            failed += 1
    raise SystemExit(1 if failed == len(SPOTS) else 0)      # fail the job only if no beach could be pulled live
