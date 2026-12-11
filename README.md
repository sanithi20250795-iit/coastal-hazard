# Coastal Hazard Forecasting for Southern Sri Lanka (ModelX 2.0, Team Binary Belles)

Two-stage model validated at Matara only:
1. **Stage 1** learns how far the free Open-Meteo / ERA5-Ocean forecast is from what the Matara buoy measured (wave height, period, wind).
2. **Stage 2** predicts a LOW / MODERATE / HIGH hazard level per skill level from the corrected values, tide and season, and names the main drivers. Its decision cut-offs are tuned to favour recall (a missed dangerous hour is worse than a false alarm).
3. A **dashboard** (Streamlit, CoastalSafe) and an **API** (FastAPI) show the next 48 hours, always with the age of the forecast, and fall back to a stored or uncorrected forecast with a visible warning.

## Folder layout

```
coastal-hazard/
  config.py  requirements.txt  README.md  .gitignore
  .streamlit/config.toml        dark theme for the dashboard
  assets/matara.jpg             your Matara photo (jpg/jpeg/png/webp), shown on the Matara page only
  data/raw/                     the Matara .xlsx file
  data/processed/thresholds.json   hazard cut-offs (commit this file)
  models/                       stage1.joblib stage2.joblib tide.json (commit these)
  src/    matara tide openmeteo dataset cv hazard train_stage1 train_stage2 live daily_pull
          check_timezone check_tide_clock lead_time expert_review incident_check
  app/    api.py dashboard.py
  tests/  smoke_test_synthetic.py
  .github/workflows/daily.yml
```

## One-time setup (Windows PowerShell; on Mac/Linux use `source .venv/bin/activate`)

```
cd coastal-hazard
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run order (always from the `coastal-hazard` folder)

| Step | Command | What to check |
|---|---|---|
| 0 | `python tests/smoke_test_synthetic.py` | Ends with `SMOKE TEST PASSED`. Fake data; ignore its numbers. |
| 1 | `python -m src.matara` | Real row counts and Hs percentiles. |
| 2 | `python -m src.openmeteo` | Proves API access (screenshot for Section 5.1). |
| 3 | `python -m src.check_timezone` | Best clock shift; edit `BUOY_UTC_OFFSET_H` if told to. |
| 4 | `python -m src.tide` | Tide model hold-out r and RMSE. |
| 5 | `python -m src.dataset` | Builds the training table, prints **the [N] rows for Section 5.1**, quality-flag counts, the extreme-value report and the raw model-vs-buoy error. |
| 6 | `python -m src.train_stage1` | RMSE per method and fold, and whether the 10% target is met. |
| 7 | `python -m src.train_stage2` | Recall and precision per skill (raw thresholds, model, model with tuned cut-offs). |
| 8 | `streamlit run app/dashboard.py` | The website. Demo login: any email and password. |
| 9 | `uvicorn app.api:app --reload` | API at http://127.0.0.1:8000/forecast?skill=beginner&spot=Matara (docs at /docs). |

Copy the numbers printed in steps 5 to 7 (also saved in `data/processed/*.csv` and `*.json`) into Sections 5, 6 and 9 of the proposal.

## Expert review of the hazard thresholds (Sections 6 and 9)

1. `python -m src.expert_review sheet` writes `data/processed/expert_rating_sheet.csv` (40 real sea states, no system answers shown).
2. Give **the same file** to at least two surf instructors or lifeguards. They fill `rating_beginner`, `rating_intermediate`, `rating_advanced` with LOW, MODERATE or HIGH and a `rater_id` such as R1 (a code, not a name). Get their consent.
3. `python -m src.expert_review score rated_R1.csv rated_R2.csv` prints agreement with the system (accuracy, weighted kappa, dangerous misses) and agreement between the experts.
4. `python -m src.expert_review apply rated_R1.csv rated_R2.csv` writes the thresholds the experts imply into `thresholds.json` (status becomes "REVIEWED"). Then rerun `python -m src.train_stage2` and commit `thresholds.json`.

Do not share `expert_rating_key.csv`; it holds the system's answers.

## Incident cross-check (Section 9)

Make `data/incidents.csv` with the header `date,place,note` and one row per dated incident, then run
`python -m src.incident_check data/incidents.csv`. It prints the system's level on those days next to how often an
ordinary day is already MODERATE or HIGH. It is supporting evidence only.

## Forecast accuracy by lead time (Section 5.3)

`python -m src.daily_pull` stores a forecast for every beach. After pulls on at least two different days,
`python -m src.lead_time` shows how much older forecasts differ from the latest one at each lead time. This measures
forecast revision, not error against measurements (there is no live buoy).

## Before the daily GitHub job works

The job needs these files in the repository: `models/stage1.joblib`, `models/stage2.joblib`, `models/tide.json` and
`data/processed/thresholds.json`. `.gitignore` now keeps `thresholds.json`. Commit and push them once, then run the
workflow by hand (Actions tab, "daily-forecast-pull", Run workflow). It fails with a clear message if a file is missing.

## Putting the website online (the final asks for a hosted app and an offline fallback)

1. Push the project to a GitHub repository (include the four files above and `assets/matara.jpg`).
2. On https://share.streamlit.io choose "New app", pick the repository, branch, and main file `app/dashboard.py`.
3. Offline fallback for the day: run it on your own laptop with `streamlit run app/dashboard.py`. If the internet fails
   it shows the last stored forecast with its age, so do a full run with internet the night before. Keep a 3-minute
   screen recording as a last resort.

## Known limits (keep these in the proposal)

- Trained on ERA5-Ocean (reanalysis) but served on forecasts, so real errors may be larger.
- Buoys sit offshore (10 m and 20 m depth), not at a surf break. No rip-current measurements exist in the data.
- Validated at Matara only. Weligama, Midigama and Hikkaduwa reuse the Matara model and are labelled "not validated".
- Hazard levels are a proxy built from measured wave conditions, not recorded injuries. Not for emergency decisions.
- Time zone of the buoy clock was checked against the tide (see `config.py`).
