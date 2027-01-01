# Cumulus Backend

FastAPI service and Python package (`cumulus`) behind the Cumulus forecast map for Ghana. It serves:
- the 46-day IFS-UNet rainfall outlook, with map tiles, area means and point/area series;
- the seasonal (wass2s) products;
- the advisory and model endpoints.

**Live API:** https://cumulus-backend-jn7m.onrender.com (try [`/health`](https://cumulus-backend-jn7m.onrender.com/health)) · **Frontend:** [`cumulus-frontend`](https://github.com/samankwah/cumulus-frontend)

The repo is self-contained:
- runtime config is in `configs/`;
- the forecast artifacts, district geometry and a baseline model are committed under `data/`.

## Quick start

Requires Python 3.11 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m uvicorn cumulus.main:app --app-dir src --port 8000   # http://127.0.0.1:8000/docs
```

`scripts\start-backend-local.ps1` does the same on `0.0.0.0:8000`. It refuses to start if port 8000 is already in use (pass `-ForceRestart` to replace it). It also chooses an upstream forecast source for the seasonal endpoints, in this order:
1. `CUMULUS_ERA5_FORECAST_PATH`, `CUMULUS_GFS_FORECAST_PATH` or `CUMULUS_UPSTREAM_FORECAST_PATH`;
2. otherwise `data/raw/{era5,gfs}/manifest.json`;
3. otherwise the bundled `data/sample_forecast_smoke.nc`.

Optional extras:
- `.[ingest]`: needed for the 46-day ingest.
- `.[grib]`: GRIB forecast sources.
- `.[download]`: ERA5 downloads.

## Configuration

Environment variables use the `CUMULUS_` prefix (with `__` for nested settings) and override `configs/*.yaml`. They are read from the process environment: set them in your shell (`$env:CUMULUS_…="…"`) or in the Vercel project settings. A `.env` file is **not** loaded. `.env.example` lists the variables for reference. With no variables set, every path defaults to this repo.

| Variable | Default | Purpose |
| --- | --- | --- |
| `CUMULUS_CONFIG_DIR` | `configs` | Runtime YAML config. |
| `CUMULUS_DATA_DIR` | `data` | Data and artifact root. |
| `CUMULUS_CORS_ALLOWED_ORIGINS` | — | Extra browser origins, comma-separated. These are always allowed: `localhost:3000`, `127.0.0.1:3000`, `https://cumulus-gh.vercel.app` and that project's Vercel preview URLs. |
| `CUMULUS_DEFAULT_STATION_PATH` | `data/raw/stations/Rainfall_data.xlsx` | Station workbook, used only by `POST /train`. |
| `CUMULUS_SUBSEASONAL__AZURE_SAS_URL` | — | Container SAS URL (Read + List) for the 46-day ingest. Never commit it. |
| `CUMULUS_ADMIN_API_KEY` | — | Key for admin endpoints, sent as the `X-API-Key` header. When unset, those endpoints return 404. |
| `CUMULUS_ALLOW_UNAUTHENTICATED_ADMIN` | `false` | Opens the admin endpoints without a key. For local development only. |
| `CUMULUS_ENABLE_LEGACY_ENDPOINTS` | `false` | Turns the retired random-forest/ERA5 endpoints back on. Their inputs are not deployed. |
| `CUMULUS_FORECAST_PRODUCTS__GENERATE_ON_READ` | `true` (`false` on Vercel) | Lets GET requests rebuild missing seasonal artifacts from local sources. |

## API

Interactive docs are at `/docs`.

| Area | Endpoints |
| --- | --- |
| Health | `GET /health` (cheap liveness check); `GET /health/details` (admin: data sources and server paths) |
| 46-day outlook | `GET /subseasonal/runs`, `/layer`, `/tiles/{z}/{x}/{y}.png`, `/area-values`, `/sample`, `/area` |
| Seasonal products | `GET /forecast/products/options`; `GET /forecast/{probability,deterministic}/{active,sample,preview.png,tiles/…}`; `POST /forecast/products/refresh` (admin) |
| Farmer advice | `POST /farmer-advisory` (rule-based, stateless) |
| Legacy, off by default | `POST /predict`, `/advisory`, `/advisory/legacy`, `/forecast` (admin), `/train` (admin); `GET /forecast/raster/*`; `/nationwide/*` and `/seasonal-map/*` (their `generate`/`refresh` are admin) |

"Admin" means the request needs `X-API-Key: $CUMULUS_ADMIN_API_KEY`. The legacy endpoints return 404 unless `CUMULUS_ENABLE_LEGACY_ENDPOINTS=true`.

**46-day layers:**

| Layer | Periods |
| --- | --- |
| `rainfall`, `rainy_days`, `wet_spell_days`, `dry_spell_days` | daily, weekly, total |
| `onset` | daily (status by day), total (onset date) |

Area means are area-weighted, using district polygons rasterised at 0.01°. Tiles are cached in memory and sent with immutable `Cache-Control` when `run_id` is given. Responses of 1 KB or more are gzip-compressed.

Definitions are in `configs/base.yaml` under `subseasonal:`:
- **Wet day:** at least 1 mm of rain.
- **Dry spell:** 5 or more days in a row below 1 mm.
- **Wet spell:** 3 or more wet days in a row.
- **Onset:** at least 20 mm within 3 days, with no dry spell longer than 10 days in the next 30.

## 46-day data (IFS-UNet ingest)

Upstream delivers one Africa-wide NetCDF4 file per lead day (`Unet/YYYY-MM-DD/…`, about 53 MB per run). The API never reads these files. Instead, an offline ingest:
1. validates the run's init time, grid and lead days (at least 7, in a row; with `--require-complete`, all 46);
2. clips small negative values;
3. writes a compact Ghana artifact (NetCDF3, about 0.45 MB) to `data/artifacts/subseasonal/ifs_unet/<run_id>/`;
4. points `active.json` at the newest run, and keeps the newest 10 runs.

If a run was already ingested from the same lead files, the ingest does nothing: no download, and no files change. `--force` rebuilds it anyway.

```powershell
python -m pip install -e ".[ingest]"
python -m cumulus.subseasonal.ingest --source local --path D:\data\Unet --latest
python -m cumulus.subseasonal.ingest --source azure --latest --require-complete     # needs CUMULUS_SUBSEASONAL__AZURE_SAS_URL
python -m cumulus.subseasonal.ingest --model aurora --source azure --latest            # another model from subseasonal.models
```

Each model in `subseasonal.models` (`configs/base.yaml`) keeps its runs under `data/artifacts/subseasonal/<model>/`. The first real run of a model deletes any synthetic demo run kept for it (manifest `synthetic: true`).

The **Ingest 46-day runs** GitHub workflow runs at 06:30, 12:30 and 18:30 UTC with `--latest --require-complete`, for every model in turn.
- Each model needs its own repository secret, a container SAS URL with Read + List: `IFS_UNET_SAS_URL`, `IFS_DIFFUSION_SAS_URL` (can be the same URL as IFS-UNet's if both live in one container) and `AURORA_SAS_URL`. A model without its secret is skipped with a warning.
- If a run is still uploading, it falls back to the newest complete run.
- It commits once for all models, which redeploys the API, only when a new run has landed.
- If a model fails, the others still commit, then it opens or updates an `ingest-failure` issue. An HTTP 401/403 usually means that SAS URL has expired.
- Run it by hand from the Actions tab, optionally for one model, one init date, or with `force`.

A run counts as stale after 3 days.

## Tests

```powershell
python -m pytest
```

## Deployment

The `main` branch deploys to Render (`pip install .`, then `uvicorn main:app`). The root `main.py` adds `src/` to the import path and exposes `cumulus.main:app`. The committed `data/` artifacts are served as they are.

## Project structure

```
main.py              Server entrypoint
configs/             base, model, advisory, seasonal_map and locations YAML
data/                committed artifacts, district GeoJSON, sample forecast, baseline model
src/cumulus/
  main.py            FastAPI app (CORS, gzip, routers)
  settings.py        pydantic-settings configuration
  api/               routes: health, subseasonal, forecast, advisory, farmer_advisory, nationwide, seasonal_map, training
  subseasonal/       IFS-UNet ingest, district masks, spell/onset metrics, legends
  services/          business logic
  advisory/ data/ modeling/ preprocessing/ evaluation/
scripts/             start-backend-local.ps1, local-dev.ps1, batch and refresh tools
tests/
```
