"""Application settings."""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from cumulus.data.source_manifests import (
    classify_data_origin,
    discover_default_station_path,
    discover_source_config,
    ensure_raw_data_layout,
)
from cumulus.utils.io import ensure_directory, load_yaml


BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = BACKEND_ROOT / "configs"
# The backend was split out of a monorepo that kept ML inputs under ../ml/data. It
# is now self-contained: data and artifacts live inside this repo. Override the
# root with CUMULUS_DATA_DIR.
DEFAULT_DATA_DIR = BACKEND_ROOT / "data"
DEFAULT_SERVERLESS_DATA_DIR = Path(tempfile.gettempdir()) / "cumulus"
DEFAULT_NATIONWIDE_ARTIFACT_DIR = BACKEND_ROOT / "data" / "artifacts" / "nationwide"
DEFAULT_SEASONAL_MAP_ARTIFACT_DIR = BACKEND_ROOT / "data" / "artifacts" / "seasonal_map"
DEFAULT_FORECAST_PRODUCT_ARTIFACT_DIR = BACKEND_ROOT / "data" / "artifacts" / "forecast_products"
DEFAULT_SUBSEASONAL_ARTIFACT_DIR = BACKEND_ROOT / "data" / "artifacts" / "subseasonal"
# Per-run summaries for the partner API, kept forever (run artifacts are pruned).
DEFAULT_SUBSEASONAL_ARCHIVE_DIR = BACKEND_ROOT / "data" / "archive" / "subseasonal"
DEFAULT_OBSERVED_ARTIFACT_DIR = BACKEND_ROOT / "data" / "artifacts" / "observed" / "imerg"
DEFAULT_BACKEND_DISTRICT_GEOJSON_PATH = BACKEND_ROOT / "data" / "ghana_district_polygons_simplified.geojson"
DEFAULT_DISTRICT_GEOJSON_PATH = DEFAULT_BACKEND_DISTRICT_GEOJSON_PATH
DEFAULT_WASS2S_2026_ROOT = Path.home() / "Desktop" / "MEST_projects" / "wass2s" / "Agro_PRESAGG_2026_ic_1"
DEFAULT_FORECAST_PRODUCT_SOURCE_DIR = DEFAULT_WASS2S_2026_ROOT / "forecasts"
DEFAULT_FORECAST_PRODUCT_DAILY_CORRECTED_DIR = DEFAULT_WASS2S_2026_ROOT / "daily_model_data" / "corrected"
DEFAULT_CORS_ALLOWED_ORIGINS = (
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "https://seasonalforecast.netlify.app",
    "https://cumulus-gh.vercel.app",
)
# The frontend's Vercel preview deployments (per-commit and per-branch URLs), limited to its own team scope.
DEFAULT_CORS_ALLOWED_ORIGIN_REGEX = r"https://cumulus-gh-[a-z0-9-]+-0243999631a-5912s-projects\.vercel\.app"


class BiasCorrectionConfig(BaseModel):
    method: str = "quantile_mapping"
    calibration_min_samples: int = 200
    quantile_count: int = 99


class AdvisoryConfig(BaseModel):
    dry_day_threshold_mm: float = 1.0
    dry_spell_days: int = 7
    onset_window_days: int = 3
    onset_threshold_mm: float = 20.0
    onset_guard_days: int = 10
    onset_guard_dry_days: int = 7
    cessation_window_days: int = 14
    cessation_threshold_mm: float = 10.0
    cumulative_windows_days: list[int] = Field(default_factory=lambda: [7, 14])
    farmer: "FarmerAdvisoryConfig" = Field(default_factory=lambda: FarmerAdvisoryConfig())


class FarmerAdvisoryConfig(BaseModel):
    crop_name: str = "maize"
    planting_window_days: int = 3
    planting_rain_threshold_mm: float = 20.0
    planting_guard_days: int = 10
    planting_guard_dry_days: int = 7
    dry_spell_watch_days: int = 5
    dry_spell_warning_days: int = 7
    irrigation_window_days: int = 5
    irrigation_target_rain_mm: float = 15.0
    irrigation_severe_deficit_mm: float = 8.0
    hot_temperature_c: float = 32.0
    high_stress_temperature_c: float = 35.0


class TrainSplitConfig(BaseModel):
    validation_fraction: float = 0.15
    test_fraction: float = 0.15


class GhanaBoundsConfig(BaseModel):
    latitude_min: float = 4.5
    latitude_max: float = 11.5
    longitude_min: float = -3.5
    longitude_max: float = 1.5


class DataPipelineConfig(BaseModel):
    ghana_bounds: GhanaBoundsConfig = Field(default_factory=GhanaBoundsConfig)
    daily_frequency: str = "D"
    station_target_column: str = "rainfall_mm"
    xarray_chunks: dict[str, int] = Field(default_factory=dict)
    target_resolution_km: float = 4.0


class ForecastSourceConfig(BaseModel):
    path: Path | None = None
    engine: str | None = None
    variables: list[str] = Field(default_factory=lambda: ["tp", "u10", "v10", "t2m"])
    variable_aliases: dict[str, str] = Field(default_factory=dict)
    source_run_id: str | None = None
    national_calibration_version: str = "national_backbone_v1"
    regional_calibration_versions: dict[str, str] = Field(default_factory=dict)
    manifest_path: Path | None = None
    data_origin: str | None = None


class NationwideConfig(BaseModel):
    artifact_dir: Path = DEFAULT_NATIONWIDE_ARTIFACT_DIR
    default_page_size: int = 50
    max_page_size: int = 250
    model_strategy: str = "hybrid_global_backbone"
    regionalization_column: str = "agro_ecological_zone"
    known_location_tolerance_degrees: float = 0.15


class SeasonalProfileConfig(BaseModel):
    label: str
    native_zone: str
    onset_search_start_month: int
    onset_search_start_day: int
    # Last day an onset may start (the 46-day map stops looking after it); None = to year end.
    onset_search_end_month: int | None = None
    onset_search_end_day: int | None = None
    onset_reference_month: int
    onset_reference_day: int
    onset_threshold_mm: float = 20.0
    onset_window_days: int = 3
    onset_requires_consecutive_days: bool = False
    onset_guard_window_days: int = 30
    onset_guard_max_dry_spell_days: int = 10
    onset_normal_band_days: int = 10
    cessation_search_start_month: int
    cessation_search_start_day: int
    cessation_reference_month: int
    cessation_reference_day: int
    cessation_soil_water_mm: float = 70.0
    cessation_et_mm_per_day: float = 4.0
    cessation_normal_band_days: int = 10
    rainfall_normal_mm: float
    rainy_days_normal: float
    calendar_subseasons: list[str] = Field(default_factory=list)
    calendar_rainfall_normals_mm: dict[str, float] = Field(default_factory=dict)
    calendar_rainy_days_normals: dict[str, float] = Field(default_factory=dict)
    rainfall_band_pct: float = 15.0
    rainy_days_band: float = 4.0
    early_dry_spell_moderate_days: int = 5
    early_dry_spell_high_days: int = 8
    late_dry_spell_moderate_days: int = 6
    late_dry_spell_high_days: int = 9
    rainfall_factor: float = 1.0
    rainy_days_factor: float = 1.0


class SeasonalMapConfig(BaseModel):
    artifact_dir: Path = DEFAULT_SEASONAL_MAP_ARTIFACT_DIR
    district_geojson_path: Path = DEFAULT_DISTRICT_GEOJSON_PATH
    refresh_interval_minutes: int = 30
    freshness_threshold_hours: int = 18
    rainy_day_threshold_mm: float = 1.0
    dry_day_threshold_mm: float = 1.0
    northern_latitude_threshold: float = 8.0
    profiles: dict[str, SeasonalProfileConfig] = Field(default_factory=dict)


class ForecastProductSourceConfig(BaseModel):
    theme: str
    deterministic_path: Path | None = None
    probability_path: Path | None = None
    preview_path: Path | None = None
    forecast_year: int
    title: str


class ForecastProductPairSourceConfig(BaseModel):
    deterministic_path: Path
    probability_path: Path
    forecast_year: int = 2026
    title: str | None = None


class ForecastProductConfig(BaseModel):
    artifact_dir: Path = DEFAULT_FORECAST_PRODUCT_ARTIFACT_DIR
    refresh_interval_seconds: int = 1800
    freshness_threshold_hours: int = 18
    source_label: str = "Cumulus Bridge Product"
    generation_backend: str = "bridge_generated"
    # Whether GET requests may (re)build a missing or stale artifact from local sources. Off on
    # serverless runtimes, whose filesystem is read-only; POST /forecast/products/refresh always can.
    generate_on_read: bool = True
    daily_corrected_dir: Path = DEFAULT_FORECAST_PRODUCT_DAILY_CORRECTED_DIR
    daily_forecast_glob: str = "forecast_*_PRCP_*Ic.nc"
    derived_min_member_count: int = 2
    derived_min_coverage_fraction: float = 0.85
    require_standard_grid_coverage: bool = True
    standard_grid_min_y: int = 10
    standard_grid_min_x: int = 10
    standard_grid_coverage_tolerance_degrees: float = 0.35
    final_product_dirs: list[Path] = Field(
        default_factory=lambda: [
            Path("E:/"),
            Path("E:/obj_files"),
            DEFAULT_FORECAST_PRODUCT_SOURCE_DIR,
        ]
    )
    final_product_sources: dict[str, dict[str, ForecastProductPairSourceConfig]] = Field(
        default_factory=lambda: {
            "rainfall_amount": {
                "MAM": ForecastProductPairSourceConfig(
                    deterministic_path=Path("E:/Forecast_Det_PRCPMarAprMay_2026.nc"),
                    probability_path=Path("E:/Forecast_Prob_PRCPMarAprMay_2026.nc"),
                    forecast_year=2026,
                    title="Seasonal Rainfall Total",
                ),
                "AMJ": ForecastProductPairSourceConfig(
                    deterministic_path=Path("E:/obj_files/Forecast_Det_PRCPAprMayJun_2026.nc"),
                    probability_path=Path("E:/obj_files/Forecast_Prob_PRCPAprMayJun_2026.nc"),
                    forecast_year=2026,
                    title="Seasonal Rainfall Total",
                ),
                "MJJ": ForecastProductPairSourceConfig(
                    deterministic_path=Path("E:/obj_files/Forecast_Det_PRCPMayJunJul_2026.nc"),
                    probability_path=Path("E:/obj_files/Forecast_Prob_PRCPMayJunJul_2026.nc"),
                    forecast_year=2026,
                    title="Seasonal Rainfall Total",
                ),
                "JJA": ForecastProductPairSourceConfig(
                    deterministic_path=Path("E:/obj_files/Forecast_Det_PRCPJunJulAug_2026.nc"),
                    probability_path=Path("E:/obj_files/Forecast_Prob_PRCPJunJulAug_2026.nc"),
                    forecast_year=2026,
                    title="Seasonal Rainfall Total",
                ),
                "JAS": ForecastProductPairSourceConfig(
                    deterministic_path=Path("E:/obj_files/Forecast_Det_PRCPJulAugSep_2026.nc"),
                    probability_path=Path("E:/obj_files/Forecast_Prob_PRCPJulAugSep_2026.nc"),
                    forecast_year=2026,
                    title="Seasonal Rainfall Total",
                ),
                "SON": ForecastProductPairSourceConfig(
                    deterministic_path=Path("E:/obj_files/Forecast_Det_PRCPSepOctNov_2026.nc"),
                    probability_path=Path("E:/obj_files/Forecast_Prob_PRCPSepOctNov_2026.nc"),
                    forecast_year=2026,
                    title="Seasonal Rainfall Total",
                ),
            }
        }
    )
    rainfall_total_sources: dict[str, ForecastProductPairSourceConfig] = Field(
        default_factory=lambda: {
            "MAM": ForecastProductPairSourceConfig(
                deterministic_path=Path("E:/Forecast_Det_PRCPMarAprMay_2026.nc"),
                probability_path=Path("E:/Forecast_Prob_PRCPMarAprMay_2026.nc"),
                forecast_year=2026,
                title="Seasonal Rainfall Total",
            ),
            "MJJ": ForecastProductPairSourceConfig(
                deterministic_path=Path("E:/obj_files/Forecast_Det_PRCPMayJunJul_2026.nc"),
                probability_path=Path("E:/obj_files/Forecast_Prob_PRCPMayJunJul_2026.nc"),
                forecast_year=2026,
                title="Seasonal Rainfall Total",
            ),
            "JAS": ForecastProductPairSourceConfig(
                deterministic_path=Path("E:/obj_files/Forecast_Det_PRCPJulAugSep_2026.nc"),
                probability_path=Path("E:/obj_files/Forecast_Prob_PRCPJulAugSep_2026.nc"),
                forecast_year=2026,
                title="Seasonal Rainfall Total",
            ),
        }
    )
    products: dict[str, ForecastProductSourceConfig] = Field(
        default_factory=lambda: {
            "onset": ForecastProductSourceConfig(
                theme="onset",
                deterministic_path=DEFAULT_FORECAST_PRODUCT_SOURCE_DIR / "Forecast_Det_PRCPOnset_2025.nc",
                probability_path=DEFAULT_FORECAST_PRODUCT_SOURCE_DIR / "Forecast_Prob_PRCPOnset_2025.nc",
                preview_path=DEFAULT_FORECAST_PRODUCT_SOURCE_DIR / "Consolidated Forecast Onset-2025.png",
                forecast_year=2025,
                title="Onset Date",
            ),
            "early_dry_spell": ForecastProductSourceConfig(
                theme="early_dry_spell",
                deterministic_path=DEFAULT_FORECAST_PRODUCT_SOURCE_DIR / "Forecast_Det_PRCPdryspellonset_2025.nc",
                probability_path=DEFAULT_FORECAST_PRODUCT_SOURCE_DIR / "Forecast_Prob_PRCPdryspellonset_2025.nc",
                preview_path=DEFAULT_FORECAST_PRODUCT_SOURCE_DIR / "Consolidated Forecast dryspellonset-2025.png",
                forecast_year=2025,
                title="Early-Season Dry Spell",
            ),
            "cessation": ForecastProductSourceConfig(
                theme="cessation",
                forecast_year=2026,
                title="Cessation Date",
            ),
            "late_dry_spell": ForecastProductSourceConfig(
                theme="late_dry_spell",
                forecast_year=2026,
                title="Late-Season Dry Spell",
            ),
            "rainfall_amount": ForecastProductSourceConfig(
                theme="rainfall_amount",
                forecast_year=2026,
                title="Seasonal Rainfall Total",
            ),
            "rainy_days": ForecastProductSourceConfig(
                theme="rainy_days",
                forecast_year=2026,
                title="Number of Rainy Days",
            ),
        }
    )


class SubseasonalBoundsConfig(BaseModel):
    """Ghana plus a 0.5 degree buffer, so tiles and bilinear sampling stay valid at the border."""

    latitude_min: float = 4.0
    latitude_max: float = 12.0
    longitude_min: float = -4.0
    longitude_max: float = 2.0


class LiveModelConfig(BaseModel):
    """Where one model sits in upstream's live layout (``subseasonal.live_root``)::

        <live_root><src>/<live_region>/YYYY-MM-DD/<model_dir>/[<ckpt_prefix>*/]<variable>/precip_24h/data/
    """

    src: str
    model_dir: str
    variable: str
    # Checkpoint folder prefix (e.g. "ckpt-diffusion-717-"); leave out for models without one (bilinear).
    ckpt_prefix: str | None = None


class SubseasonalModelConfig(BaseModel):
    """One forecast model the viewer can show; its runs live under ``<artifact_dir>/<model id>/``.

    A model is one sub-seasonal (S2S) source run through one downscaler, e.g. Aurora (IMERG head)
    downscaled with a UNet. ``family`` and ``downscaling`` let the viewer offer the two choices
    separately, the way upstream thinks of them.
    """

    model_label: str
    source_label: str
    # The S2S source (e.g. "aurora_imerg") and its display name.
    family: str | None = None
    family_label: str | None = None
    # The downscaler ("unet", "diffusion", "bilinear") and its display name.
    downscaling: str | None = None
    downscaling_label: str | None = None
    azure_prefix: str | None = None
    # Container SAS URL when this model's files live in a different container; else the shared one.
    azure_sas_url: str | None = None
    # Name of the CI secret holding this model's container SAS URL (used by the ingest workflow).
    sas_secret: str | None = None
    local_source_dir: Path | None = None
    # Read from upstream's live layout instead of ``azure_prefix``.
    live: LiveModelConfig | None = None
    # Runs to keep for this model (default: ``subseasonal.retention_runs``); ensembles are big.
    retention_runs: int | None = None
    description: str | None = None
    # Known facts about the downscaling model (checkpoint, sampler...) for runs whose file paths
    # don't encode them; merged under whatever the path itself reveals.
    provenance: dict[str, Any] = Field(default_factory=dict)


class ObservedRainConfig(BaseModel):
    """Observed daily rainfall (IMERG late run) shown on a forecast's elapsed days.

    Upstream preprocesses the half-hourly IMERG late-run files into daily (00-24 UTC) totals on a
    0.25 degree grid in Azure Blob Storage; ingest keeps a rolling Ghana-sized artifact of them.
    """

    enabled: bool = True
    artifact_dir: Path = DEFAULT_OBSERVED_ARTIFACT_DIR
    source_label: str = "IMERG late run (NASA GPM)"
    azure_sas_url: str | None = None
    # Since late 2026 upstream writes rolling 24-hour totals every 6 hours (YYYY-MM-DD-HH.nc, global
    # 0.25 deg, variable "total.accum", each stamp the *end* of its 24 hours); the 00 UTC file of day
    # D+1 is day D's 00-24 UTC total. The old daily folder (0p25/) is gone.
    azure_prefix: str = "imerg-lr/processed/0p25_from_native/data/"
    local_source_dir: Path | None = None
    raw_cache_dir: Path | None = None
    variable_aliases: list[str] = Field(
        default_factory=lambda: ["total.accum", "precipitation", "precip", "precipitation_daily", "precip_24h", "precip_mm", "tp", "pr"]
    )
    # Days kept in the artifact (covers the oldest forecast run kept, plus the spell look-back).
    # A whole rainy season back (from 1 Feb to cessation), so the season tracker can find an onset in
    # observed rain; also covers the oldest forecast run kept and the spell look-back.
    keep_days: int = 330
    # Below this an observed (IMERG) day is dry for the onset rule. IMERG's 0.25 deg cells spread
    # light rain over many days: in 2026 it had 1 mm or more on 40 % of days where GMet's 50 gauges
    # had 25 %; 3.4 mm matches the gauges' 1 mm wet-day frequency and removed an 18-day early bias
    # in major-season onsets (replay of Feb-Nov 2026, gauges vs IMERG at the same spots).
    onset_dry_day_mm: float = 3.4
    # A day counts as observed only when this share of the Ghana window has values.
    min_coverage: float = 0.95
    # Observed days before a run's start, used only to tell whether a spell was already running.
    lookback_days: int = 10


class SubseasonalConfig(BaseModel):
    artifact_dir: Path = DEFAULT_SUBSEASONAL_ARTIFACT_DIR
    archive_dir: Path = DEFAULT_SUBSEASONAL_ARCHIVE_DIR
    # Write each ingested run's per-area summary to archive_dir (off only to speed up tests).
    archive_summaries: bool = True
    source_id: str = "ifs_unet"
    source_label: str = "ECMWF IFS · UNet downscaled"
    model_label: str = "IFS-UNet"
    variable_aliases: list[str] = Field(default_factory=lambda: ["precip_24h", "precip_mm", "tp", "precip", "precipitation"])
    bounds: SubseasonalBoundsConfig = Field(default_factory=SubseasonalBoundsConfig)
    wet_day_threshold_mm: float = 1.0
    dry_spell_min_days: int = 5
    wet_spell_min_days: int = 3
    # Spell lengths a viewer may choose instead ("at least N days in a row"): [shortest, longest].
    dry_spell_days_range: tuple[int, int] = (2, 15)
    wet_spell_days_range: tuple[int, int] = (2, 10)
    # Rainy-season onset: >= 20 mm within 3 days, then no dry spell over 10 days in the next 30.
    onset_threshold_mm: float = 20.0
    onset_window_days: int = 3
    onset_guard_days: int = 30
    onset_guard_max_dry_days: int = 10
    # "Extreme rain" layer: 24-hour rainfall at or above this (flood risk).
    extreme_rain_mm: float = 50.0
    min_lead_days: int = 7
    # A full upstream run; `ingest --require-complete` waits until a run has this many leads.
    expected_lead_days: int = 46
    retention_runs: int = 10
    stale_after_days: int = 3
    raw_cache_dir: Path | None = None
    local_source_dir: Path | None = None
    azure_sas_url: str | None = None
    azure_prefix: str = "Unet/"
    # Upstream's live layout: <live_root><src>/<live_region>/<date>/... (see LiveModelConfig).
    live_root: str = "live_forecasts/downscaled_models/"
    live_region: str = "east_africa-ghana-kenya-senegal-west_africa"
    # The model being ingested or served when it reads the live layout (set by ``for_model``).
    live: LiveModelConfig | None = None
    # Models offered in the viewer's model picker, by id. ``source_id`` is the default model (what
    # the API serves and ingest writes when no model is named); a model without an ingested run is
    # listed as unavailable.
    models: dict[str, SubseasonalModelConfig] = Field(default_factory=dict)
    observed: ObservedRainConfig = Field(default_factory=ObservedRainConfig)
    # The model GMet treats as official for partners and bulletins. GMet sets it in the admin;
    # the backend reads it from ``official_model_url`` (the frontend's public setting) and falls back
    # to ``official_model``, then to ``source_id``.
    official_model: str | None = None
    official_model_url: str | None = None


class StoreConfig(BaseModel):
    """The Vercel Blob store holding ingested forecast artifacts (see cumulus.subseasonal.store).

    Unset ``url`` (the default) keeps everything in the local folders, as in development and tests.
    """

    # Public base URL of the store, e.g. https://<store id>.public.blob.vercel-storage.com
    url: str | None = None
    api_url: str = "https://vercel.com/api/blob"
    # How often the API checks the store for new runs.
    refresh_seconds: int = 60


class ModelParamsConfig(BaseModel):
    n_estimators: int = 300
    max_depth: int | None = 16
    min_samples_leaf: int = 5
    n_jobs: int = 1
    random_state: int = 42


class ModelConfig(BaseModel):
    target_column: str = "rainfall_mm"
    estimator: str = "random_forest"
    params: ModelParamsConfig = Field(default_factory=ModelParamsConfig)


class PartnerConfig(BaseModel):
    """A GMet stakeholder (NADMO, VRA, MoFA, an insurer...) with an optional key for the open /v1 API.

    The API needs no key; a partner's key only names its calls in the logs; a webhook tells it about new runs.
    """

    name: str
    # SHA-256 (hex) of the partner's API key; the key itself is never stored.
    key_sha256: str
    # Where to POST a signed "run.published" event when a new run goes live (optional), and the
    # shared secret it is signed with (see cumulus.announce for how partners check it).
    webhook_url: str | None = None
    webhook_secret: str | None = None
    # A revoked key keeps its record (for the logs) but is refused; calls without a key still work.
    revoked: bool = False


class OpenApiConfig(BaseModel):
    """Limits on the free /v1 API, per minute (0 switches a limit off).

    Counted per server instance, so they stop one caller hammering the API rather than enforcing an
    exact quota; responses the CDN serves from its cache are not counted at all.
    """

    # Callers without a key, counted by IP address.
    rate_limit_per_minute: int = Field(default=120, ge=0)
    # Partners sending their key, counted by partner.
    partner_rate_limit_per_minute: int = Field(default=600, ge=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CUMULUS_",
        env_nested_delimiter="__",
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    config_dir: Path = DEFAULT_CONFIG_DIR
    data_dir: Path = DEFAULT_DATA_DIR
    raw_data_dir: Path = Path("data/raw")
    model_artifact_dir: Path = Path("data/artifacts/models")
    bias_artifact_dir: Path = Path("data/artifacts/bias")
    evaluation_dir: Path = Path("data/artifacts/evaluation")
    project_name: str = "cumulus"
    api_version: str = "0.1.0"
    log_level: str = "INFO"
    time_zone: str = "UTC"
    # Endpoints that change data or run heavy jobs need this key in the X-API-Key header. With no
    # key set they are hidden (404) unless allow_unauthenticated_admin is on (local dev, tests).
    admin_api_key: str | None = None
    allow_unauthenticated_admin: bool = False
    # Partner API keys by partner id, e.g. CUMULUS_PARTNERS='{"nadmo": {"name": "NADMO", "key_sha256": "..."}}'.
    # Issue one with `python -m cumulus.partners new <id> "<name>"`.
    partners: dict[str, PartnerConfig] = Field(default_factory=dict)
    open_api: OpenApiConfig = Field(default_factory=OpenApiConfig)
    # The retired random-forest/ERA5 stack (/predict, /advisory, POST /forecast, /forecast/raster,
    # /train, /nationwide, /seasonal-map). Its inputs are not deployed, so it is off by default.
    enable_legacy_endpoints: bool = False
    # The str arm lets pydantic-settings pass comma-separated env values through to the validator.
    cors_allowed_origins: list[str] | str = Field(default_factory=lambda: list(DEFAULT_CORS_ALLOWED_ORIGINS))
    default_forecast_source: str | None = "era5"
    forecast_sources: dict[str, ForecastSourceConfig] = Field(default_factory=dict)
    era5_forecast_path: Path | None = None
    era5_forecast_engine: str | None = None
    era5_source_run_id: str | None = None
    gfs_forecast_path: Path | None = None
    gfs_forecast_engine: str | None = None
    gfs_source_run_id: str | None = None
    upstream_forecast_path: Path | None = None
    upstream_forecast_engine: str | None = None
    default_station_path: Path | None = None
    default_forecast_variables: list[str] = Field(default_factory=lambda: ["tp", "u10", "v10", "t2m"])
    forecast_horizon_days: int = 14
    max_forecast_horizon_days: int = 16
    data_pipeline: DataPipelineConfig = Field(default_factory=DataPipelineConfig)
    rainfall_variable_aliases: dict[str, str] = Field(default_factory=dict)
    feature_columns: list[str] = Field(default_factory=list)
    bias_correction: BiasCorrectionConfig = Field(default_factory=BiasCorrectionConfig)
    advisory: AdvisoryConfig = Field(default_factory=AdvisoryConfig)
    train: TrainSplitConfig = Field(default_factory=TrainSplitConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    nationwide: NationwideConfig = Field(default_factory=NationwideConfig)
    seasonal_map: SeasonalMapConfig = Field(default_factory=SeasonalMapConfig)
    forecast_products: ForecastProductConfig = Field(default_factory=ForecastProductConfig)
    subseasonal: SubseasonalConfig = Field(default_factory=SubseasonalConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def _normalize_cors_allowed_origins(cls, value: Any) -> list[str] | Any:
        if value is None:
            return list(DEFAULT_CORS_ALLOWED_ORIGINS)
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return list(DEFAULT_CORS_ALLOWED_ORIGINS)
            value = [origin.strip() for origin in stripped.split(",") if origin.strip()]
        if isinstance(value, list):
            return _merge_cors_allowed_origins(value)
        return value

    @classmethod
    def from_sources(cls) -> "Settings":
        base = cls()
        payload: dict[str, Any] = base.model_dump()
        config_dir = base.config_dir
        payload.update(load_yaml(config_dir / "base.yaml"))
        model_yaml = load_yaml(config_dir / "model.yaml")
        if model_yaml:
            payload["model"] = model_yaml.get("model", model_yaml)
        advisory_yaml = load_yaml(config_dir / "advisory.yaml")
        if advisory_yaml:
            payload["advisory"] = advisory_yaml.get("advisory", advisory_yaml)
        seasonal_map_yaml = load_yaml(config_dir / "seasonal_map.yaml")
        if seasonal_map_yaml:
            payload["seasonal_map"] = seasonal_map_yaml.get("seasonal_map", seasonal_map_yaml)
        if "CUMULUS_DEFAULT_FORECAST_SOURCE" in os.environ:
            payload["default_forecast_source"] = os.environ["CUMULUS_DEFAULT_FORECAST_SOURCE"]
        _apply_environment_overrides(payload)
        _apply_serverless_defaults(payload)
        payload["raw_data_dir"] = _resolve_raw_data_dir(payload)
        payload["model_artifact_dir"] = _resolve_artifact_dir(payload, "model_artifact_dir", Path("artifacts/models"))
        payload["bias_artifact_dir"] = _resolve_artifact_dir(payload, "bias_artifact_dir", Path("artifacts/bias"))
        payload["evaluation_dir"] = _resolve_artifact_dir(payload, "evaluation_dir", Path("artifacts/evaluation"))
        payload["default_station_path"] = _resolve_default_station_path(payload)
        payload["forecast_sources"] = _merge_forecast_sources(payload)
        if not payload.get("default_forecast_source") and payload["forecast_sources"]:
            payload["default_forecast_source"] = next(iter(payload["forecast_sources"]))
        settings = cls(**payload)
        ensure_raw_data_layout(settings.raw_data_dir)
        ensure_directory(settings.model_artifact_dir)
        ensure_directory(settings.bias_artifact_dir)
        ensure_directory(settings.evaluation_dir)
        ensure_directory(settings.nationwide.artifact_dir)
        ensure_directory(settings.seasonal_map.artifact_dir)
        ensure_directory(settings.forecast_products.artifact_dir)
        ensure_directory(settings.data_dir / "processed")
        return settings


def _merge_forecast_sources(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    configured_sources = payload.get("forecast_sources") or {}
    for source_id, config in configured_sources.items():
        merged[_normalize_source_id(source_id)] = dict(config)

    raw_data_dir = Path(payload.get("raw_data_dir") or Path(payload.get("data_dir") or "data") / "raw")
    for source_id in ("era5", "gfs"):
        discovered = discover_source_config(raw_data_dir, source_id)
        current = {**discovered, **merged.get(source_id, {})}
        path = payload.get(f"{source_id}_forecast_path")
        if path is not None:
            current["path"] = path
            current["engine"] = payload.get(f"{source_id}_forecast_engine") or current.get("engine")
            current["source_run_id"] = payload.get(f"{source_id}_source_run_id") or current.get("source_run_id")
            current["data_origin"] = classify_data_origin(path)
        merged[source_id] = current

    if not merged and payload.get("upstream_forecast_path") is not None:
        merged["configured"] = {
            "path": payload["upstream_forecast_path"],
            "engine": payload.get("upstream_forecast_engine"),
            "variables": payload.get("default_forecast_variables") or ["tp", "u10", "v10", "t2m"],
            "national_calibration_version": "national_backbone_v1",
            "regional_calibration_versions": {},
            "data_origin": classify_data_origin(payload["upstream_forecast_path"]),
        }
        payload["default_forecast_source"] = payload.get("default_forecast_source") or "configured"

    for source_id, config in merged.items():
        config.setdefault("variables", payload.get("default_forecast_variables") or ["tp", "u10", "v10", "t2m"])
        config.setdefault("variable_aliases", {})
        config.setdefault("national_calibration_version", "national_backbone_v1")
        config.setdefault("regional_calibration_versions", {})
        config.setdefault("source_run_id", f"{source_id}-run")
        config.setdefault("manifest_path", None)
        config["data_origin"] = classify_data_origin(config.get("path")) if config.get("path") else "missing"
    return merged


def _apply_environment_overrides(payload: dict[str, Any]) -> None:
    prefix = "CUMULUS_"
    for env_key, raw_value in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        path = [part.lower() for part in env_key[len(prefix) :].split("__") if part]
        if not path:
            continue
        target = payload
        for part in path[:-1]:
            current = target.get(part)
            if isinstance(current, BaseModel):
                current = current.model_dump()
            if not isinstance(current, dict):
                current = {}
            target[part] = current
            target = current
        target[path[-1]] = _parse_environment_value(raw_value)


def _apply_serverless_defaults(payload: dict[str, Any]) -> None:
    if not _is_serverless_runtime():
        return
    if "CUMULUS_DATA_DIR" not in os.environ:
        payload["data_dir"] = DEFAULT_SERVERLESS_DATA_DIR / "data"
    seasonal_map = _as_mutable_mapping(payload, "seasonal_map")
    if "CUMULUS_SEASONAL_MAP__DISTRICT_GEOJSON_PATH" not in os.environ:
        seasonal_map["district_geojson_path"] = DEFAULT_BACKEND_DISTRICT_GEOJSON_PATH
    if "CUMULUS_FORECAST_PRODUCTS__GENERATE_ON_READ" not in os.environ:
        _as_mutable_mapping(payload, "forecast_products")["generate_on_read"] = False


def _as_mutable_mapping(payload: dict[str, Any], key: str) -> dict[str, Any]:
    current = payload.get(key)
    if isinstance(current, BaseModel):
        current = current.model_dump()
    if not isinstance(current, dict):
        current = {}
    payload[key] = current
    return current


def _is_serverless_runtime() -> bool:
    return os.environ.get("VERCEL") == "1" or bool(os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))


def _parse_environment_value(value: str) -> Any:
    try:
        return json.loads(value)
    except Exception:
        return value


def _merge_cors_allowed_origins(origins: list[Any]) -> list[str]:
    merged: list[str] = []
    for origin in [*DEFAULT_CORS_ALLOWED_ORIGINS, *origins]:
        if isinstance(origin, str):
            normalized = origin.strip()
            if normalized and normalized not in merged:
                merged.append(normalized)
    return merged


def _normalize_source_id(source_id: str) -> str:
    return str(source_id).strip().lower().replace(" ", "_")


def _resolve_default_station_path(payload: dict[str, Any]) -> Path | None:
    raw_data_dir = _resolve_raw_data_dir(payload)
    project_root = Path(payload.get("config_dir") or DEFAULT_CONFIG_DIR).parent
    configured_path = payload.get("default_station_path")
    return discover_default_station_path(raw_data_dir, project_root, configured_path)


def _resolve_raw_data_dir(payload: dict[str, Any]) -> Path:
    raw_data_dir = payload.get("raw_data_dir")
    data_dir = Path(payload.get("data_dir") or DEFAULT_DATA_DIR)
    if raw_data_dir in (None, "data/raw", Path("data/raw")):
        return data_dir / "raw"
    return Path(raw_data_dir)


def _resolve_artifact_dir(payload: dict[str, Any], field_name: str, suffix: Path) -> Path:
    artifact_dir = payload.get(field_name)
    default_value = Path("data") / suffix
    if artifact_dir in (None, default_value, Path(str(default_value))):
        return Path(payload.get("data_dir") or DEFAULT_DATA_DIR) / suffix
    return Path(artifact_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_sources()
