"""Pydantic schemas for the API."""

from __future__ import annotations

from typing import Any
from datetime import datetime, date

from pydantic import BaseModel, Field


class SchemaModel(BaseModel):
    model_config = {"protected_namespaces": ()}


class LocationRequest(SchemaModel):
    location_id: str
    lat: float = Field(alias="latitude")
    lon: float = Field(alias="longitude")

    model_config = {"populate_by_name": True, "protected_namespaces": ()}


class ForecastSourceRequest(SchemaModel):
    name: str | None = None
    path: str | None = None
    engine: str | None = None
    source_run_id: str | None = None
    variables: list[str] = Field(default_factory=lambda: ["tp", "u10", "v10", "t2m"])


class ForecastRequest(SchemaModel):
    locations: list[LocationRequest] = Field(min_length=1, max_length=500)
    forecast_source: ForecastSourceRequest
    horizon_days: int = 14


class PointRequest(SchemaModel):
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    location_id: str | None = None
    forecast_source: str | None = None
    horizon_days: int | None = Field(default=None, ge=1, le=60)


class TrainRequest(SchemaModel):
    merged_dataset_path: str | None = None
    station_path: str | None = None
    forecast_path: str | None = None
    forecast_source: str | None = None


class DailyForecastResponse(SchemaModel):
    date: date
    rainfall_raw_mm: float
    rainfall_corrected_mm: float
    temperature_c: float | None = None
    horizon_day: int | None = None


class SeasonalAdvisoryResponse(SchemaModel):
    onset_date: date | None = None
    cessation_date: date | None = None
    dry_spell_risk: bool
    dry_spell_length_days: int
    cum_rain_7d_mm: float
    cum_rain_14d_mm: float
    seasonal_cum_rain_mm: float
    reason: str


class AgroCharacteristicsResponse(SchemaModel):
    planting_window_signal: str
    dry_spell_risk: bool
    dry_spell_length_days: int
    irrigation_need_signal: str
    irrigation_deficit_mm: float | None = None
    onset_date: date | None = None
    cessation_date: date | None = None
    cum_rain_7d_mm: float
    cum_rain_14d_mm: float
    seasonal_cum_rain_mm: float


class ForecastResultResponse(SchemaModel):
    location_id: str
    lat: float
    lon: float
    spatial_resolution_km: float
    forecast_source: str
    data_origin: str | None = None
    source_run_id: str
    model_version: str
    calibration_version: str
    generated_at: datetime
    daily_forecast: list[DailyForecastResponse]
    agro_characteristics: AgroCharacteristicsResponse
    advisory: SeasonalAdvisoryResponse


class ForecastResponse(SchemaModel):
    model_version: str
    generated_at: datetime
    spatial_resolution_km: float | None = None
    forecast_source: str | None = None
    data_origin: str | None = None
    source_run_id: str | None = None
    calibration_version: str | None = None
    seasonal_refresh: SeasonalMapRefreshResponse | None = None
    results: list[ForecastResultResponse]


class PredictResponse(SchemaModel):
    location_id: str
    latitude: float
    longitude: float
    model_version: str
    calibration_version: str
    generated_at: datetime
    horizon_days: int
    forecast_source: str
    data_origin: str | None = None
    source_run_id: str
    spatial_resolution_km: float
    daily_forecast: list[DailyForecastResponse]
    agro_characteristics: AgroCharacteristicsResponse | None = None


class AdvisorySeriesItem(SchemaModel):
    date: date
    rainfall_mm: float


class LegacyAdvisoryRequest(SchemaModel):
    location_id: str | None = None
    rainfall_series: list[AdvisorySeriesItem]


class FarmerAdvisorySeriesItem(SchemaModel):
    date: date
    rainfall_mm: float
    temperature_c: float


class FarmerAdvisoryRequest(SchemaModel):
    location_id: str
    daily_forecast: list[FarmerAdvisorySeriesItem] = Field(min_length=1)


class FarmerAdvisoryItem(SchemaModel):
    level: str
    headline: str
    recommendation: str
    reason: str
    window_rainfall_mm: float | None = None
    rainfall_deficit_mm: float | None = None
    dry_spell_length_days: int | None = None
    avg_temperature_c: float | None = None
    temperature_band: str | None = None


class FarmerAdvisoryResponse(SchemaModel):
    location_id: str
    planting_recommendation: FarmerAdvisoryItem
    dry_spell_alert: FarmerAdvisoryItem
    irrigation_advice: FarmerAdvisoryItem


class PointAdvisoryResponse(SchemaModel):
    location_id: str
    latitude: float
    longitude: float
    forecast_source: str
    data_origin: str | None = None
    source_run_id: str
    spatial_resolution_km: float
    model_version: str
    calibration_version: str
    generated_at: datetime
    agro_characteristics: AgroCharacteristicsResponse
    planting_recommendation: FarmerAdvisoryItem
    dry_spell_alert: FarmerAdvisoryItem
    irrigation_advice: FarmerAdvisoryItem


class NationwideRunResponse(SchemaModel):
    run_id: str
    generated_at: datetime
    horizon_days: int
    source_run_id: str
    spatial_resolution_km: float
    model_version: str
    calibration_version: str
    model_strategy: str
    forecast_source: str
    data_origin: str | None = None
    location_count: int
    available_location_count: int
    failed_location_count: int
    region_count: int
    district_count: int


class NationwideLocationResponse(SchemaModel):
    location_id: str
    latitude: float
    longitude: float
    region: str | None = None
    district: str | None = None
    agro_ecological_zone: str | None = None
    is_serving_location: bool = True
    forecast_source: str
    data_origin: str | None = None
    source_run_id: str
    spatial_resolution_km: float
    model_version: str
    calibration_version: str
    generated_at: datetime
    horizon_days: int
    daily_forecast: list[DailyForecastResponse]
    agro_characteristics: AgroCharacteristicsResponse
    point_advisory: PointAdvisoryResponse


class NationwideLocationPageResponse(SchemaModel):
    run_id: str
    generated_at: datetime
    page: int
    page_size: int
    total_locations: int
    items: list[NationwideLocationResponse]


class AggregateAdvisoryItem(FarmerAdvisoryItem):
    severity_bucket: str
    available_location_count: int
    alert_count: int = 0
    watch_count: int = 0


class NationwideGeographySummaryResponse(SchemaModel):
    geography_type: str
    geography_name: str
    generated_at: datetime
    forecast_source: str
    data_origin: str | None = None
    source_run_id: str
    spatial_resolution_km: float
    model_version: str
    calibration_version: str
    model_strategy: str
    horizon_days: int
    location_count: int
    coverage_count: int
    daily_forecast: list[DailyForecastResponse]
    planting_recommendation: AggregateAdvisoryItem
    dry_spell_alert: AggregateAdvisoryItem
    irrigation_advice: AggregateAdvisoryItem
    note: str


class SeasonalLegendItemResponse(SchemaModel):
    category_code: str
    label: str
    hint: str
    color: str
    family_label: str
    display_order: int
    reverse_probability_scale: bool


class SeasonalProbabilityCategoryResponse(SchemaModel):
    category_code: str
    label: str
    hint: str
    color: str
    percentage: float


class SeasonalProbabilityMetricResponse(SchemaModel):
    theme: str
    theme_label: str
    category_code: str
    category_label: str
    dominant_category_code: str
    dominant_category_label: str
    dominant_percentage: float
    display_value: str
    unit: str | None = None
    criteria_note: str
    interpretation: str
    color: str
    category_probabilities: list[SeasonalProbabilityCategoryResponse]


class SeasonalDeterministicMetricResponse(SchemaModel):
    theme: str
    theme_label: str
    value: float | None = None
    display_value: str
    unit: str | None = None
    criteria_note: str
    interpretation: str
    legend_label: str
    color: str


class SeasonalProbabilityMapAreaResponse(SchemaModel):
    location_id: str
    geography_type: str
    geography_name: str
    region_name: str
    coverage_count: int = 1
    coverage_note: str
    metric: SeasonalProbabilityMetricResponse


class SeasonalDeterministicMapAreaResponse(SchemaModel):
    location_id: str
    geography_type: str
    geography_name: str
    region_name: str
    coverage_count: int = 1
    coverage_note: str
    metric: SeasonalDeterministicMetricResponse


class SeasonalMapRunResponse(SchemaModel):
    product_id: str
    theme: str
    season_profile: str
    mode: str
    subseason: str | None = None
    mode_label: str
    subseason_label: str | None = None
    generated_at: datetime
    forecast_cycle: str
    forecast_source: str
    forecast_source_label: str
    source_run_id: str
    refresh_interval_seconds: int
    freshness_threshold_hours: int
    district_count: int
    region_count: int


class SeasonalProbabilityMapProductResponse(SeasonalMapRunResponse):
    refresh_status: str
    is_stale: bool
    legend: list[SeasonalLegendItemResponse]
    district_items: list[SeasonalProbabilityMapAreaResponse]
    region_items: list[SeasonalProbabilityMapAreaResponse]


class SeasonalDeterministicMapProductResponse(SeasonalMapRunResponse):
    refresh_status: str
    is_stale: bool
    legend: list[SeasonalLegendItemResponse]
    district_items: list[SeasonalDeterministicMapAreaResponse]
    region_items: list[SeasonalDeterministicMapAreaResponse]


class SeasonalMapRefreshCombinationResponse(SchemaModel):
    theme: str
    season_profile: str
    mode: str
    subseason: str | None = None


class SeasonalMapRefreshSuccessResponse(SeasonalMapRefreshCombinationResponse):
    product_id: str
    generated_at: datetime
    active_pointer_path: str
    legacy_active_pointer_path: str | None = None


class SeasonalMapRefreshFailureResponse(SeasonalMapRefreshCombinationResponse):
    error: str


class SeasonalMapRefreshResponse(SchemaModel):
    forecast_source: str
    forecast_source_label: str
    requested_theme: str | None = None
    requested_season_profile: str | None = None
    requested_mode: str | None = None
    requested_subseason: str | None = None
    attempted_count: int
    succeeded_count: int
    failed_count: int
    attempted: list[SeasonalMapRefreshCombinationResponse]
    succeeded: list[SeasonalMapRefreshSuccessResponse]
    failed: list[SeasonalMapRefreshFailureResponse]


class SeasonalThemeOptionsResponse(SchemaModel):
    modes: list[str]
    subseasons: list[str] = Field(default_factory=list)


class SeasonalProfileOptionsResponse(SchemaModel):
    label: str
    calendar_subseasons: list[str] = Field(default_factory=list)


class SeasonalMapOptionsResponse(SchemaModel):
    themes: dict[str, SeasonalThemeOptionsResponse]
    profiles: dict[str, SeasonalProfileOptionsResponse]


class ForecastRasterLegendStopResponse(SchemaModel):
    offset: float
    color: str


class ForecastRasterBoundsResponse(SchemaModel):
    latitude_min: float
    latitude_max: float
    longitude_min: float
    longitude_max: float


class ForecastRasterGridResponse(SchemaModel):
    latitudes: list[float]
    longitudes: list[float]
    values: list[list[float | None]]


class ForecastRasterMetadataResponse(SchemaModel):
    layer_id: str
    tile_url: str
    variable: str
    variable_label: str
    unit: str
    horizon_day: int
    valid_time: datetime
    generated_at: datetime
    forecast_source: str
    forecast_source_label: str
    source_run_id: str
    data_origin: str | None = None
    lower_bound: float
    upper_bound: float
    available_horizon_days: list[int]
    legend_ticks: list[float]
    color_ramp: list[ForecastRasterLegendStopResponse]
    bounds: ForecastRasterBoundsResponse
    grid: ForecastRasterGridResponse


class ForecastRasterSampleResponse(SchemaModel):
    latitude: float
    longitude: float
    nearest_latitude: float | None = None
    nearest_longitude: float | None = None
    value: float | None = None
    variable: str
    variable_label: str
    unit: str
    horizon_day: int
    valid_time: datetime
    forecast_source: str
    forecast_source_label: str
    source_run_id: str
    data_origin: str | None = None


class ForecastProductBoundsResponse(SchemaModel):
    latitude_min: float
    latitude_max: float
    longitude_min: float
    longitude_max: float


class ForecastProductGridShapeResponse(SchemaModel):
    y: int
    x: int


class ForecastProductGridResolutionResponse(SchemaModel):
    latitude: float | None = None
    longitude: float | None = None


class ForecastProductLegendItemResponse(SchemaModel):
    category_code: str
    label: str
    hint: str
    color: str
    display_order: int


class ForecastProductColorRampStopResponse(SchemaModel):
    offset: float
    color: str


class ForecastProbabilityProductResponse(SchemaModel):
    product_id: str
    theme: str
    theme_label: str
    season_profile: str | None = None
    season_label: str | None = None
    subseason: str | None = None
    subseason_label: str | None = None
    forecast_year: int
    valid_time: datetime
    generated_at: datetime
    forecast_source: str
    forecast_source_label: str
    source_run_id: str
    generation_backend: str
    source_artifact_type: str
    grid_shape: ForecastProductGridShapeResponse
    grid_resolution_degrees: ForecastProductGridResolutionResponse
    is_low_resolution_fallback: bool
    refresh_interval_seconds: int
    freshness_threshold_hours: int
    tile_url: str
    preview_url: str | None = None
    bounds: ForecastProductBoundsResponse
    legend: list[ForecastProductLegendItemResponse]


class ForecastDeterministicProductResponse(SchemaModel):
    product_id: str
    theme: str
    theme_label: str
    season_profile: str | None = None
    season_label: str | None = None
    subseason: str | None = None
    subseason_label: str | None = None
    forecast_year: int
    valid_time: datetime
    generated_at: datetime
    forecast_source: str
    forecast_source_label: str
    source_run_id: str
    generation_backend: str
    source_artifact_type: str
    grid_shape: ForecastProductGridShapeResponse
    grid_resolution_degrees: ForecastProductGridResolutionResponse
    is_low_resolution_fallback: bool
    refresh_interval_seconds: int
    freshness_threshold_hours: int
    tile_url: str
    preview_url: str | None = None
    bounds: ForecastProductBoundsResponse
    unit: str
    lower_bound: float
    upper_bound: float
    legend_ticks: list[float]
    color_ramp: list[ForecastProductColorRampStopResponse]


class ForecastProbabilitySampleCategoryResponse(SchemaModel):
    category_code: str
    label: str
    hint: str
    color: str
    percentage: float


class ForecastProbabilitySampleResponse(SchemaModel):
    theme: str
    theme_label: str
    season_profile: str | None = None
    season_label: str | None = None
    subseason: str | None = None
    subseason_label: str | None = None
    latitude: float
    longitude: float
    nearest_latitude: float
    nearest_longitude: float
    dominant_category_code: str
    dominant_category_label: str
    dominant_percentage: float
    display_value: str
    interpretation: str
    criteria_note: str
    category_probabilities: list[ForecastProbabilitySampleCategoryResponse]
    valid_time: datetime
    forecast_year: int
    forecast_source: str
    forecast_source_label: str
    source_run_id: str
    generation_backend: str


class ForecastDeterministicSampleResponse(SchemaModel):
    theme: str
    theme_label: str
    season_profile: str | None = None
    season_label: str | None = None
    subseason: str | None = None
    subseason_label: str | None = None
    latitude: float
    longitude: float
    nearest_latitude: float
    nearest_longitude: float
    value: float
    display_value: str
    unit: str
    interpretation: str
    criteria_note: str
    valid_time: datetime
    forecast_year: int
    forecast_source: str
    forecast_source_label: str
    source_run_id: str
    generation_backend: str


class ForecastProductRefreshAttemptResponse(SchemaModel):
    theme: str
    view_mode: str


class ForecastProductRefreshSuccessResponse(ForecastProductRefreshAttemptResponse):
    product_id: str
    generated_at: datetime
    manifest_path: str


class ForecastProductRefreshFailureResponse(ForecastProductRefreshAttemptResponse):
    error: str


class ForecastProductRefreshResponse(SchemaModel):
    attempted_count: int
    succeeded_count: int
    failed_count: int
    attempted: list[ForecastProductRefreshAttemptResponse]
    succeeded: list[ForecastProductRefreshSuccessResponse]
    failed: list[ForecastProductRefreshFailureResponse]


class ForecastThemeOptionResponse(SchemaModel):
    theme: str
    label: str
    title: str
    requires_season: bool
    requires_subseason: bool
    enabled: bool
    reason: str | None = None
    seasons: list[str] = Field(default_factory=list)
    subseasons: list[str] = Field(default_factory=list)


class TrainResponse(SchemaModel):
    model_version: str
    metrics: dict[str, Any]
    bias_method: str
    bias_comparison: dict[str, Any] = Field(default_factory=dict)
    evaluation_paths: dict[str, str] = Field(default_factory=dict)


class HealthResponse(SchemaModel):
    status: str
    project_name: str
    default_forecast_source: str | None = None
    active_forecast_source: str | None = None
    active_forecast_path: str | None = None
    active_data_origin: str | None = None
    point_request_data_origin: str | None = None
    source_resolution_error: str | None = None
    station_path: str | None = None
    station_path_exists: bool | None = None
    data_sources: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- sub-seasonal (IFS-UNet)


class SubseasonalThresholds(BaseModel):
    wet_day_mm: float
    dry_spell_min_days: int
    wet_spell_min_days: int
    # The official spell lengths, when the series was asked for others.
    default_dry_spell_days: int | None = None
    default_wet_spell_days: int | None = None
    onset_mm: float | None = None
    onset_window_days: int | None = None
    onset_guard_days: int | None = None
    onset_max_dry_days: int | None = None
    extreme_rain_mm: float | None = None


class SubseasonalSpread(BaseModel):
    """Ensemble spread of a daily or weekly amount (mm): member min, quartiles, max and mean."""

    min: float | None = None
    p10: float | None = None
    p25: float | None = None
    p50: float | None = None
    p75: float | None = None
    p90: float | None = None
    max: float | None = None
    mean: float | None = None


class SubseasonalSpellChance(BaseModel):
    dry: float
    wet: float


class SubseasonalDay(BaseModel):
    day: int
    date: date
    period_start: datetime
    period_end: datetime
    value: float | None = None
    wet: bool | None = None
    spell: str | None = None
    # Ensemble runs only: spread across members, and % of members with a rain day / inside a spell.
    spread: SubseasonalSpread | None = None
    wet_prob: float | None = None
    spell_prob: SubseasonalSpellChance | None = None
    # % of members (0/100 for a single run) with rain at or above the extreme threshold.
    extreme_prob: float | None = None
    # Ensemble only: each member's amount (mm).
    members: list[float | None] | None = None
    # Cell-by-cell chances averaged over the place (as on the map): % reaching each daily amount,
    # % with a 50 mm+ day by this date, and % whose running total has reached each whole-run amount.
    chance: dict[str, float | None] | None = None
    extreme_by_date: float | None = None
    total_by_date: dict[str, float | None] | None = None
    # Elapsed days holding observed rain (IMERG) rather than forecast, and what had been forecast.
    observed: bool = False
    forecast_value: float | None = None
    # % (0/100 for a single run, cell by cell over an area) that a dry / wet spell begins this day,
    # and that one begins within the next ``spell_ahead_days`` days.
    spell_start_prob: SubseasonalSpellChance | None = None
    spell_ahead_prob: SubseasonalSpellChance | None = None


class SubseasonalDayCounts(BaseModel):
    """Ensemble only: the spread across members of each member's day counts in a week."""

    dry_spell: SubseasonalSpread | None = None
    wet_spell: SubseasonalSpread | None = None
    rainy: SubseasonalSpread | None = None


class SubseasonalWeek(BaseModel):
    week: int
    start_day: int
    end_day: int
    start_date: date
    end_date: date
    days: int
    partial: bool
    value: float | None = None
    spread: SubseasonalSpread | None = None
    members: list[float | None] | None = None
    chance: dict[str, float | None] | None = None
    extreme_prob: float | None = None
    # Ensemble only: days in a dry spell / wet spell / with rain, spread across members.
    day_counts: SubseasonalDayCounts | None = None
    # Days of this week that are observed (elapsed) rather than forecast.
    observed_days: int = 0
    # % with a dry / wet spell of the chosen length touching this week.
    spell_chance: SubseasonalSpellChance | None = None


class SubseasonalLayerOption(BaseModel):
    layer: str
    label: str
    description: str
    aggregations: list[str]


class SubseasonalProvenance(BaseModel):
    """Which downscaling model produced a run, parsed from upstream directory names."""

    source_path: str | None = None
    model_dir: str | None = None
    model_type: str | None = None
    checkpoint_dir: str | None = None
    checkpoint: str | None = None
    checkpoint_step: int | None = None
    sampler: str | None = None
    sampler_steps: int | None = None
    guidance_scale: float | None = None
    ensemble_size: int | None = None
    source_attrs: dict[str, str] = Field(default_factory=dict)


class SubseasonalRunResponse(BaseModel):
    run_id: str
    active: bool
    source_id: str
    source_label: str
    model_label: str
    # The S2S source and downscaler names from the model registry (e.g. "Aurora · IMERG head", "UNet").
    family_label: str | None = None
    downscaling_label: str | None = None
    ensemble: str
    members: int = 1
    # True for a made-up demo run (not model output); the viewer labels it "Demo data".
    synthetic: bool = False
    init_time: datetime
    ingested_at: datetime | None = None
    provenance: SubseasonalProvenance = Field(default_factory=SubseasonalProvenance)
    lead_days: int
    expected_lead_days: int
    missing_lead_days: list[int]
    first_day: date
    last_day: date
    age_days: int
    is_stale: bool
    unit: str
    grid_resolution_degrees: float | None = None
    bounds: dict[str, float] | None = None
    thresholds: SubseasonalThresholds
    # The last elapsed day holding observed rain, where from, and a version that changes with it.
    observed_through: date | None = None
    observed_source: str | None = None
    observed_version: str | None = None
    observed_synthetic: bool = False
    # Spell lengths a user may choose, per kind: [shortest, longest] days.
    spell_days_range: dict[str, list[int]] | None = None
    days: list[SubseasonalDay]
    weeks: list[SubseasonalWeek]
    layers: list[SubseasonalLayerOption]
    guidance: str


class SubseasonalModelOption(BaseModel):
    id: str
    label: str
    source_label: str
    description: str | None = None
    # The S2S source and the downscaler this model combines, so the viewer can offer them apart.
    family: str | None = None
    family_label: str | None = None
    downscaling: str | None = None
    downscaling_label: str | None = None
    available: bool
    active_run_id: str | None = None
    init_time: datetime | None = None
    members: int | None = None
    synthetic: bool = False


class SubseasonalModelsResponse(BaseModel):
    default_model: str
    models: list[SubseasonalModelOption]


class SubseasonalRunsResponse(BaseModel):
    active_run_id: str
    runs: list[SubseasonalRunResponse]


class SubseasonalLegendBin(BaseModel):
    min: float
    max: float | None = None
    color: str
    label: str


class SubseasonalLegend(BaseModel):
    key: str
    unit: str
    note: str | None = None
    categorical: bool = False
    bins: list[SubseasonalLegendBin]


class SubseasonalLayerStats(BaseModel):
    mean: float | None = None
    max: float | None = None
    min: float | None = None
    # Onset layer only: % of Ghana with an onset in the window, and % where it is provisional.
    share: float | None = None
    upcoming_share: float | None = None
    provisional_share: float | None = None
    # Season tracker: % started before the run (observed) and % with no season open.
    started_before_share: float | None = None
    observed_share: float | None = None
    out_of_season_share: float | None = None


class SubseasonalLayerResponse(BaseModel):
    run_id: str
    layer: str
    layer_label: str
    aggregation: str
    index: int
    index_count: int
    title: str
    start_day: int
    end_day: int
    start_date: date
    end_date: date
    period_start: datetime
    period_end: datetime
    unit: str
    legend: SubseasonalLegend
    tile_url: str
    bounds: dict[str, float] | None = None
    stats: SubseasonalLayerStats
    description: str
    # Onset only: % of Ghana where the rains have set in by each day (1..lead_days).
    progress: list[float] | None = None
    # How members are combined on the map: "single" run, ensemble "mean", or "probability" (% of members).
    statistic: str = "single"
    members: int = 1
    # Ensemble rainfall: the amount a "chance" map counts members against, and the amounts offered.
    threshold_mm: float | None = None
    chance_thresholds: list[float] = Field(default_factory=list)
    # Ensemble rainfall median / chance: the national value per day or week, for the dock timeline.
    timeline: list[float | None] | None = None
    timeline_unit: str | None = None
    # A daily map of an elapsed day that has been observed shows observed rain, not forecast.
    observed: bool = False
    observed_days: int = 0
    # Spell layers: the spell length shown, and for a week or the run "chance" or "days".
    spell_days: int | None = None
    spell_stat: str | None = None


class SubseasonalAreaValuesResponse(BaseModel):
    run_id: str
    level: str
    layer: str
    aggregation: str
    index: int
    unit: str
    values: dict[str, float | None]


class SubseasonalMetrics(BaseModel):
    total_mm: float | None = None
    rainy_days: int
    dry_spell_days: int
    wet_spell_days: int
    max_day_mm: float | None = None
    max_day: int | None = None
    extreme_days: float | None = None


class SubseasonalSpell(BaseModel):
    kind: str
    start_day: int
    end_day: int
    days: int
    start_date: date
    end_date: date
    open_start: bool
    open_end: bool
    total_mm: float | None = None
    # Ensemble runs only: % of members with a spell overlapping these days.
    probability: float | None = None


class SubseasonalOnset(BaseModel):
    day: int
    date: date
    rain_mm: float | None = None
    longest_dry_after: int | None = None
    guard_days: int
    provisional: bool
    # Ensemble runs only: % of members with an onset inside the forecast (day is their median).
    probability: float | None = None
    # Season tracker: "started" (observed) or "expected" (forecast); a negative day is before the run.
    status: str | None = None
    observed: bool = False


class SubseasonalOnsetSeason(BaseModel):
    """The rainy season a place is in during the run: onset is only searched inside it."""

    zone: str  # "south" or "north" of 8 deg N
    season: str | None = None  # seasonal profile key; None when the run is out of season
    label: str | None = None
    searched_from: date | None = None
    searched_to: date | None = None
    # Season tracker: the season's own dates, the last observed day used, and a false start.
    season_start: date | None = None
    season_end: date | None = None
    observed_until: date | None = None
    observed_source: str | None = None
    false_start: date | None = None


class SubseasonalSeriesResponse(BaseModel):
    kind: str
    name: str
    region: str | None = None
    district: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    nearest_latitude: float | None = None
    nearest_longitude: float | None = None
    inside_ghana: bool
    cell_count: int
    support: str
    run_id: str
    init_time: datetime
    unit: str
    days: list[SubseasonalDay]
    weeks: list[SubseasonalWeek]
    metrics: SubseasonalMetrics
    onset: SubseasonalOnset | None = None
    onset_season: SubseasonalOnsetSeason | None = None
    spells: list[SubseasonalSpell]
    thresholds: SubseasonalThresholds
    guidance: str
    members: int = 1
    # Ensemble only: each member's whole-run total (mm).
    member_totals: list[float | None] | None = None
    # Whole run, cell by cell and averaged over the place: % reaching each whole-run amount.
    total_chance: dict[str, float | None] | None = None
    # Leading days that hold observed rain (IMERG), the last of them, and where it comes from.
    observed_days: int = 0
    observed_through: date | None = None
    observed_source: str | None = None
    # The window of ``spell_ahead_prob``: a spell beginning within this many days of each day.
    spell_ahead_days: int | None = None
    # % with a dry / wet spell of the chosen length anywhere in the run.
    spell_chance_total: SubseasonalSpellChance | None = None
