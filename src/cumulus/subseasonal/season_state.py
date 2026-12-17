"""Season tracker: has the rainy season started, judged on observed rain since it opened plus the forecast.

A single forecast only sees its own 46 days, so on its own it would "find" an onset again on any
20 mm burst later in a season that started weeks ago. Here each place's current GMet season (see
``onset_seasons``) is searched from the day it opened: observed rain (IMERG) up to the forecast's
first day, then the forecast. The rule is unchanged (``metrics.onset``); only the days searched grow.

Values are encoded so the existing lead-day code keeps working:

* ``>= 1``: lead day of the onset inside the forecast (1 = the forecast's first day);
* ``<= -1``: the onset fell before the forecast, on ``first_day + value`` days (-1 = the day before);
* ``0``: no onset yet in this season (observed or forecast);
* ``OUT_OF_SEASON``: no season of the place's zone is open during the forecast.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from cumulus.subseasonal import legends, metrics
from cumulus.subseasonal.onset_seasons import NORTH, SOUTH, OnsetCalendar, OnsetSeason

OUT_OF_SEASON = legends.OUT_OF_SEASON_VALUE


@dataclass(frozen=True)
class SeasonWindow:
    season: OnsetSeason
    start: date  # first day an onset may start in this occurrence of the season
    end: date  # last day


def _occurrences(season: OnsetSeason, around: date) -> list[SeasonWindow]:
    windows = []
    for year in (around.year - 1, around.year, around.year + 1):
        start = date(year, *season.start)
        end = date(year if season.end >= season.start else year + 1, *season.end)
        windows.append(SeasonWindow(season, start, end))
    return windows


def current_window(calendar: OnsetCalendar, first_day: date, day_count: int, zone: str) -> SeasonWindow | None:
    """The zone's season open on ``first_day``, else the first one opening during the forecast."""
    last_day = first_day + timedelta(days=day_count - 1)
    candidates = [w for season in calendar.seasons if season.zone == zone for w in _occurrences(season, first_day)]
    open_now = [w for w in candidates if w.start <= first_day <= w.end]
    if open_now:
        return open_now[0]
    opening = sorted((w for w in candidates if first_day < w.start <= last_day), key=lambda w: w.start)
    return opening[0] if opening else None


def prefix_days(calendar: OnsetCalendar, first_day: date, day_count: int, keep_days: int) -> int:
    """Days of observed rain needed before the forecast: back to the earliest open season's start."""
    days = 0
    for zone in (SOUTH, NORTH):
        window = current_window(calendar, first_day, day_count, zone)
        if window is not None and window.start < first_day:
            days = max(days, (first_day - window.start).days)
    return min(days, int(keep_days))


@dataclass(frozen=True)
class SeasonMask:
    """Per timeline day (prefix + forecast) and place: may an onset start; and places out of season."""

    allowed: np.ndarray  # (prefix + day_count, *latitude.shape) bool
    out_of_season: np.ndarray  # latitude.shape bool
    windows: dict[str, SeasonWindow | None]


def season_mask(
    calendar: OnsetCalendar, first_day: date, day_count: int, prefix: int, latitude: np.ndarray | float
) -> SeasonMask:
    latitude = np.asarray(latitude, dtype=float)
    timeline = [first_day + timedelta(days=offset) for offset in range(-prefix, day_count)]
    windows = {zone: current_window(calendar, first_day, day_count, zone) for zone in (SOUTH, NORTH)}
    by_zone = {
        zone: np.array([window is not None and window.start <= day <= window.end for day in timeline])
        for zone, window in windows.items()
    }
    north = latitude >= calendar.northern_latitude
    shape = (len(timeline), *([1] * latitude.ndim))
    allowed = np.where(north[None, ...], by_zone[NORTH].reshape(shape), by_zone[SOUTH].reshape(shape))
    out_of_season = np.where(north, windows[NORTH] is None, windows[SOUTH] is None)
    return SeasonMask(allowed=allowed.astype(bool), out_of_season=np.asarray(out_of_season, dtype=bool), windows=windows)


_SEASON_NAMES = {"southern_major": "major season", "southern_minor": "minor season", "northern_single": "rainy season"}


def tracker_note(calendar: OnsetCalendar, first_day: date, day_count: int, observed_until: date | None) -> str:
    """The legend note: each zone's season, searched from when it opened (observed rain, then the forecast)."""
    parts = []
    for zone, name in ((SOUTH, "South"), (NORTH, "North")):
        window = current_window(calendar, first_day, day_count, zone)
        if window is None:
            parts.append(f"{name}: out of season")
            continue
        season = _SEASON_NAMES.get(window.season.key, "rainy season")
        parts.append(f"{name}: {season} from {window.start.day} {window.start:%b}")
    if observed_until is not None:
        parts.append(f"observed rain to {observed_until.day} {observed_until:%b}, then the forecast")
    return " · ".join(parts)


def with_prefix(values: np.ndarray, prefix: np.ndarray | None) -> np.ndarray:
    """Observed rain before the forecast, then the forecast, along axis 0.

    ``values`` may carry a member axis (axis 1) that ``prefix`` lacks; the observations are the
    same in every member.
    """
    values = np.asarray(values, dtype=float)
    if prefix is None or prefix.shape[0] == 0:
        return values
    prefix = np.asarray(prefix, dtype=float)
    if prefix.ndim == values.ndim - 1:
        prefix = np.broadcast_to(prefix[:, None], (prefix.shape[0], *values.shape[1:]))
    return np.concatenate([prefix, values], axis=0)


def encode(timeline_day: np.ndarray, prefix: int, out_of_season: np.ndarray) -> np.ndarray:
    """Timeline days (1-based over prefix + forecast, 0 = none) to the module's encoding."""
    day = np.asarray(timeline_day, dtype=float)
    lead = day - prefix
    encoded = np.where(day > 0, np.where(lead >= 1, lead, lead - 1), 0.0)
    encoded = np.where(np.isnan(day), np.nan, encoded)
    return np.where(out_of_season & ~np.isnan(day), OUT_OF_SEASON, encoded)


def onset_date(first_day: date, value: float) -> date | None:
    """Calendar date of an encoded onset value; None when there is none."""
    if not np.isfinite(value) or value == 0 or value == OUT_OF_SEASON:
        return None
    value = int(value)
    return first_day + timedelta(days=value - 1 if value >= 1 else value)


def search(
    values: np.ndarray,
    prefix: np.ndarray | None,
    mask: SeasonMask,
    *,
    threshold_mm: float,
    window_days: int,
    guard_days: int,
    guard_max_dry_days: float,
    dry_threshold_mm: float,
    observed_dry_threshold_mm: float | None = None,
    observed_in_run: int = 0,
) -> metrics.Onset:
    """The onset rule over observed-then-forecast rain; ``day`` is in timeline days (not encoded).

    Observed days (the prefix and the run's first ``observed_in_run`` days) are dry below
    ``observed_dry_threshold_mm`` when given (satellite rain calibrated to gauges), forecast days
    below ``dry_threshold_mm``.

    ``mask.allowed`` must broadcast against the timeline values: (timeline, *places) with a member
    axis added by the caller where ``values`` has one.
    """
    combined = with_prefix(values, prefix)
    allowed = mask.allowed
    if allowed.ndim < combined.ndim and combined.ndim >= 2 and allowed.ndim == combined.ndim - 1:
        allowed = allowed[:, None]
    dry: float | np.ndarray = dry_threshold_mm
    if observed_dry_threshold_mm is not None:
        observed_days = (0 if prefix is None else int(prefix.shape[0])) + int(observed_in_run)
        if observed_days:
            dry = np.full(combined.shape[0], float(dry_threshold_mm))
            dry[:observed_days] = float(observed_dry_threshold_mm)
    return metrics.onset(
        combined,
        threshold_mm=threshold_mm,
        window_days=window_days,
        guard_days=guard_days,
        guard_max_dry_days=guard_max_dry_days,
        dry_threshold_mm=dry,
        allowed=allowed,
    )


def false_start(
    observed: np.ndarray | None,
    allowed: np.ndarray,
    *,
    threshold_mm: float,
    window_days: int,
    guard_days: int,
    guard_max_dry_days: float,
    dry_threshold_mm: float,
) -> int | None:
    """Index (0-based, in ``observed``) of the latest observed burst that a long dry spell then broke.

    For one place's series: a day that passed the rain test, inside its season, whose following
    ``guard_days`` are all observed and hold a dry spell longer than ``guard_max_dry_days``.
    """
    if observed is None or observed.size == 0:
        return None
    observed = np.asarray(observed, dtype=float)
    rain = np.nan_to_num(observed, nan=0.0)
    dry = metrics.dry_mask(observed, dry_threshold_mm)
    latest = None
    for start in range(0, observed.size - guard_days + 1):
        if not allowed[start] or dry[start] or not np.isfinite(observed[start]):
            continue
        if rain[start : start + window_days].sum() < threshold_mm:
            continue
        guard = observed[start : start + guard_days]
        if not np.isfinite(guard).all():
            continue
        if metrics.run_lengths(dry[start : start + guard_days]).max() > guard_max_dry_days:
            latest = start
    return latest
