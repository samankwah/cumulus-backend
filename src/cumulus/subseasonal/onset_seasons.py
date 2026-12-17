"""GMet's rainy-season onset calendar, applied to the 46-day forecast.

The rule per season comes from the seasonal profiles in ``configs/seasonal_map.yaml``, so the 46-day
map and the seasonal forecast share one definition:

* South of 8 deg N, major season: from 1 Feb (until the minor season starts).
* South of 8 deg N, minor season: from 15 Aug to 7 Oct (no onset as the rains end).
* North of 8 deg N: from 15 Mar to 30 Jun.

In each: at least 20 mm within 3 days, and no dry spell longer than 10 days in the 30 days from
then. A forecast day outside every season of a place's zone cannot start an onset there.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from cumulus.settings import Settings

NORTH = "north"
SOUTH = "south"


@dataclass(frozen=True)
class OnsetSeason:
    key: str
    label: str
    zone: str  # NORTH or SOUTH
    start: tuple[int, int]  # (month, day), first day an onset may start
    end: tuple[int, int]  # (month, day), last day an onset may start; may wrap past 31 Dec
    threshold_mm: float
    window_days: int
    guard_days: int
    guard_max_dry_days: int

    def contains(self, day: date) -> bool:
        key = (day.month, day.day)
        if self.start <= self.end:
            return self.start <= key <= self.end
        return key >= self.start or key <= self.end


@dataclass(frozen=True)
class OnsetCalendar:
    seasons: tuple[OnsetSeason, ...]
    northern_latitude: float

    @property
    def window_days(self) -> int:
        return self.seasons[0].window_days

    @property
    def guard_days(self) -> int:
        return self.seasons[0].guard_days

    def season_on(self, day: date, zone: str) -> OnsetSeason | None:
        return next((season for season in self.seasons if season.zone == zone and season.contains(day)), None)

    def zone_of(self, latitude: float) -> str:
        return NORTH if latitude >= self.northern_latitude else SOUTH


def calendar_from_settings(settings: Settings) -> OnsetCalendar:
    """The seasons as a hashable value (it keys the prepared-run cache)."""
    config = settings.seasonal_map
    seasons = []
    for key, profile in config.profiles.items():
        end = (
            (profile.onset_search_end_month, profile.onset_search_end_day)
            if profile.onset_search_end_month and profile.onset_search_end_day
            else (12, 31)
        )
        seasons.append(
            OnsetSeason(
                key=key,
                label=profile.label,
                zone=NORTH if profile.native_zone == NORTH else SOUTH,
                start=(profile.onset_search_start_month, profile.onset_search_start_day),
                end=end,
                threshold_mm=float(profile.onset_threshold_mm),
                window_days=int(profile.onset_window_days),
                guard_days=int(profile.onset_guard_window_days),
                guard_max_dry_days=int(profile.onset_guard_max_dry_spell_days),
            )
        )
    if not seasons:
        raise ValueError("No seasonal profiles configured: the onset rule needs seasonal_map.profiles.")
    # The search slides one window over the run and checks one guard length, so these two are shared.
    if len({(season.window_days, season.guard_days) for season in seasons}) > 1:
        raise ValueError("All onset seasons must share onset_window_days and onset_guard_window_days.")
    return OnsetCalendar(seasons=tuple(seasons), northern_latitude=float(config.northern_latitude_threshold))


@dataclass(frozen=True)
class OnsetRules:
    """Per forecast day and place: whether an onset may start, and the season's thresholds.

    Arrays are shaped ``(day, *place_shape)``; ``threshold_mm`` and ``guard_max_dry_days`` are NaN
    where no season is open.
    """

    allowed: np.ndarray
    threshold_mm: np.ndarray
    guard_max_dry_days: np.ndarray


def rules_for(calendar: OnsetCalendar, init_date: date, day_count: int, latitude: np.ndarray | float) -> OnsetRules:
    """The onset rules for each lead day (1 = ``init_date``) at places of the given latitude(s)."""
    latitude = np.asarray(latitude, dtype=float)
    # Each zone's rules by lead day, then each place takes its zone's.
    zone_rules = {}
    for zone in (NORTH, SOUTH):
        seasons = [calendar.season_on(init_date + timedelta(days=lead), zone) for lead in range(day_count)]
        zone_rules[zone] = (
            np.array([season is not None for season in seasons]),
            np.array([season.threshold_mm if season else np.nan for season in seasons]),
            np.array([season.guard_max_dry_days if season else np.nan for season in seasons], dtype=float),
        )
    north = (latitude >= calendar.northern_latitude)[None, ...]
    by_day = (day_count, *([1] * latitude.ndim))
    allowed, threshold, max_dry = (
        np.where(north, n.reshape(by_day), s.reshape(by_day)) for n, s in zip(zone_rules[NORTH], zone_rules[SOUTH])
    )
    return OnsetRules(allowed=allowed.astype(bool), threshold_mm=threshold, guard_max_dry_days=max_dry)


def searched_span(calendar: OnsetCalendar, init_date: date, day_count: int, zone: str) -> tuple[date, date] | None:
    """First and last forecast day an onset could start in ``zone``; None if the run is out of season."""
    days = [init_date + timedelta(days=lead) for lead in range(day_count)]
    open_days = [day for day in days if calendar.season_on(day, zone) is not None]
    return (open_days[0], open_days[-1]) if open_days else None


def _short(day: date) -> str:
    return f"{day.day} {day:%b}"


def search_note(calendar: OnsetCalendar, init_date: date, day_count: int) -> str:
    """Where and when this run looks for onset, e.g. "South: searched 16 Nov–15 Dec · North: not in season"."""
    parts = []
    for zone, name in ((SOUTH, "South"), (NORTH, "North")):
        span = searched_span(calendar, init_date, day_count, zone)
        if span is None:
            parts.append(f"{name}: not in an onset season")
        else:
            first, last = span
            parts.append(f"{name}: searched {_short(first)}–{_short(last)}")
    return " · ".join(parts)


def season_summary(calendar: OnsetCalendar) -> str:
    """The calendar in words, for the layer description."""
    by_zone: dict[str, list[str]] = {SOUTH: [], NORTH: []}
    for season in calendar.seasons:
        name = "major season " if "major" in season.key else "minor season " if "minor" in season.key else ""
        by_zone[season.zone].append(f"{name}{_short(date(2001, *season.start))}–{_short(date(2001, *season.end))}")
    return (
        f"South of {calendar.northern_latitude:g}°N: {', '.join(by_zone[SOUTH])}. "
        f"North: {', '.join(by_zone[NORTH])}."
    )
