"""Curvature of a racing line recorded over several laps.

Look-ahead telemetry follows Formula RL (Table 1) and Assetto Corsa Gym.
https://arxiv.org/abs/2104.11106
https://arxiv.org/abs/2407.16680

Curvature estimation adapted from https://github.com/dergestaler/estimate_curvatures
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np

MIN_LAP_SAMPLES = 50


class RacingLineCurvatureMap:
    """Signed curvature along one lap of a racing line.

    Use ``from_csv()`` to build the map from recorded laps, or pass arrays
    of samples directly. Each distance ``s[i]`` in metres from the start line
    corresponds to a position ``(x[i], y[i])`` in metres and a signed
    ``curvature[i]`` in inverse metres.

    ``lookahead()`` linearly interpolates between samples and wraps at
    ``track_length`` metres. For example, looking 25 m ahead from 10 m
    before the finish line gives the curvature 15 m into the next lap.
    """

    def __init__(
        self,
        s: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        curvature: np.ndarray,
        track_length: float,
    ) -> None:
        """Sort and extend the interpolation samples once for repeated lookups."""
        self.s = s
        self.x = x
        self.y = y
        self.curvature = curvature
        self.track_length = track_length

        # np.interp(period=...) sorts the whole lap on every step. Prepare the
        # periodic endpoints once, including the short last interval of a lap.
        wrapped_s = np.asarray(s, dtype=np.float64) % track_length
        order = np.argsort(wrapped_s)
        self._interp_s = _wrap_distances(wrapped_s[order], track_length)
        values = np.asarray(curvature, dtype=np.float64)[order]
        self._interp_curvature = np.pad(values, 1, mode="wrap")

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        *,
        x_col: str = "x",
        y_col: str = "y",
        dist_col: str = "distFromStart",
        spacing: float = 1.0,
        smoothing_window: int = 21,
        max_step_xy: float = 25.0,
        min_lap_coverage: float = 0.90,
        outlier_sigma: float = 3.5,
        max_abs_curvature: float = 0.5,
    ) -> RacingLineCurvatureMap:
        """Build the map from a CSV with one row per time step of a driven line.

        Discard incomplete laps and laps with position jumps. Resample the
        others every ``spacing`` metres and compute curvature along the smoothed
        median line.
        """
        if spacing <= 0:
            raise ValueError("spacing must be positive.")
        x, y, dist = _read_samples(csv_path, (x_col, y_col, dist_col))
        laps = _split_laps(dist)
        if not laps:
            raise ValueError(f"No usable laps found in {csv_path}")

        track_length = float(np.median([dist[lap].max() for lap in laps]))
        if track_length <= 1.0:
            raise ValueError(f"Invalid track length {track_length} in {csv_path}")

        s = np.arange(0.0, track_length, spacing)
        resampled = []
        for lap in laps:
            points = _resample_lap(dist[lap], x[lap], y[lap], s, track_length, min_lap_coverage, max_step_xy)
            if points is not None:
                resampled.append(points)
        if len(resampled) < 2:
            raise ValueError(f"Only {len(resampled)} usable laps found in {csv_path}")

        xs, ys = np.stack(resampled, axis=1)
        x_line, y_line = _robust_median_line(xs, ys, outlier_sigma)

        x_line = _circular_moving_average(x_line, smoothing_window)
        y_line = _circular_moving_average(y_line, smoothing_window)

        curvature = _curvature(x_line, y_line, spacing)
        curvature[~np.isfinite(curvature)] = 0.0
        np.clip(curvature, -max_abs_curvature, max_abs_curvature, out=curvature)

        return cls(
            s=s.astype(np.float32),
            x=x_line.astype(np.float32),
            y=y_line.astype(np.float32),
            curvature=curvature.astype(np.float32),
            track_length=track_length,
        )

    def lookahead(self, dist_from_start: float, distances: float | Sequence[float] | np.ndarray) -> np.ndarray:
        """Curvature at the given distances ahead of ``dist_from_start``."""
        query = (dist_from_start + np.asarray(distances, dtype=np.float64)) % self.track_length
        return np.interp(query, self._interp_s, self._interp_curvature).astype(np.float32)


def _read_samples(path: str | Path, columns: tuple[str, str, str]) -> np.ndarray:
    """Read the three numeric channels in the requested order, skipping incomplete samples."""
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file), [])
        indices = [header.index(name) for name in columns]
        options = dict(delimiter=",", usecols=indices, ndmin=2, quotechar='"')
        try:
            samples = np.loadtxt(file, **options)
        except ValueError:
            # Only pay for a Python converter if the recording has empty cells.
            file.seek(0)
            samples = np.loadtxt(file, skiprows=1, converters=lambda value: float(value or "nan"), **options)
    valid = np.isfinite(samples).all(axis=1)
    return samples.T if valid.all() else samples[valid].T


def _split_laps(dist: np.ndarray) -> list[slice]:
    """Split at the finish line and discard fragments too short to resample."""
    if len(dist) < MIN_LAP_SAMPLES:
        return []
    approx_length = np.percentile(dist, 99.9)
    wraps = np.flatnonzero(np.diff(dist) < -0.5 * approx_length) + 1
    bounds = [0, *wraps, len(dist)]
    return [slice(a, b) for a, b in zip(bounds, bounds[1:]) if b - a >= MIN_LAP_SAMPLES]


def _wrap_distances(dist: np.ndarray, track_length: float) -> np.ndarray:
    """Include the neighbouring samples across the start line."""
    return np.concatenate(([dist[-1] - track_length], dist, [dist[0] + track_length]))


def _resample_lap(
    dist: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    s: np.ndarray,
    track_length: float,
    min_coverage: float,
    max_step: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    order = np.argsort(dist)
    dist, x, y = dist[order], x[order], y[order]

    increasing = np.concatenate([[True], np.diff(dist) > 1e-6])
    dist, x, y = dist[increasing], x[increasing], y[increasing]

    if len(dist) < MIN_LAP_SAMPLES:
        return None
    if (dist[-1] - dist[0]) / track_length < min_coverage:
        return None
    if np.max(np.hypot(np.diff(x), np.diff(y))) > max_step:
        return None

    dist = _wrap_distances(dist, track_length)
    return np.interp(s, dist, np.pad(x, 1, mode="wrap")), np.interp(s, dist, np.pad(y, 1, mode="wrap"))


def _robust_median_line(xs: np.ndarray, ys: np.ndarray, outlier_sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-point median over laps, ignoring laps that stray far from the plain median."""
    x_median = np.median(xs, axis=0)
    y_median = np.median(ys, axis=0)

    deviation = np.hypot(xs - x_median, ys - y_median)
    typical = np.median(deviation, axis=0)
    robust_std = 1.4826 * np.median(np.abs(deviation - typical), axis=0) + 1e-6
    inlier = deviation <= typical + outlier_sigma * robust_std

    x_line = np.nanmedian(np.where(inlier, xs, np.nan), axis=0)
    y_line = np.nanmedian(np.where(inlier, ys, np.nan), axis=0)
    return x_line, y_line


def _circular_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    pad = window // 2
    window = 2 * pad + 1
    padded = np.pad(values, pad, mode="wrap")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def _curvature(x: np.ndarray, y: np.ndarray, spacing: float) -> np.ndarray:
    """Signed curvature of a closed curve from periodic central differences."""

    def derivatives(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        before, after = np.roll(values, 1), np.roll(values, -1)
        return (after - before) / (2 * spacing), (after - 2 * values + before) / spacing**2

    dx, ddx = derivatives(x)
    dy, ddy = derivatives(y)
    speed_cubed = (dx**2 + dy**2) ** 1.5
    return np.divide(dx * ddy - dy * ddx, speed_cubed, out=np.zeros_like(x), where=speed_cubed > 1e-6)
