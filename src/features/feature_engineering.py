"""
Feature-Engineering-Funktionen für Druckzeitreihen.

Berechnet statistische Merkmale je Druckplateau nach Detrending
mittels Median-Filter-Baseline sowie stufenübergreifende Aggregate.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from typing import List


def _detrend(signal: np.ndarray, kernel_size: int = 11) -> np.ndarray:
    """Entfernt den langsamen Trend mittels Median-Filter-Baseline."""
    if len(signal) < kernel_size:
        n = len(signal)
        kernel_size = max(1, n if n % 2 == 1 else n - 1)
    baseline = median_filter(signal, size=kernel_size)
    return signal - baseline


def compute_plateau_features(
    pressure_segment: np.ndarray,
    plateau: slice,
    kernel_size: int = 11,
) -> dict:
    """Berechnet Schwingungsmerkmale für ein einzelnes Plateau.

    Parameters
    ----------
    pressure_segment:
        Drucksignal des gesamten Segmentes (z. B. Senkphase).
    plateau:
        Slice, der das Plateau innerhalb von ``pressure_segment`` markiert.
    kernel_size:
        Kernel-Größe des Median-Filters für das Detrending.

    Returns
    -------
    dict
        Enthält die Schlüssel ``rms`` und ``peak_to_peak``.
    """
    segment = np.asarray(pressure_segment, dtype=float)[plateau]
    detrended = _detrend(segment, kernel_size=kernel_size)

    rms = float(np.sqrt(np.mean(detrended ** 2)))
    peak_to_peak = float(np.max(detrended) - np.min(detrended))

    return {"rms": rms, "peak_to_peak": peak_to_peak}


def compute_cycle_features(
    pressure_segment: np.ndarray,
    plateaus: List[slice],
    kernel_size: int = 11,
) -> dict:
    """Aggregiert Plateau-Merkmale über alle Plateaus eines Zyklussegments.

    Parameters
    ----------
    pressure_segment:
        Drucksignal des gesamten Segmentes (z. B. Senkphase).
    plateaus:
        Liste von Slices (Ausgabe von :func:`detect_plateaus`).
    kernel_size:
        Kernel-Größe des Median-Filters.

    Returns
    -------
    dict
        Enthält die Schlüssel ``rms_max``, ``rms_mean``,
        ``peak_to_peak_max`` und ``peak_to_peak_mean``.
        Sind keine Plateaus vorhanden, werden alle Werte auf 0.0 gesetzt.
    """
    if not plateaus:
        return {
            "rms_max": 0.0,
            "rms_mean": 0.0,
            "peak_to_peak_max": 0.0,
            "peak_to_peak_mean": 0.0,
        }

    feature_rows = [
        compute_plateau_features(pressure_segment, p, kernel_size=kernel_size)
        for p in plateaus
    ]
    df = pd.DataFrame(feature_rows)

    return {
        "rms_max": float(df["rms"].max()),
        "rms_mean": float(df["rms"].mean()),
        "peak_to_peak_max": float(df["peak_to_peak"].max()),
        "peak_to_peak_mean": float(df["peak_to_peak"].mean()),
    }
