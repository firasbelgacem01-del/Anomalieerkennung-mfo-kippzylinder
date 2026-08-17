"""
Zyklus-Segmentierung für ereignisbasierte Druckzeitreihen.

Teilt eine Druckzeitreihe anhand von Schwellenwert-Übergängen in
einzelne Arbeitszyklen (Hebe- und Senkphase) auf.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple


def segment_cycles(
    pressure: pd.Series,
    timestamps: pd.Series,
    lift_threshold: float = 50.0,
    min_cycle_duration_s: float = 2.0,
) -> List[dict]:
    """Segmentiert eine Druckzeitreihe in einzelne Arbeitszyklen.

    Parameters
    ----------
    pressure:
        Druckwerte in bar.
    timestamps:
        Zugehörige Zeitstempel (datetime-kompatibel).
    lift_threshold:
        Schwellenwert in bar, oberhalb dessen die Hebephase beginnt.
    min_cycle_duration_s:
        Mindestdauer eines gültigen Zyklus in Sekunden.

    Returns
    -------
    List[dict]
        Liste von Zyklen, jeder mit den Schlüsseln:
        ``start``, ``end``, ``lift_mask``, ``lower_mask``.
    """
    pressure = np.asarray(pressure, dtype=float)
    times = pd.to_datetime(timestamps)

    above = pressure >= lift_threshold
    transitions = np.diff(above.astype(int))

    cycle_starts = np.where(transitions == 1)[0] + 1
    cycle_ends = np.where(transitions == -1)[0] + 1

    if len(cycle_starts) == 0 or len(cycle_ends) == 0:
        return []

    # Zyklen beginnen bei steigender Flanke und enden bei fallender Flanke
    if cycle_ends[0] < cycle_starts[0]:
        cycle_ends = cycle_ends[1:]
    if len(cycle_starts) > len(cycle_ends):
        cycle_starts = cycle_starts[: len(cycle_ends)]

    cycles = []
    for start, end in zip(cycle_starts, cycle_ends):
        # Clamp end to valid index range
        end = min(int(end), len(times) - 1)
        start = int(start)
        duration = (times.iloc[end] - times.iloc[start]).total_seconds()
        if duration < min_cycle_duration_s:
            continue

        # Halbierung in Hebe- und Senkphase am Druckmaximum
        peak_idx = start + int(np.argmax(pressure[start:end]))

        cycles.append(
            {
                "start": times.iloc[start],
                "end": times.iloc[end],
                "lift_mask": slice(start, peak_idx),
                "lower_mask": slice(peak_idx, end),
                "start_idx": start,
                "end_idx": end,
                "peak_idx": peak_idx,
            }
        )

    return cycles
