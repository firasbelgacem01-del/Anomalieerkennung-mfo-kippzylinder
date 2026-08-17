"""
Plateau-Erkennung in Druckzeitreihen.

Identifiziert annähernd konstante Druckabschnitte (Plateaus) innerhalb
einer Hebe- oder Senkphase, die für die Schwingungsanalyse verwendet werden.
"""

import numpy as np
import pandas as pd
from typing import List


def detect_plateaus(
    pressure: np.ndarray,
    min_length: int = 5,
    std_threshold: float = 2.0,
    window: int = 5,
) -> List[slice]:
    """Erkennt Druckplateaus in einem Drucksignal-Segment.

    Parameters
    ----------
    pressure:
        1-D Array mit Druckwerten (ein Teilabschnitt eines Zyklus).
    min_length:
        Mindestanzahl an Samples pro Plateau.
    std_threshold:
        Maximale Standardabweichung innerhalb des gleitenden Fensters,
        unterhalb der ein Abschnitt als Plateau gilt.
    window:
        Fenstergröße für die lokale Standardabweichungsberechnung.

    Returns
    -------
    List[slice]
        Liste von Slices, die jeweils ein erkanntes Plateau markieren.
    """
    pressure = np.asarray(pressure, dtype=float)
    n = len(pressure)
    if n < window:
        return []

    rolling_std = pd.Series(pressure).rolling(window, center=True, min_periods=1).std().fillna(0).to_numpy()
    is_flat = rolling_std <= std_threshold

    plateaus: List[slice] = []
    in_plateau = False
    start = 0

    for i, flat in enumerate(is_flat):
        if flat and not in_plateau:
            in_plateau = True
            start = i
        elif not flat and in_plateau:
            in_plateau = False
            length = i - start
            if length >= min_length:
                plateaus.append(slice(start, i))

    # Letztes offenes Plateau schließen
    if in_plateau:
        length = n - start
        if length >= min_length:
            plateaus.append(slice(start, n))

    return plateaus
