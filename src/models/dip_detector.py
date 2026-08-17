"""
Regelbasierter Dip-and-Recover-Detektor für Mikro-Leckagen.

Erkennt kurzzeitige Druckeinbrüche (Dips) in Druckplateaus der Hebephase,
die als Indiz für Mikro-Leckagen im Hydrauliksystem gewertet werden.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List


@dataclass
class DipEvent:
    """Repräsentiert einen erkannten Druckeinbruch."""

    plateau_index: int
    dip_start: int
    dip_end: int
    dip_depth: float
    recovery_time_samples: int


class DipAndRecoverDetector:
    """Regelbasierter Detektor für Dip-and-Recover-Ereignisse.

    Parameters
    ----------
    dip_threshold_bar:
        Minimale Druckdifferenz (bar) zum Plateau-Median, ab der ein
        Einbruch als Dip gewertet wird.
    max_dip_duration:
        Maximale Länge (Samples) eines als kurzzeitig geltenden Dips.
    recovery_tolerance:
        Toleranz in bar, innerhalb derer der Druck nach dem Dip als
        erholt gilt (relativ zum Plateau-Median).
    """

    def __init__(
        self,
        dip_threshold_bar: float = 3.0,
        max_dip_duration: int = 20,
        recovery_tolerance: float = 1.0,
    ) -> None:
        self.dip_threshold_bar = dip_threshold_bar
        self.max_dip_duration = max_dip_duration
        self.recovery_tolerance = recovery_tolerance

    def detect(
        self, pressure_segment: np.ndarray, plateaus: List[slice]
    ) -> List[DipEvent]:
        """Detektiert Dip-and-Recover-Ereignisse in den angegebenen Plateaus.

        Parameters
        ----------
        pressure_segment:
            Drucksignal der Hebephase.
        plateaus:
            Liste von Plateau-Slices (Ausgabe von :func:`detect_plateaus`).

        Returns
        -------
        List[DipEvent]
            Liste erkannter Dip-Ereignisse.
        """
        pressure = np.asarray(pressure_segment, dtype=float)
        events: List[DipEvent] = []

        for p_idx, plateau in enumerate(plateaus):
            segment = pressure[plateau]
            median_val = float(np.median(segment))
            below = segment < (median_val - self.dip_threshold_bar)

            i = 0
            while i < len(below):
                if below[i]:
                    dip_start = i
                    # Dip-Ende suchen
                    j = i + 1
                    while j < len(below) and below[j]:
                        j += 1
                    dip_end = j

                    duration = dip_end - dip_start
                    if duration <= self.max_dip_duration:
                        dip_depth = float(median_val - np.min(segment[dip_start:dip_end]))

                        # Erholung prüfen
                        recovery_end = min(dip_end + self.max_dip_duration, len(segment))
                        recovered = any(
                            abs(segment[k] - median_val) <= self.recovery_tolerance
                            for k in range(dip_end, recovery_end)
                        )

                        if recovered:
                            recovery_time = next(
                                (
                                    k - dip_end
                                    for k in range(dip_end, recovery_end)
                                    if abs(segment[k] - median_val) <= self.recovery_tolerance
                                ),
                                self.max_dip_duration,
                            )
                            events.append(
                                DipEvent(
                                    plateau_index=p_idx,
                                    dip_start=plateau.start + dip_start,
                                    dip_end=plateau.start + dip_end,
                                    dip_depth=dip_depth,
                                    recovery_time_samples=recovery_time,
                                )
                            )
                    i = j
                else:
                    i += 1

        return events
