"""
Gewichteter Intensitätsscore für kumulative thermische/betriebliche Belastung.

Aggregiert Wochen-Features zu einem skalaren Score, der als Proxy
für den Degradationszustand des Hydrauliksystems dient.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


class IntensityScorer:
    """Berechnet einen gewichteten Intensitätsscore über mehrere Features.

    Parameters
    ----------
    weights:
        Dictionary mit Feature-Namen als Schlüssel und Gewichten als Werte.
        Nicht vorhandene Features werden mit 0 gewichtet.
    baseline_stats:
        Optionales Dictionary mit ``mean`` und ``std`` je Feature für
        z-Score-Normalisierung. Wird es nicht angegeben, erfolgt keine
        Normalisierung.
    """

    def __init__(
        self,
        weights: Dict[str, float],
        baseline_stats: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        self.weights = weights
        self.baseline_stats = baseline_stats or {}

    def score(self, feature_vector: Dict[str, float]) -> float:
        """Berechnet den Intensitätsscore für einen Feature-Vektor.

        Parameters
        ----------
        feature_vector:
            Dictionary mit Feature-Namen und ihren Werten.

        Returns
        -------
        float
            Gewichteter Intensitätsscore (höher = stärkere Belastung).
        """
        total_weight = 0.0
        weighted_sum = 0.0

        for feature, weight in self.weights.items():
            if feature not in feature_vector:
                continue

            value = float(feature_vector[feature])

            if feature in self.baseline_stats:
                mean = self.baseline_stats[feature].get("mean", 0.0)
                std = self.baseline_stats[feature].get("std", 1.0)
                std = std if std > 0 else 1.0
                value = (value - mean) / std

            weighted_sum += weight * value
            total_weight += abs(weight)

        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def score_dataframe(self, df: pd.DataFrame) -> pd.Series:
        """Wendet :meth:`score` auf jede Zeile eines DataFrames an.

        Parameters
        ----------
        df:
            DataFrame, in dem jede Zeile einen Feature-Vektor darstellt.

        Returns
        -------
        pd.Series
            Serie mit einem Score je Zeile.
        """
        return df.apply(lambda row: self.score(row.to_dict()), axis=1)
