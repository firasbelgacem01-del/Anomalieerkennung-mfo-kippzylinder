"""
Trainings- und Bewertungspipeline für das ML-Ensemble.

Kombiniert Isolation Forest, Local Outlier Factor und One-Class SVM
zu einem Ensemble-Detektor für die Senkphase (Schwingungsanalyse).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from typing import Optional, List


class AnomalyDetectionPipeline:
    """ML-Ensemble aus Isolation Forest, LOF und One-Class SVM.

    Alle drei Detektoren werden unabhängig trainiert. Eine Beobachtung
    gilt als Anomalie, wenn mindestens ``min_votes`` Detektoren sie
    als solche klassifizieren.

    Parameters
    ----------
    contamination:
        Erwarteter Anteil an Anomalien im Trainingsdatensatz (0 < c < 0.5).
        Wird an Isolation Forest und LOF weitergegeben.
    min_votes:
        Minimale Anzahl an Votes (1–3), ab der eine Beobachtung als
        Anomalie gilt.
    random_state:
        Zufallszustand für reproduzierbare Ergebnisse.
    """

    def __init__(
        self,
        contamination: float = 0.05,
        min_votes: int = 2,
        random_state: int = 42,
    ) -> None:
        self.contamination = contamination
        self.min_votes = min_votes
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=random_state,
        )
        self.lof = LocalOutlierFactor(
            contamination=contamination,
            novelty=True,
        )
        self.ocsvm = OneClassSVM(nu=contamination, kernel="rbf")

        self._is_fitted = False

    def fit(self, X: pd.DataFrame) -> "AnomalyDetectionPipeline":
        """Trainiert alle Ensemble-Detektoren auf Normaldaten.

        Parameters
        ----------
        X:
            Feature-Matrix aus Normalbetrieb (ohne bekannte Anomalien).

        Returns
        -------
        AnomalyDetectionPipeline
            Die trainierte Pipeline (fluent interface).
        """
        X_scaled = self.scaler.fit_transform(X)
        self.isolation_forest.fit(X_scaled)
        self.lof.fit(X_scaled)
        self.ocsvm.fit(X_scaled)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Klassifiziert Beobachtungen als normal (0) oder Anomalie (1).

        Parameters
        ----------
        X:
            Feature-Matrix der zu bewertenden Beobachtungen.

        Returns
        -------
        np.ndarray
            Binäres Label-Array (1 = Anomalie, 0 = normal).
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline wurde noch nicht trainiert. Bitte fit() aufrufen.")

        X_scaled = self.scaler.transform(X)

        # scikit-learn: -1 = Anomalie, 1 = normal → umkehren
        votes_if = (self.isolation_forest.predict(X_scaled) == -1).astype(int)
        votes_lof = (self.lof.predict(X_scaled) == -1).astype(int)
        votes_svm = (self.ocsvm.predict(X_scaled) == -1).astype(int)

        total_votes = votes_if + votes_lof + votes_svm
        return (total_votes >= self.min_votes).astype(int)

    def score_samples(self, X: pd.DataFrame) -> pd.DataFrame:
        """Gibt Anomalie-Scores aller drei Detektoren zurück.

        Parameters
        ----------
        X:
            Feature-Matrix der zu bewertenden Beobachtungen.

        Returns
        -------
        pd.DataFrame
            DataFrame mit Spalten ``if_score``, ``lof_score``,
            ``svm_score`` und ``ensemble_label``.
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline wurde noch nicht trainiert. Bitte fit() aufrufen.")

        X_scaled = self.scaler.transform(X)

        votes_if = (self.isolation_forest.predict(X_scaled) == -1).astype(int)
        votes_lof = (self.lof.predict(X_scaled) == -1).astype(int)
        votes_svm = (self.ocsvm.predict(X_scaled) == -1).astype(int)
        ensemble_label = ((votes_if + votes_lof + votes_svm) >= self.min_votes).astype(int)

        df_scores = pd.DataFrame(
            {
                "if_score": self.isolation_forest.score_samples(X_scaled),
                "lof_score": self.lof.score_samples(X_scaled),
                "svm_score": self.ocsvm.score_samples(X_scaled),
                "ensemble_label": ensemble_label,
            },
            index=X.index if isinstance(X, pd.DataFrame) else None,
        )
        return df_scores
