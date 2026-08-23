"""
═══════════════════════════════════════════════════════════════════════════════
  prepro_einfahren.py

  Schwingungsanalyse der Senkenphase (Ofen-Rückführung)
  ──────────────────────────────────────────────────────
  Beim Senken fährt der Ofen stufenweise zurück in die Ausgangsposition.
  Da das Ofengewicht OHNE Schmelze nahezu konstant ist, liegen die
  Druckniveaus der Stufen bei jedem Zyklus auf denselben Werten:

      Stufe 3 ≈  90 bar   (oberste Halteposition)
      Stufe 2 ≈  68 bar   (mittlere Position)
      Stufe 1 ≈  50 bar   (unterste Position, nahezu senkrecht)

  Stufe 4 (> 96 bar) wird AUSGESCHLOSSEN — dort ist der Ofen noch gekippt
  und die Schmelzeübergabe erzeugt starke prozessbedingte Schwingungen.

  Methodik
  ────────
      1. Senkenphase extrahieren (letzter Abschnitt jedes Zyklus)
      2. Plateaus über FESTE Druckbereiche erkennen (kein Gradient nötig)
      3. Pro Plateau: einfache Schwingungsmerkmale (RMS, Std, Slope, P2P)
      4. Aggregation pro Zyklus → Feature-Vektor
      5. Isolation Forest + LOF auf Trainingsmenge fitten
      6. Diagnostik- und Trendplots

  KEIN Wavelet — nur zeitbasierte Statistik.
═══════════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.signal import medfilt
from scipy.stats import kurtosis as _kurtosis
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ═════════════════════════════════════════════════════════════════════════════
#  KONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

# ── Datenbank (identisch zum Hauptmodul) ─────────────────────────────────────
DB_USER      = "GIS_Easylog_rdr"
DB_PASSWORD  = "Eardr4YOU$"
DB_SERVER    = "GISEasylogb01.demhm.tbintra.net"
DB_DATABASE  = "GISEasylog"
DB_TABLE     = "B126_Mfo2_ZylDruck"
SPALTE_TIME  = "Entrydate"
SPALTE_DRUCK = "Mfo1_Zyl_links"

# ── Zyklus-Erkennung ─────────────────────────────────────────────────────────
DRUCK_SCHWELLE        = 15
DAUER_MIN_MIN         = 7
DAUER_MIN_MAX         = 360
P_MAX_REALISTISCH     = 175
P_MAX_min_REALISTISCH = 120
P_MIN_MEDIAN          = 50

# ── Senkenphase ──────────────────────────────────────────────────────────────
SENKEN_DAUER_S     = 200      # Maximal betrachtete Sekunden ab Zyklusende
SENKEN_MIN_S       = 40       # Minimum für Feature-Extraktion
SENKEN_P_SCHWELLE  = 96       # Stufe 4 endet hier → Senken beginnt

# ── Stufenbereiche beim SENKEN (feste bar-Werte, lastunabhängig) ─────────────
SENKEN_STUFEN = {
    1: (42, 56),      # ≈ 50 bar  — Ofen nahezu senkrecht
    2: (60, 76),      # ≈ 68 bar  — mittlere Halteposition
    3: (82, 96),      # ≈ 90 bar  — obere Halteposition
}
FEATURE_SENKEN_STUFEN = {1, 2, 3}

# ── Plateau-Erkennung innerhalb fester Bereiche ──────────────────────────────
PLATEAU_MIN_DAUER_S   = 5       # Mindestdauer für Schwingungsanalyse
PLATEAU_MAX_SLOPE     = 1.5     # |slope| > Grenze → kein echtes Halten
DETREND_WIN_S         = 5       # Median-Filter für Detrending
USE_MEDIAN_DETREND    = True    # True  → Median-Detrending (robuster)
                                # False → nur lineares Residual (schneller)

# ── Modelle ──────────────────────────────────────────────────────────────────
IF_N_ESTIMATORS  = 200
IF_CONTAMINATION = "auto"
IF_RANDOM_STATE  = 42
LOF_N_NEIGHBORS  = 15
LOF_CONTAMINATION = "auto"

# ── One-Class SVM ─────────────────────────────────────────────────────────────
OCSVM_NU    = 0.05
OCSVM_GAMMA = "scale"

# ── Ensemble-Schwelle ────────────────────────────────────────────────────────
ENSEMBLE_SCHWELLE_PERZENTIL = 95   # Schwelle = 95. Perzentil der Train-Scores

# ── Feste Alarm-Schwelle (überschreibt Perzentil wenn gesetzt) ───────────────
# None  → automatisch: Perzentil-basiert aus Trainingsdaten
# float → fester Wert auf normierter [0,1]-Skala, z.B. 0.5
# Empfehlung: erst mit None laufen lassen, Verteilung im Degradationstrend-Plot
# ansehen, dann einen sinnvollen Wert wählen (z.B. 0.4 oder 0.5)
ALARM_SCHWELLE_FEST: float | None = None

# ── Feature-Importance ────────────────────────────────────────────────────────
IMPORTANCE_N_REPEATS = 30  # Permutationen je Feature

# ═════════════════════════════════════════════════════════════════════════════
#  FEATURE-DEFINITION
# ═════════════════════════════════════════════════════════════════════════════

FEATURE_COLS = [
    "senken_rms_max",          # auffälligstes Plateau — stärkster IF+LOF Einfluss
    "senken_rms_mean",         # mittlerer RMS über Stufen 1-3
    "s3_rms",                  # RMS Stufe 3 (90 bar)
    "s3_p2p",                  # Peak-to-Peak Stufe 3
    "s2_rms",                  # RMS Stufe 2 (68 bar)
    "s2_p2p",                 # Peak-to-Peak Stufe 2
    "s1_p2p",                 # Peak-to-Peak Stufe 1
]

INFO_COLS = [
    "p_max", "dauer_min",
    "n_plateaus_senken",
    "s1_dauer", "s2_dauer", "s3_dauer",
    "s1_p_median", "s2_p_median", "s3_p_median",
]


# ═════════════════════════════════════════════════════════════════════════════
#  1. DATEN LADEN
# ═════════════════════════════════════════════════════════════════════════════

def _zeitraeume_zu_where(zeitraeume):
    return " OR ".join(
        f"([{SPALTE_TIME}] BETWEEN '{a}' AND '{b}')"
        for a, b in zeitraeume
    )


def lade_daten_sql(zeitraeume):
    from sqlalchemy import create_engine
    db_url = (
        f"mssql+pyodbc://{DB_USER}:{DB_PASSWORD}@{DB_SERVER}/{DB_DATABASE}"
        f"?driver=ODBC+Driver+17+for+SQL+Server"
    )
    engine = create_engine(db_url)
    where_clause = _zeitraeume_zu_where(zeitraeume)
    query = (
        f"SELECT [{SPALTE_TIME}], [{SPALTE_DRUCK}] "
        f"FROM [{DB_DATABASE}].[dbo].[{DB_TABLE}] "
        f"WHERE ({where_clause}) "
        f"ORDER BY [{SPALTE_TIME}] ASC"
    )
    df = pd.read_sql_query(query, engine)
    df[SPALTE_TIME] = pd.to_datetime(df[SPALTE_TIME])
    df = df.set_index(SPALTE_TIME).resample("1s").mean().interpolate("linear")
    df = df.rename(columns={SPALTE_DRUCK: "druck"})
    df["druck"] = df["druck"].round(2)
    return df.reset_index().rename(columns={SPALTE_TIME: "zeit"})


# ═════════════════════════════════════════════════════════════════════════════
#  2. ZYKLUS-SEGMENTIERUNG
# ═════════════════════════════════════════════════════════════════════════════

def segmentiere_umkippungen(df, label=""):
    print(f"\n  Zyklus-Segmentierung {label}")
    kandidaten, abgelehnt, akzeptiert = [], [], []
    n, i = len(df), 0
    while i < n:
        if df.iloc[i]["druck"] > DRUCK_SCHWELLE:
            si = i
            while i < n and df.iloc[i]["druck"] > DRUCK_SCHWELLE:
                i += 1
            ei = i - 1
            st, et = df.iloc[si]["zeit"], df.iloc[ei]["zeit"]
            dur = (et - st).total_seconds() / 60
            ps = df.iloc[si:ei+1]["druck"]
            pm, pmed = float(ps.max()), float(ps.median())
            if DAUER_MIN_MIN <= dur <= DAUER_MIN_MAX:
                kandidaten.append({"start": st, "ende": et,
                                   "dauer_min": round(dur, 2),
                                   "p_max": round(pm, 2), "p_median": round(pmed, 2)})
        else:
            i += 1
    print(f"    Kandidaten: {len(kandidaten)}")
    for zy in kandidaten:
        grund = None
        if not (P_MAX_min_REALISTISCH <= zy["p_max"] <= P_MAX_REALISTISCH):
            grund = f"p_max={zy['p_max']:.1f} außerhalb"
        elif zy["p_median"] < P_MIN_MEDIAN:
            grund = f"p_median={zy['p_median']:.1f} < {P_MIN_MEDIAN}"
        (abgelehnt if grund else akzeptiert).append(zy)
    print(f"    Akzeptiert: {len(akzeptiert)}  |  Abgelehnt: {len(abgelehnt)}")
    if not akzeptiert:
        return pd.DataFrame()
    df_z = pd.DataFrame(akzeptiert).reset_index(drop=True)
    df_z["zyklus_nr"] = range(1, len(df_z) + 1)
    return df_z


# ═════════════════════════════════════════════════════════════════════════════
#  4. SENKENPHASE EXTRAHIEREN
# ═════════════════════════════════════════════════════════════════════════════

def extrahiere_senkenphase(p: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Findet den Beginn der Senkenphase: letzter Zeitpunkt an dem der Druck
    unter SENKEN_P_SCHWELLE fällt und danach nicht mehr dauerhaft darüber
    steigt. Maximal SENKEN_DAUER_S vom Zyklusende zurück.

    Rückgabe: (senken_signal, start_index_im_zyklus)
    """
    n = len(p)
    # Suche rückwärts: letzter Punkt > SENKEN_P_SCHWELLE
    senken_start = max(0, n - SENKEN_DAUER_S)
    for k in range(n - 1, senken_start - 1, -1):
        if p[k] > SENKEN_P_SCHWELLE:
            senken_start = min(k + 1, n - 1)
            break
    # Sicherheit: mindestens SENKEN_MIN_S vom Ende
    senken_start = max(senken_start, n - SENKEN_DAUER_S)
    return p[senken_start:], senken_start


# ═════════════════════════════════════════════════════════════════════════════
#  5. PLATEAU-ERKENNUNG (FESTE DRUCKBEREICHE)
# ═════════════════════════════════════════════════════════════════════════════

def _zuordne_senken_stufe(p_val: float) -> int:
    """Ordnet einen Druckwert der Senken-Stufe zu. 0 = außerhalb."""
    for stufe, (lo, hi) in SENKEN_STUFEN.items():
        if lo <= p_val <= hi:
            return stufe
    return 0


def erkenne_senken_plateaus(p_senken: np.ndarray) -> list[dict]:
    """
    Erkennt Halte-Plateaus in der Senkenphase über feste Druckbereiche.
    Jeder zusammenhängende Abschnitt, dessen Median in einen Stufenbereich
    fällt, wird als Plateau gewertet.

    Logik:
      1. Jede Sekunde → Stufenzuordnung via Druckbereich
      2. Zusammenhängende Abschnitte gleicher Stufe sammeln
      3. Filter: Mindestdauer + max. Slope
    """
    n = len(p_senken)
    if n < 10:
        return []

    # Pro Sample: Stufenzuordnung
    stufen = np.array([_zuordne_senken_stufe(float(p_senken[k])) for k in range(n)])

    # Zusammenhängende Segmente gleicher Stufe (> 0)
    plateaus = []
    in_seg, seg_start, seg_stufe = False, 0, 0
    for k in range(n):
        if stufen[k] > 0 and not in_seg:
            seg_start, seg_stufe, in_seg = k, stufen[k], True
        elif in_seg:
            if stufen[k] != seg_stufe:
                # Segment beenden
                seg_end = k - 1
                if (seg_end - seg_start + 1) >= PLATEAU_MIN_DAUER_S:
                    plateaus.append(_bewerte_plateau(
                        p_senken, seg_start, seg_end, seg_stufe))
                # Neues Segment?
                if stufen[k] > 0:
                    seg_start, seg_stufe = k, stufen[k]
                else:
                    in_seg = False

    # Letztes offenes Segment
    if in_seg:
        seg_end = n - 1
        if (seg_end - seg_start + 1) >= PLATEAU_MIN_DAUER_S:
            plateaus.append(_bewerte_plateau(
                p_senken, seg_start, seg_end, seg_stufe))

    # Slope-Filter: zu steile Segmente raus
    plateaus = [pl for pl in plateaus if abs(pl["slope"]) <= PLATEAU_MAX_SLOPE]

    return plateaus


def _bewerte_plateau(p: np.ndarray, start: int, end: int, stufe: int) -> dict:
    """Berechnet Schwingungsmerkmale für ein einzelnes Plateau-Segment."""
    seg = p[start:end + 1].astype(float)
    n   = len(seg)

    # Linearer Trend entfernen
    t = np.arange(n, dtype=float)
    coeffs = np.polyfit(t, seg, 1)
    slope = float(coeffs[0])
    trend = np.polyval(coeffs, t)
    residual = seg - trend

    # Median-Detrending um Trend zu entfernen
    if USE_MEDIAN_DETREND:
        win = DETREND_WIN_S if DETREND_WIN_S % 2 == 1 else DETREND_WIN_S + 1
        if n >= win:
            baseline = medfilt(seg, kernel_size=win).astype(float) # Median filter für Baseline
            res_med  = seg - baseline # Mediane als Baseline --> Schwingungen um diese herum
        else:
            res_med = residual   # Fallback: Segment zu kurz für Median-Filter
    else:
        res_med = residual       # nur lineares Residual verwenden

    rms  = float(np.sqrt(np.mean(res_med ** 2)))
    std  = float(np.std(seg))
    p2p  = float(np.max(seg) - np.min(seg))
    kurt = float(_kurtosis(res_med, fisher=True, bias=False)) if len(res_med) >= 4 else 0.0

    return {
        "start":    start,
        "end":      end,
        "stufe":    stufe,
        "dauer":    n,
        "p_median": round(float(np.median(seg)), 2),
        "slope":    round(slope, 5),
        "rms":      round(rms, 4),
        "std":      round(std, 4),
        "p2p":      round(p2p, 3),
        "kurtosis": round(kurt, 4),
    }


# ═════════════════════════════════════════════════════════════════════════════
#  6. FEATURE-AGGREGATION PRO ZYKLUS
# ═════════════════════════════════════════════════════════════════════════════

def _leere_features() -> dict:
    d = {k: np.nan for k in FEATURE_COLS}
    d["senken_dauer_s"]     = 0
    d["n_plateaus_senken"]  = 0
    for s in [1, 2, 3]:
        d[f"s{s}_dauer"]    = 0
        d[f"s{s}_p_median"] = np.nan
        d[f"s{s}_std"]      = np.nan
        d[f"s{s}_p2p"]      = np.nan
        d[f"s{s}_kurtosis"] = np.nan
    return d


def features_pro_zyklus(p_serie: np.ndarray) -> dict:
    """Senkenphase extrahieren → Plateaus erkennen → Features aggregieren."""
    if len(p_serie) < 30:
        return _leere_features()

    p_senken, _ = extrahiere_senkenphase(p_serie)
    if len(p_senken) < SENKEN_MIN_S:
        return _leere_features()

    plateaus = erkenne_senken_plateaus(p_senken)
    feat_pl  = [pl for pl in plateaus if pl["stufe"] in FEATURE_SENKEN_STUFEN]

    # Dauer bis Ende Stufe 1 (letzter Plateau vor dem Verlassen des 42-56 bar Bereichs)
    s1_pls = [pl for pl in plateaus if pl["stufe"] == 1]
    dauer_bis_s1 = (max(pl["end"] for pl in s1_pls) + 1) if s1_pls else int(len(p_senken))

    out = {
        "senken_dauer_s":    dauer_bis_s1,
        "n_plateaus_senken": len(feat_pl),
    }

    if not feat_pl:
        out.update(_leere_features())
        out["senken_dauer_s"]    = dauer_bis_s1
        out["n_plateaus_senken"] = 0
        return out

    rmss = [pl["rms"] for pl in feat_pl]
    p2ps = [pl["p2p"] for pl in feat_pl]

    out["senken_rms_mean"]  = round(float(np.mean(rmss)), 4)
    out["senken_rms_max"]   = round(float(np.max(rmss)), 4)
    out["senken_p2p_max"]   = round(float(np.max(p2ps)), 3)

    # Pro-Stufe RMS + Dauer + Druckmedian (bestes Plateau je Stufe = längstes)
    for s in [1, 2, 3]:
        s_pl = [pl for pl in feat_pl if pl["stufe"] == s]
        if s_pl:
            best = max(s_pl, key=lambda x: x["dauer"])
            out[f"s{s}_rms"]      = round(best["rms"], 4)
            out[f"s{s}_dauer"]    = best["dauer"]
            out[f"s{s}_p_median"] = best["p_median"]
            out[f"s{s}_std"]      = round(best["std"], 4)
            out[f"s{s}_p2p"]      = round(best["p2p"], 3)
            out[f"s{s}_kurtosis"] = round(best["kurtosis"], 4)
        else:
            out[f"s{s}_rms"]      = np.nan
            out[f"s{s}_dauer"]    = 0
            out[f"s{s}_p_median"] = np.nan
            out[f"s{s}_std"]      = np.nan
            out[f"s{s}_p2p"]      = np.nan
            out[f"s{s}_kurtosis"] = np.nan

    return out


def extrahiere_alle_features(df_roh, df_zyklen):
    rows = []
    for _, zy in df_zyklen.iterrows():
        mask = (df_roh["zeit"] >= zy["start"]) & (df_roh["zeit"] <= zy["ende"])
        p = df_roh.loc[mask, "druck"].dropna().values
        if len(p) < 30:
            continue
        feats = features_pro_zyklus(p)
        rows.append({
            "zyklus_nr":   zy["zyklus_nr"],
            "start":       zy["start"],
            "ende":        zy["ende"],
            "dauer_min":   zy["dauer_min"],
            "p_max":       float(np.max(p)),
            **feats,
        })
    df = pd.DataFrame(rows)
    print(f"    Features für {len(df)} Zyklen extrahiert")
    return df


# ═════════════════════════════════════════════════════════════════════════════
#  7. MODELLE: ISOLATION FOREST + LOF
# ═════════════════════════════════════════════════════════════════════════════

def bereite_feature_matrix(df_feat, feature_cols, scaler=None, fit=False):
    cols = [c for c in feature_cols if c in df_feat.columns]
    X = df_feat[cols].copy()
    for col in X.columns:
        m = X[col].median()
        X[col] = X[col].fillna(m if not np.isnan(m) else 0.0)
    X = X.values
    if fit:
        scaler = StandardScaler()      # z-Skalierung: (x - mean) / std
        #scaler = MinMaxScaler()      # Alternative [0,1]-Skalierung
        X = scaler.fit_transform(X)
    elif scaler is not None:
        X = scaler.transform(X)
    return X, scaler


def _minmax_norm(s_tr: np.ndarray, s_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Min-Max-Normierung auf [0, 1] basierend auf der Trainings-Bandbreite."""
    lo, hi = float(s_tr.min()), float(s_tr.max())
    span = hi - lo if hi > lo else 1.0
    return (s_tr - lo) / span, (s_te - lo) / span


def _alarm_schwelle(train_scores_norm: np.ndarray) -> float:
    """Gibt die Alarm-Schwelle zurück.

    ALARM_SCHWELLE_FEST gesetzt → fester Wert (direkt auf normierter Skala).
    Sonst → ENSEMBLE_SCHWELLE_PERZENTIL-Perzentil der normierten Train-Scores.
    """
    if ALARM_SCHWELLE_FEST is not None:
        return float(ALARM_SCHWELLE_FEST)
    return float(np.percentile(train_scores_norm, ENSEMBLE_SCHWELLE_PERZENTIL))


def _alarm_label(schwelle: float) -> str:
    """Beschriftung für Alarm-Schwelle je nach Konfigurationsmodus."""
    if ALARM_SCHWELLE_FEST is not None:
        return f"Alarm (fest = {schwelle:.3f})"
    return f"Alarm P{ENSEMBLE_SCHWELLE_PERZENTIL} ({schwelle:.3f})"


def trainiere_modelle(X_train, X_test):
    """Trainiert IF + LOF + OC-SVM auf der Trainingsmenge, scored beide Mengen.
    Ensemble-Score = Mittelwert der min-max-normierten Einzelscores (3 Modelle).
    """
    # Isolation Forest
    iforest = IsolationForest(
        n_estimators=IF_N_ESTIMATORS,
        contamination=IF_CONTAMINATION,
        random_state=IF_RANDOM_STATE,
    ).fit(X_train)
    s_if_tr = -iforest.score_samples(X_train)
    s_if_te = -iforest.score_samples(X_test)

    # LOF Train-Scores: novelty=False → negative_outlier_factor_ (korrekt für Trainingsdaten)
    _lof_tr = LocalOutlierFactor(
        n_neighbors=min(LOF_N_NEIGHBORS, len(X_train) - 1),
        contamination=LOF_CONTAMINATION,
        novelty=False,
    ).fit(X_train)
    s_lof_tr = -_lof_tr.negative_outlier_factor_

    # LOF Test-Scores: novelty=True → score_samples nur auf neuen Daten (sklearn-Anforderung)
    lof = LocalOutlierFactor(
        n_neighbors=min(LOF_N_NEIGHBORS, len(X_train) - 1),
        contamination=LOF_CONTAMINATION,
        novelty=True,
    ).fit(X_train)
    s_lof_te = -lof.score_samples(X_test)

    # One-Class SVM
    ocsvm = OneClassSVM(kernel="rbf", nu=OCSVM_NU, gamma=OCSVM_GAMMA).fit(X_train)
    s_ocsvm_tr = -ocsvm.decision_function(X_train)
    s_ocsvm_te = -ocsvm.decision_function(X_test)

    # Ensemble: Mittelwert der min-max-normierten Scores
    if_n_tr,    if_n_te    = _minmax_norm(s_if_tr,    s_if_te)
    lof_n_tr,   lof_n_te   = _minmax_norm(s_lof_tr,   s_lof_te)
    ocsvm_n_tr, ocsvm_n_te = _minmax_norm(s_ocsvm_tr, s_ocsvm_te)
    ens_tr = (if_n_tr + lof_n_tr + ocsvm_n_tr) / 3
    ens_te = (if_n_te + lof_n_te + ocsvm_n_te) / 3

    return {
        "iforest": iforest, "lof": lof, "ocsvm": ocsvm,
        "s_if_train":         s_if_tr,    "s_if_test":         s_if_te,
        "s_lof_train":        s_lof_tr,   "s_lof_test":        s_lof_te,
        "s_ocsvm_train":      s_ocsvm_tr, "s_ocsvm_test":      s_ocsvm_te,
        "s_ensemble_train":   ens_tr,     "s_ensemble_test":   ens_te,
    }


def berechne_feature_importance(X, score_fn, feature_names,
                                 n_repeats=IMPORTANCE_N_REPEATS):
    """Permutation-Importance: Δ mittlerer Score wenn Feature gemischt wird.
    Größerer Wert = Feature hat mehr Einfluss auf die Anomalie-Entscheidung.
    """
    base = float(np.mean(score_fn(X)))
    rng  = np.random.default_rng(42)
    result = {}
    for j, name in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            deltas.append(float(np.mean(score_fn(Xp))) - base)
        result[name] = float(np.mean(deltas))
    return result


# ═════════════════════════════════════════════════════════════════════════════
#  13. DEGRADATIONSTREND — Score-Anstieg über die Zeit
# ═════════════════════════════════════════════════════════════════════════════

def plot_degradationstrend(df_train, df_test, modell_ergebnis,
                           speichern=True, zeigen=True):
    """Anomalie-Score-Trend aller Modelle + Ensemble auf echter Zeitachse.

    Pro Modell (IF, LOF, OC-SVM, Ensemble):
      - Scatter blau=Train, orange=Test
      - Rolling-Median (7 Zyklen)
      - Lineare Regressionslinie + 95%-Konfidenzband
      - Annotierter Anstieg in Score-Einheiten / 30 Tage
      - Alarm-Schwelle (P95 Train-Ensemble)
      - Vertikale Trennlinie Train/Test
    """
    import matplotlib.dates as mdates
    from matplotlib.ticker import MaxNLocator

    df_t = df_train.sort_values("start").reset_index(drop=True).copy()
    df_e = df_test.sort_values("start").reset_index(drop=True).copy()

    scores_map = {
        "IF":       ("s_if_train",      "s_if_test"),
        "LOF":      ("s_lof_train",     "s_lof_test"),
        "OC-SVM":   ("s_ocsvm_train",   "s_ocsvm_test"),
        "Ensemble": ("s_ensemble_train","s_ensemble_test"),
    }

    # Normierung Train+Test gemeinsam → vergleichbare Skala
    for name, (k_tr, k_te) in scores_map.items():
        s_tr = modell_ergebnis[k_tr]
        s_te = modell_ergebnis[k_te]
        lo = min(s_tr.min(), s_te.min())
        hi = max(s_tr.max(), s_te.max())
        rng = hi - lo if hi > lo else 1.0
        df_t[f"sc_{name}"] = (s_tr - lo) / rng
        df_e[f"sc_{name}"] = (s_te - lo) / rng

    df_t["phase"] = "Train"
    df_e["phase"] = "Test"
    df_all = (pd.concat([df_t, df_e], ignore_index=True)
              .sort_values("start").reset_index(drop=True))
    df_all["start"] = pd.to_datetime(df_all["start"])

    # Alarm-Schwelle normiert auf Ensemble
    ens_tr = modell_ergebnis["s_ensemble_train"]
    ens_te = modell_ergebnis["s_ensemble_test"]
    lo_e = min(ens_tr.min(), ens_te.min())
    hi_e = max(ens_tr.max(), ens_te.max())
    rng_e = hi_e - lo_e if hi_e > lo_e else 1.0
    ens_tr_norm = (ens_tr - lo_e) / rng_e
    schwelle_norm = _alarm_schwelle(ens_tr_norm)

    # Trennzeitpunkt Train/Test
    split_ts = None
    if df_t["start"].notna().any() and df_e["start"].notna().any():
        split_ts = df_t["start"].max() + (df_e["start"].min() - df_t["start"].max()) / 2

    t0 = df_all["start"].min()
    df_all["days"] = (df_all["start"] - t0).dt.total_seconds() / 86400.0

    farben_linie = {
        "IF": "tab:blue", "LOF": "darkorange",
        "OC-SVM": "mediumpurple", "Ensemble": "black",
    }

    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)
    fig.suptitle(
        "Degradationstrend — Anomalie-Score-Anstieg über die Zeit\n"
        "Senkenphase-Schwingungsanalyse MFO1",
        fontsize=12,
    )

    for ax, (name, _) in zip(axes, scores_map.items()):
        col = f"sc_{name}"
        tr_m = df_all["phase"] == "Train"
        te_m = df_all["phase"] == "Test"

        ax.scatter(df_all.loc[tr_m, "start"], df_all.loc[tr_m, col],
                   color="steelblue", s=18, alpha=0.55, zorder=3, label="Train")
        ax.scatter(df_all.loc[te_m, "start"], df_all.loc[te_m, col],
                   color="darkorange", s=28, alpha=0.78, zorder=4, label="Test")

        # Rolling-Median (7 Zyklen)
        roll = df_all[col].rolling(7, min_periods=3, center=True).median()
        ax.plot(df_all["start"], roll,
                color=farben_linie[name], lw=2.0, alpha=0.85,
                label="Roll.Median (7)", zorder=5)

        # Lineare Regression
        valid = df_all[[col, "days"]].dropna()
        if len(valid) >= 4:
            d_arr = valid["days"].values
            s_arr = valid[col].values
            slope, intercept = np.polyfit(d_arr, s_arr, 1)
            sigma = (s_arr - (slope * d_arr + intercept)).std()
            x_d = np.array([d_arr.min(), d_arr.max()])
            y_fit = slope * x_d + intercept
            x_dates = [t0 + pd.Timedelta(days=float(d)) for d in x_d]
            ax.plot(x_dates, y_fit, color="crimson", lw=1.8, ls="-.",
                    alpha=0.85, zorder=6, label="Trend (linear)")
            ax.fill_between(x_dates,
                            y_fit - 1.96 * sigma, y_fit + 1.96 * sigma,
                            alpha=0.10, color="crimson", label="95%-Band")
            ax.annotate(
                f"Steigung: {slope * 30:+.4f} / 30 Tage",
                xy=(0.02, 0.90), xycoords="axes fraction",
                fontsize=9, color="crimson",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.75),
            )

        ax.axhline(schwelle_norm, color="red", lw=1.2, ls="--", alpha=0.7,
                   label=_alarm_label(schwelle_norm))

        if split_ts is not None:
            ax.axvline(split_ts, color="gray", lw=1.0, ls=":", alpha=0.8)
            ax.text(split_ts, 1.08, " ← Test",
                    va="top", ha="left", fontsize=8, color="dimgray",
                    transform=ax.get_xaxis_transform())

        ax.set_ylabel("Score (norm. 0–1)", fontsize=9)
        ax.set_ylim(-0.05, 1.15)
        ax.set_title(name, fontsize=10, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=8, loc="upper left", ncol=3, framealpha=0.85)
        ax.yaxis.set_major_locator(MaxNLocator(5))

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m\n%Y"))
    axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes[-1].set_xlabel("Datum", fontsize=9)

    plt.tight_layout()
    if speichern:
        plt.savefig("senken_degradationstrend.png", dpi=130, bbox_inches="tight")
        print("    -> senken_degradationstrend.png")
    if zeigen:
        plt.show()
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
#  HAUPT-API
# ═════════════════════════════════════════════════════════════════════════════

DEFAULT_TRAIN_ZEITRAEUME = [
    #("2025-10-15 23:16:23", "2025-11-27 23:59:59"),
    ("2026-04-15 23:16:23", "2026-04-29 23:59:59"),

]
DEFAULT_TEST_ZEITRAEUME = [
    #("2025-12-01 23:16:23", "2025-12-07 23:59:59"),
    ("2026-03-14 23:16:23", "2026-03-30 23:59:59"),
    
]


def lade_und_analysiere(
    train_zeitraeume=None,
    test_zeitraeume=None,
    df_train_roh=None,
    df_test_roh=None,
    speichere_csv=True,
    plot_alle=True,
):
    if train_zeitraeume is None:
        train_zeitraeume = DEFAULT_TRAIN_ZEITRAEUME
    if test_zeitraeume is None:
        test_zeitraeume = DEFAULT_TEST_ZEITRAEUME

    print("=" * 65)
    print("  MFO1 Senkenphase — Schwingungsanalyse (IF + LOF + Ensemble)")
    print("=" * 65)

    # ── 1. Daten ─────────────────────────────────────────────────────────
    print("\n[1] Rohdaten laden")
    if df_train_roh is None:
        print(f"    Train: {train_zeitraeume}")
        df_train_roh = lade_daten_sql(train_zeitraeume)
    print(f"    Train: {len(df_train_roh)} Punkte")
    if df_test_roh is None:
        print(f"    Test:  {test_zeitraeume}")
        df_test_roh = lade_daten_sql(test_zeitraeume)
    print(f"    Test:  {len(df_test_roh)} Punkte")

    # ── 2. Zyklen ────────────────────────────────────────────────────────
    print("\n[2] Zyklus-Segmentierung")
    df_zy_tr = segmentiere_umkippungen(df_train_roh, "(Train)")
    df_zy_te = segmentiere_umkippungen(df_test_roh,  "(Test)")
    if df_zy_tr.empty or df_zy_te.empty:
        raise RuntimeError("Keine Zyklen – Zeiträume prüfen.")

    # ── 3. Features ──────────────────────────────────────────────────────
    print("\n[3] Feature-Extraktion")
    df_train = extrahiere_alle_features(df_train_roh, df_zy_tr)
    df_test  = extrahiere_alle_features(df_test_roh,  df_zy_te)

    for ph, df_p in [("Train", df_train), ("Test", df_test)]:
        n_pl = df_p["n_plateaus_senken"].sum()
        rms_m = df_p["senken_rms_mean"].mean()
        print(f"    {ph}: {len(df_p)} Zyklen, {int(n_pl)} Plateaus ges., "
              f"RMS_mean={rms_m:.4f}")

    # ── 5. Feature-Matrix + Modelle ──────────────────────────────────────
    print("\n[5] Feature-Matrix + Skalierung")
    fc = [c for c in FEATURE_COLS if c in df_train.columns]
    X_tr, scaler = bereite_feature_matrix(df_train, fc, fit=True)
    X_te, _      = bereite_feature_matrix(df_test,  fc, scaler=scaler)
    print(f"    Features ({len(fc)}): {fc}")
    print(f"    Train: {X_tr.shape}  Test: {X_te.shape}")

    print("\n[6] Modelle (IF + LOF + OC-SVM + Ensemble)")
    ergebnis = trainiere_modelle(X_tr, X_te)
    for name, s_tr, s_te in [
        ("IF",       ergebnis["s_if_train"],       ergebnis["s_if_test"]),
        ("LOF",      ergebnis["s_lof_train"],      ergebnis["s_lof_test"]),
        ("OC-SVM",   ergebnis["s_ocsvm_train"],    ergebnis["s_ocsvm_test"]),
        ("Ensemble", ergebnis["s_ensemble_train"], ergebnis["s_ensemble_test"]),
    ]:
        print(f"    {name} Train: mean={s_tr.mean():.3f} std={s_tr.std():.3f}")
        print(f"    {name} Test:  mean={s_te.mean():.3f} std={s_te.std():.3f}")

    # ── 6. CSV-Export ────────────────────────────────────────────────────
    if speichere_csv:
        df_tr_e = df_train.copy(); df_te_e = df_test.copy()
        df_tr_e["phase"] = "TRAIN"; df_te_e["phase"] = "TEST"
        df_tr_e["score_if"]       = ergebnis["s_if_train"]
        df_tr_e["score_lof"]      = ergebnis["s_lof_train"]
        df_tr_e["score_ocsvm"]    = ergebnis["s_ocsvm_train"]
        df_tr_e["score_ensemble"] = ergebnis["s_ensemble_train"]
        df_te_e["score_if"]       = ergebnis["s_if_test"]
        df_te_e["score_lof"]      = ergebnis["s_lof_test"]
        df_te_e["score_ocsvm"]    = ergebnis["s_ocsvm_test"]
        df_te_e["score_ensemble"] = ergebnis["s_ensemble_test"]

        ic = [c for c in INFO_COLS if c in df_train.columns]
        id_c = ["zyklus_nr", "start", "ende", "phase",
                "score_if", "score_lof", "score_ocsvm", "score_ensemble"]
        exp_c = id_c + [c for c in fc + ic if c not in id_c]
        df_all = (pd.concat([df_tr_e, df_te_e], ignore_index=True)
                  .sort_values("start").reset_index(drop=True))
        df_all["zyklus_nr"] = range(1, len(df_all) + 1)
        vor = [c for c in exp_c if c in df_all.columns]
        df_all[vor].round(4).to_csv("features_senken_vibration.csv", index=False)
        print(f"\n    -> features_senken_vibration.csv ({len(df_all)} Zyklen)")

    # ── 7. Feature-Importance ────────────────────────────────────────────
    print(f"\n[7] Feature-Importance ({IMPORTANCE_N_REPEATS} Permutationen je Feature)")
    score_fns = {
        "IF":  lambda X: -ergebnis["iforest"].score_samples(X),
        "LOF": lambda X: -ergebnis["lof"].score_samples(X),
    }
    importances_dict: dict[str, dict[str, float]] = {}
    for modell_name, fn in score_fns.items():
        imp = berechne_feature_importance(X_te, fn, fc)
        importances_dict[modell_name] = imp
        print(f"    {modell_name}:")
        for feat, val in sorted(imp.items(), key=lambda x: -x[1]):
            print(f"      {feat:<30s}  Δ={val:+.4f}")

    # ── 8. Plots ─────────────────────────────────────────────────────────
    if plot_alle:
        print("\n[8] Plots")
        try:
            plot_degradationstrend(df_train, df_test, ergebnis,
                                   speichern=True, zeigen=True)
        except Exception as e:
            print(f"    Degradationstrend übersprungen: {e}")

    print("\n" + "=" * 65 + "\n  Fertig\n" + "=" * 65)

    return {
        "df_train": df_train, "df_test": df_test,
        "X_train": X_tr, "X_test": X_te,
        "scaler": scaler, "feature_cols": fc,
        "modelle": ergebnis,
        "importances": importances_dict,
        "df_train_roh": df_train_roh, "df_test_roh": df_test_roh,
    }


if __name__ == "__main__":
    lade_und_analysiere(speichere_csv=True, plot_alle=True)
