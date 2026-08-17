# Anomalieerkennung-mfo-kippzylinder
Entwicklung eines KI-datenbasierten Systems zur frühzeitigen Erkennung von Anomalien an den Kippzylindern, als Grundlage für eine präzisere, zustandsorientierte Instandhaltung (Condition-Based Maintenance) – als Ergänzung zur bisherigen reaktiven Wartung.
# Datenbasierte Anomalieerkennung an Hydraulikzylindern industrieller MFO-Anlagen

**Bachelorarbeit in Kooperation mit der Daimler Truck AG (Gießerei, Werk Mannheim)**

> ⚠️ **Hinweis zur Vertraulichkeit:** Dieses Repository ist eine portfolio-taugliche Zusammenfassung einer industriellen Kooperationsarbeit. Aus Vertraulichkeitsgründen enthält es **keine** produktiven Zugangsdaten, internen Systembezeichnungen, Rohdaten oder den vollständigen Produktionscode des Unternehmens. Gezeigt werden Methodik, Architektur und anonymisierte/synthetische Beispiele.

---

## 🎯 Projektüberblick

Hydraulische Kippzylinder sind kritische Komponenten in Mittelfrequenzöfen (MFO-Anlagen) einer Eisengießerei. Wiederkehrende Ausfälle – insbesondere durch Leckagen, Verschleiß und Temperaturspitzen – führen zu ungeplanten Produktionsunterbrechungen und hohen Reparaturkosten.

**Ziel dieser Arbeit:** Entwicklung eines datenbasierten Systems zur frühzeitigen Erkennung von Anomalien an den Kippzylindern, als Grundlage für eine präzisere, zustandsorientierte Instandhaltung (Condition-Based Maintenance) – als Ergänzung zur bisherigen reaktiven Wartung.

## 🧩 Problemstellung

- Ungeplante Stillstände durch Leckagen sind für das Instandhaltungspersonal im laufenden Betrieb kaum objektiv erkennbar
- Es fehlt eine datenbasierte Grundlage, um den richtigen Interventionszeitpunkt zu bestimmen
- Unterschiedliche Störungsarten (Leckage, Reibung/Verschleiß, thermische Belastung) äußern sich in unterschiedlichen Prozessphasen und Signalmustern

## 🏗️ Architektur & Methodik

Der Entwicklungsworkflow folgt einem generischen Muster für datenbasierte Erkennungsmodelle:

`Daten erfassen → Vorverarbeiten → Feature Engineering → Modell trainieren → Bereitstellen & Integrieren → Bewerten & Validieren`

*(Architekturdiagramm: siehe `/docs/workflow.png`)*

### Datengrundlage
- Zwei Sensortypen an den Kippzylindern: **Druck** (kabelgebunden, SPS-Anbindung) und **Temperatur** (LoRaWAN)
- Ereignisbasierte Zeitreihen (Change-of-Value / Report-by-Exception statt festem Sendeintervall)
- Zyklussegmentierung in Hebe- und Senkphase je Arbeitszyklus

### Drei bewusst entkoppelte Erkennungsverfahren

Da unterschiedliche Störungen unterschiedliche Signaturen haben, wurde bewusst **kein einzelnes Modell**, sondern eine Kombination aus drei spezialisierten Verfahren entwickelt:

| Verfahren | Prozessphase | Erkennt |
|---|---|---|
| Regelbasierter Dip-and-Recover-Detektor | Hebephase, Druckplateaus | Kurzzeitige Mikro-Leckagen |
| ML-Ensemble (Isolation Forest, LOF, One-Class SVM) | Senkphase, Stufenübergänge | Zunehmende Schwingung/Reibung |
| Gewichteter Intensitätsscore | Aggregiert über Wochen | Kumulative thermische/betriebliche Belastung |

### Feature Engineering (Beispiel Schwingungsanalyse)
Statistische Merkmale je Druckplateau nach Detrending (Median-Filter-Baseline):
- **RMS** – Schwingungsenergie um die Baseline
- **Peak-to-Peak** – maximale Spannweite/Ausreißer-Spitzen
- Ergänzt um Stufenübergreifende Aggregate (Max/Mean) für eine ganzheitliche Bewertung der Senkphase

## 📊 Ergebnisse

- Degradationstrend-Analyse zeigt eine deutlich höhere Streuung und häufigere Schwellenwert-Überschreitungen im Testzeitraum gegenüber der Trainingsbasis – ein plausibles Signal für zunehmende Abweichung vom gelernten Normalzustand
- *(Beispielgrafik: `/docs/degradationstrend_beispiel.png` – anonymisiert)*

## 🛠️ Tech Stack

`Python` · `pandas` / `NumPy` · `scikit-learn` (Isolation Forest, LOF, One-Class SVM) · `SQL` · `Matplotlib` · `Docker` · `Grafana`

## 📁 Repository-Struktur

```
├── docs/                  # Architektur-/Workflow-Diagramme, Beispielgrafiken
├── src/
│   ├── preprocessing/     # Zyklus-Segmentierung, Plateau-Erkennung (generalisiert)
│   ├── features/          # Feature-Engineering-Funktionen
│   └── models/            # Trainings-/Bewertungspipeline (ohne produktive Zugangsdaten)
├── notebooks/             # Explorative Analyse mit synthetischen Beispieldaten
└── README.md
```

## 🚀 Ausblick

- Erweiterung des Degradations-Proxys in Richtung Restlebensdauer-Prognose (RUL)
- Vollständig automatisierter Containerbetrieb (Docker) für unbeaufsichtigten Produktivlauf
- Skalierung auf weitere Anlagen und zusätzliche Sensorik

## 👤 Kontakt

Firas Belgacem – [[LinkedIn](https://www.linkedin.com/in/firas-belgacem-575202198/)] · [firas.belgacem01@gmail.com]
Bachelorarbeit, Hochschule Darmstadt, Studiengang Elektro- und Informationstechnik
In Kooperation mit der Daimler Truck AG
