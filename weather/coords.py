"""Weighted representative coordinates for Turkey's renewable/demand geography.

Four site tables are exposed: WIND_SITES, SOLAR_SITES, LOAD_SITES, HYDRO_SITES.
Each maps a site name to {"lat": float, "lon": float, "w": float}, with the
weights of each table summing to 1.0.

IMPORTANT — provenance of the weights: the user's original brief for this
pipeline called for pasting in real capacity-weighted site tables (per-plant
TEIAS/YEKDEM licensed capacity, population-weighted demand centers, per-basin
hydro capacity), but those tables were not available when this module was
written. The weights below are a ROUGH APPROXIMATION built from general
knowledge of Turkey's renewable energy geography and provincial population/
industrial demand, meant only as a reasonable starting point:

  - WIND_SITES: approximate provincial share of installed wind capacity
    (Balikesir/Izmir/Canakkale/Manisa/Aydin corridor dominates).
  - SOLAR_SITES: approximate provincial share of installed solar capacity
    (Konya/Karapinar is the single largest utility-scale cluster; the rest
    is a mix of utility-scale and widely distributed rooftop/unlicensed
    solar, hence a long tail).
  - LOAD_SITES: approximate provincial share of electricity demand, roughly
    population- and industry-weighted (Istanbul dominates).
  - HYDRO_SITES: approximate share of installed hydro capacity by major
    river basin (Firat/Euphrates basin dominates via Ataturk/Karakaya/Keban).

These are NOT sourced from an official capacity-weighted dataset and should
be treated as provisional. `weather.validate` computes objective correlation
checks (wind_cf_proxy vs ruzgar_urt, solar_cf_proxy vs gunes_urt) that will
show whether this approximation is good enough for this dataset; if the
correlation thresholds are not met, replace these tables with real
per-plant/per-basin capacity data.
"""

from __future__ import annotations


def _normalize(raw: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Rescale the `w` values in-place so they sum to exactly 1.0."""
    total = sum(site["w"] for site in raw.values())
    for site in raw.values():
        site["w"] = site["w"] / total
    return raw


# ---------------------------------------------------------------------------
# Wind: approximate provincial share of installed wind capacity.
# ---------------------------------------------------------------------------
WIND_SITES = _normalize(
    {
        "Balikesir": {"lat": 39.90, "lon": 27.70, "w": 20},
        "Izmir": {"lat": 38.55, "lon": 26.75, "w": 14},
        "Manisa": {"lat": 39.00, "lon": 27.60, "w": 9},
        "Canakkale": {"lat": 40.15, "lon": 26.40, "w": 9},
        "Aydin": {"lat": 37.75, "lon": 27.40, "w": 7},
        "Hatay": {"lat": 36.55, "lon": 36.20, "w": 6},
        "Mersin": {"lat": 36.20, "lon": 33.60, "w": 5},
        "Mugla": {"lat": 37.10, "lon": 27.60, "w": 5},
        "Osmaniye": {"lat": 37.30, "lon": 36.35, "w": 4},
        "Trakya": {"lat": 41.40, "lon": 27.30, "w": 6},  # Kirklareli / Tekirdag corridor
        "Kayseri": {"lat": 38.40, "lon": 35.50, "w": 3},  # Develi
        "Karadeniz": {"lat": 42.00, "lon": 35.20, "w": 3},  # Sinop / Samsun coast
        "Diger": {"lat": 37.50, "lon": 32.00, "w": 9},  # Elazig / Adana / Antalya remainder
    }
)

# ---------------------------------------------------------------------------
# Solar: approximate provincial share of installed solar capacity.
# ---------------------------------------------------------------------------
SOLAR_SITES = _normalize(
    {
        "Konya": {"lat": 37.72, "lon": 33.57, "w": 15},  # Karapinar cluster
        "Sanliurfa": {"lat": 37.15, "lon": 38.79, "w": 8},
        "Kayseri": {"lat": 38.73, "lon": 35.48, "w": 6},
        "Nigde": {"lat": 37.97, "lon": 34.68, "w": 5},
        "Mersin": {"lat": 36.81, "lon": 34.64, "w": 5},
        "Elazig": {"lat": 38.68, "lon": 39.22, "w": 4},
        "Adana": {"lat": 37.00, "lon": 35.32, "w": 4},
        "Aydin": {"lat": 37.85, "lon": 27.85, "w": 4},
        "Antalya": {"lat": 36.90, "lon": 30.71, "w": 4},
        "Ankara": {"lat": 39.93, "lon": 32.86, "w": 5},
        "Karaman": {"lat": 37.18, "lon": 33.22, "w": 4},
        "Kahramanmaras": {"lat": 37.57, "lon": 36.92, "w": 4},
        "Gaziantep": {"lat": 37.07, "lon": 37.38, "w": 4},
        "Manisa": {"lat": 38.61, "lon": 27.43, "w": 4},
        "Izmir": {"lat": 38.42, "lon": 27.14, "w": 4},
        "Diyarbakir": {"lat": 37.91, "lon": 40.24, "w": 3},
        "Malatya": {"lat": 38.36, "lon": 38.31, "w": 3},
        "Sivas": {"lat": 39.75, "lon": 37.02, "w": 3},
        "Isparta": {"lat": 37.76, "lon": 30.55, "w": 3},  # Isparta / Burdur
        "Van": {"lat": 38.49, "lon": 43.38, "w": 2},
        "Diger": {"lat": 39.00, "lon": 35.00, "w": 6},  # distributed rooftop remainder
    }
)

# ---------------------------------------------------------------------------
# Load: approximate provincial share of electricity demand
# (population- and industry-weighted).
# ---------------------------------------------------------------------------
LOAD_SITES = _normalize(
    {
        "Istanbul": {"lat": 41.01, "lon": 28.98, "w": 20},
        "Ankara": {"lat": 39.93, "lon": 32.86, "w": 8},
        "Izmir": {"lat": 38.42, "lon": 27.14, "w": 6},
        "Bursa": {"lat": 40.18, "lon": 29.06, "w": 5},
        "Kocaeli": {"lat": 40.85, "lon": 29.88, "w": 4},
        "Antalya": {"lat": 36.90, "lon": 30.71, "w": 3},
        "Konya": {"lat": 37.87, "lon": 32.48, "w": 3},
        "Adana": {"lat": 37.00, "lon": 35.32, "w": 3},
        "Gaziantep": {"lat": 37.07, "lon": 37.38, "w": 3},
        "Sanliurfa": {"lat": 37.15, "lon": 38.79, "w": 2},
        "Mersin": {"lat": 36.81, "lon": 34.64, "w": 2.5},
        "Kayseri": {"lat": 38.73, "lon": 35.48, "w": 2},
        "Diyarbakir": {"lat": 37.91, "lon": 40.24, "w": 2},
        "Samsun": {"lat": 41.29, "lon": 36.33, "w": 2},
        "Denizli": {"lat": 37.77, "lon": 29.09, "w": 1.5},
        "Eskisehir": {"lat": 39.78, "lon": 30.52, "w": 1.5},
        "Kahramanmaras": {"lat": 37.57, "lon": 36.92, "w": 1.5},
        "Van": {"lat": 38.49, "lon": 43.38, "w": 1.5},
        "Manisa": {"lat": 38.61, "lon": 27.43, "w": 1.5},
        "Balikesir": {"lat": 39.65, "lon": 27.88, "w": 1.5},
        "Tekirdag": {"lat": 40.98, "lon": 27.51, "w": 1.5},
        "Sakarya": {"lat": 40.77, "lon": 30.40, "w": 1.5},
        "Aydin": {"lat": 37.85, "lon": 27.85, "w": 1.5},
        "Hatay": {"lat": 36.20, "lon": 36.16, "w": 1.5},
        "Trabzon": {"lat": 41.00, "lon": 39.72, "w": 1.5},
        "Malatya": {"lat": 38.36, "lon": 38.31, "w": 1.5},
        "Elazig": {"lat": 38.68, "lon": 39.22, "w": 1},
        "Erzurum": {"lat": 39.90, "lon": 41.27, "w": 1},
        "Diger": {"lat": 39.50, "lon": 34.50, "w": 16},  # remaining ~50 provinces
    }
)

# ---------------------------------------------------------------------------
# Hydro: approximate share of installed hydro capacity by major river basin.
# ---------------------------------------------------------------------------
HYDRO_SITES = _normalize(
    {
        "Firat_Havzasi": {"lat": 37.50, "lon": 38.85, "w": 30},  # Ataturk/Karakaya/Keban
        "Dicle_Havzasi": {"lat": 37.79, "lon": 41.46, "w": 10},  # Ilisu
        "Coruh_Havzasi": {"lat": 41.17, "lon": 41.79, "w": 10},  # Deriner/Borcka
        "Kizilirmak_Havzasi": {"lat": 39.25, "lon": 33.80, "w": 8},  # Hirfanli
        "Yesilirmak_Havzasi": {"lat": 40.37, "lon": 36.90, "w": 6},  # Almus
        "Seyhan_Ceyhan_Havzasi": {"lat": 37.15, "lon": 35.30, "w": 8},
        "Dogu_Karadeniz": {"lat": 40.90, "lon": 40.70, "w": 5},
        "Bati_Karadeniz": {"lat": 40.10, "lon": 31.75, "w": 8},  # Sariyar
        "Menderes_Havzasi": {"lat": 37.85, "lon": 28.20, "w": 3},
        "Van_Dogu_Anadolu": {"lat": 38.80, "lon": 42.20, "w": 4},
        "Diger": {"lat": 39.00, "lon": 35.50, "w": 8},
    }
)

for _name, _sites in (
    ("WIND_SITES", WIND_SITES),
    ("SOLAR_SITES", SOLAR_SITES),
    ("LOAD_SITES", LOAD_SITES),
    ("HYDRO_SITES", HYDRO_SITES),
):
    _total = sum(_site["w"] for _site in _sites.values())
    assert abs(_total - 1.0) < 1e-6, f"{_name} weights must sum to 1.0, got {_total}"
