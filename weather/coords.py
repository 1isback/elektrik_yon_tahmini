"""Weighted representative coordinates for Turkey's renewable/demand geography.

Four site tables are exposed: WIND_SITES, SOLAR_SITES, LOAD_SITES, HYDRO_SITES.
Each maps a site name to {"lat": float, "lon": float, "w": float}, with the
weights of each table summing to 1.0.

Provenance of WIND_SITES, SOLAR_SITES, HYDRO_SITES: derived from real
plant-level data in Global Energy Monitor's Global Integrated Power Tracker
(data/santral koordinat/Global-Integrated-Power-March-2026-II.xlsx, "Power
facilities" sheet), filtered to Country/area == "Türkiye" and
Status == "operating". Each plant's (Latitude, Longitude, Capacity (MW)) was
binned onto a coordinate grid (0.75 deg for wind/hydro, 0.6 deg for solar --
solar needed a finer grid because Turkey's solar capacity is far more
geographically dispersed, see below), each cell's capacity-weighted centroid
computed, and the top N cells by total capacity kept as named sites. All
remaining cells (the long tail of smaller/scattered plants) are folded into
one final "Diger" site at their own capacity-weighted centroid, so 100% of
each domain's real installed capacity is represented in the weights -- it's
only the geographic resolution of the tail that's reduced to one point.
Raw capacity in MW is used directly as the unnormalized weight; _normalize()
divides by the domain total.

Coverage achieved by the named (non-"Diger") sites: WIND top 10 of 74 cells
covers 44% of capacity (Turkish wind is spread along a broad Aegean/Marmara
corridor, no small cluster count captures most of it); SOLAR top 15 of 237
cells covers only 28% (Turkey's solar buildout is heavily distributed --
much of it small-scale/unlicensed rooftop -- so even 25+ clusters barely
moves this number, hence "Diger" legitimately carries most of solar's
weight); HYDRO top 10 of 69 cells covers 52% (concentrated at a handful of
major dams but with a long tail of smaller plants). This was a deliberate
choice to keep the number of Open-Meteo sites small (each site is one API
request) rather than chase coverage with many more points; validate.py's
correlation checks are the objective signal for whether this resolution is
sufficient.

LOAD_SITES has no equivalent in a power-plant dataset (it approximates
electricity DEMAND, not generation) and remains a rough population/industry
weighted approximation, documented as provisional -- see the LOAD_SITES
section below.
"""

from __future__ import annotations


def _normalize(raw: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Rescale the `w` values in-place so they sum to exactly 1.0."""
    total = sum(site["w"] for site in raw.values())
    for site in raw.values():
        site["w"] = site["w"] / total
    return raw


# ---------------------------------------------------------------------------
# Wind: real capacity-weighted clusters from operating plants (GEM tracker),
# 0.75 deg grid, top 10 cells + one "Diger" remainder centroid.
# ---------------------------------------------------------------------------
WIND_SITES = _normalize(
    {
        "Istanbul_Catalca": {"lat": 41.267, "lon": 28.338, "w": 932.8},
        "Balikesir_Bandirma": {"lat": 39.816, "lon": 27.907, "w": 754.1},
        "Manisa_Akhisar": {"lat": 39.210, "lon": 27.784, "w": 704.8},
        "Izmir_Aliaga": {"lat": 38.926, "lon": 27.109, "w": 690.7},
        "Balikesir_Erdek": {"lat": 40.389, "lon": 28.438, "w": 670.1},
        "Balikesir_Edremit": {"lat": 39.742, "lon": 27.013, "w": 540.4},
        "Osmaniye_Bahce": {"lat": 37.191, "lon": 36.670, "w": 520.0},
        "Canakkale_Biga": {"lat": 40.349, "lon": 26.892, "w": 518.6},
        "Aydin_Soke": {"lat": 37.682, "lon": 27.459, "w": 441.5},
        "Canakkale_Ezine": {"lat": 39.906, "lon": 26.373, "w": 414.0},
        "Diger": {"lat": 39.164, "lon": 31.204, "w": 7783.6},  # long tail, 232 smaller plants
    }
)

# ---------------------------------------------------------------------------
# Solar: real capacity-weighted clusters from operating plants (GEM tracker),
# 0.6 deg grid (finer than wind/hydro -- solar is far more dispersed), top 15
# cells + one "Diger" remainder centroid.
# ---------------------------------------------------------------------------
SOLAR_SITES = _normalize(
    {
        "Konya_Karapinar": {"lat": 37.752, "lon": 33.553, "w": 1478.8},
        "Aksaray": {"lat": 37.762, "lon": 34.359, "w": 343.0},
        "Isparta": {"lat": 37.829, "lon": 30.541, "w": 282.2},
        "Konya_Seydisehir": {"lat": 37.378, "lon": 31.819, "w": 281.5},
        "Gaziantep": {"lat": 37.171, "lon": 37.211, "w": 261.9},
        "Kayseri": {"lat": 38.448, "lon": 34.804, "w": 224.2},
        "Burdur": {"lat": 37.789, "lon": 30.131, "w": 223.9},
        "Izmir_Manisa": {"lat": 38.964, "lon": 27.114, "w": 199.8},
        "Manisa": {"lat": 38.559, "lon": 28.282, "w": 198.7},
        "Kayseri_Sivas": {"lat": 38.859, "lon": 35.367, "w": 187.7},
        "Denizli": {"lat": 37.862, "lon": 28.908, "w": 187.1},
        "Balikesir": {"lat": 39.539, "lon": 27.729, "w": 183.2},
        "Sanliurfa": {"lat": 37.212, "lon": 37.713, "w": 183.2},
        "Mersin": {"lat": 36.500, "lon": 33.473, "w": 180.7},
        "Diyarbakir": {"lat": 37.382, "lon": 39.993, "w": 180.0},
        "Diger": {"lat": 38.691, "lon": 33.815, "w": 11887.8},  # long tail, 2244 smaller/rooftop plants
    }
)

# ---------------------------------------------------------------------------
# Load: approximate provincial share of electricity demand
# (population- and industry-weighted). No plant-level dataset applies to
# demand, so this table remains a rough approximation (see module docstring)
# rather than being derived from the GEM tracker like the other three.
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
# Hydro: real capacity-weighted clusters from operating plants (GEM tracker),
# 0.75 deg grid, top 10 cells + one "Diger" remainder centroid. Named sites
# line up closely with well-known dams (Ataturk, Karakaya, Keban, Deriner).
# ---------------------------------------------------------------------------
HYDRO_SITES = _normalize(
    {
        "Firat_Ataturk": {"lat": 37.485, "lon": 38.314, "w": 2435.0},
        "Firat_Karakaya": {"lat": 38.226, "lon": 39.135, "w": 1800.0},
        "Coruh_Deriner": {"lat": 41.183, "lon": 41.795, "w": 1495.0},
        "Firat_Keban": {"lat": 38.806, "lon": 38.759, "w": 1330.0},
        "Seyhan_Catalan": {"lat": 37.472, "lon": 35.432, "w": 1319.0},
        "Murat_Havzasi": {"lat": 38.851, "lon": 40.428, "w": 1220.0},
        "Dicle_Cizre": {"lat": 37.533, "lon": 41.843, "w": 1209.0},
        "Ceyhan_Menzelet": {"lat": 37.515, "lon": 36.610, "w": 1184.0},
        "Murat_Bingol": {"lat": 38.888, "lon": 41.180, "w": 907.0},
        "Firat_Birecik": {"lat": 37.012, "lon": 37.920, "w": 861.0},
        "Diger": {"lat": 39.464, "lon": 36.775, "w": 12719.0},  # long tail, 125 smaller plants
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
