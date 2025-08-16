
"""
satellite_processing.py
-----------------------
Demo scaffolding for a Crop Yield Prediction pipeline using
satellite imagery + weather + soil data.

IMPORTANT: This is a NON-PRODUCTION, DEMO-ONLY module intended to show realistic file
structure and pipeline shape for a hackathon prototype. Replace all "mock" parts
with real EO, weather, and soil integrations when you go live.

Functions:
  - compute_ndvi(red, nir)
  - compute_ndwi(green, nir)
  - compute_evi(red, nir, blue)
  - soil_index(ph, moisture)
  - weather_stress_index(temp_c, rainfall_mm, humidity)
  - generate_mock_tile(lat, lon, size=(256,256), seed=None)
  - combine_sources(ndvi_stats, soil, weather) -> dict
  - mock_yield_prediction(features) -> float
"""
from __future__ import annotations
import numpy as np

def _safe_divide(num: np.ndarray, den: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    den = np.where(np.abs(den) < eps, eps, den)
    return num / den

# --- Spectral Indices ----------------------------------------------------
def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    return _safe_divide(nir - red, nir + red)

def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    return _safe_divide(green - nir, green + nir)

def compute_evi(red: np.ndarray, nir: np.ndarray, blue: np.ndarray) -> np.ndarray:
    G, C1, C2, L = 2.5, 6.0, 7.5, 1.0
    num = nir - red
    den = nir + C1 * red - C2 * blue + L
    return G * _safe_divide(num, den)

# --- Mock satellite "bands" generator -----------------------------------
def generate_mock_tile(lat: float, lon: float, size=(256, 256), seed: int | None = None) -> dict:
    if seed is None:
        seed = int((abs(lat) * 1000 + abs(lon) * 1000)) % 10_000
    rng = np.random.default_rng(seed)

    h, w = size
    y = np.linspace(0, 1, h).reshape(-1, 1)
    x = np.linspace(0, 1, w).reshape(1, -1)
    base_pattern = 0.6 + 0.4 * np.sin(2 * np.pi * (3 * x + 2 * y))

    def band(mean, scale):
        noise = rng.normal(0, scale, size)
        low_freq = 0.5 * (np.sin(2*np.pi*(x*0.5 + y*0.25)) + 1.0)
        arr = np.clip(mean * base_pattern * 0.7 + low_freq * 0.3 + noise, 0, 1)
        return arr.astype(np.float32)

    red = band(0.35, 0.05)
    green = band(0.45, 0.05)
    blue = band(0.25, 0.05)
    nir = band(0.65, 0.05)

    return {"RED": red, "GREEN": green, "BLUE": blue, "NIR": nir}

# --- Soil & Weather proxies ---------------------------------------------
def soil_index(ph: float, moisture: float) -> float:
    """
    Simple proxy:
      - ph optimal band ~ [6.0, 7.5] -> score peaks near 6.8
      - moisture in [0,1], optimal around 0.35-0.45
    Returns [0, 1] score.
    """
    ph_score = np.exp(-((ph - 6.8) ** 2) / (2 * 0.35**2))
    moisture_score = np.exp(-((moisture - 0.4) ** 2) / (2 * 0.15**2))
    return float(np.clip(0.5*ph_score + 0.5*moisture_score, 0, 1))

def weather_stress_index(temp_c: float, rainfall_mm: float, humidity: float) -> float:
    """
    Lower is better (less stress). Combines distance from comfortable ranges.
    Comfort heuristics (crop-agnostic demo):
      temp_c ~ 24-30, rainfall weekly 10-40mm, humidity 50-75%
    Returns in [0,1], where 0 = ideal conditions, 1 = high stress.
    """
    def norm_dist(x, lo, hi):
        if x < lo: return (lo - x) / max(1e-6, lo)
        if x > hi: return (x - hi) / max(1e-6, hi)
        return 0.0

    t = norm_dist(temp_c, 24, 30)
    r = norm_dist(rainfall_mm, 10, 40)
    h = norm_dist(humidity, 50, 75)
    stress = np.clip((t + r + h) / 3.0, 0, 1)
    return float(stress)

# --- Feature Fusion ------------------------------------------------------
def summarize_indices(ndvi: np.ndarray) -> dict:
    return {
        "mean": float(np.nanmean(ndvi)),
        "std": float(np.nanstd(ndvi)),
        "min": float(np.nanmin(ndvi)),
        "max": float(np.nanmax(ndvi)),
        "p25": float(np.nanpercentile(ndvi, 25)),
        "p50": float(np.nanpercentile(ndvi, 50)),
        "p75": float(np.nanpercentile(ndvi, 75)),
    }

def combine_sources(ndvi_stats: dict, soil: dict, weather: dict) -> dict:
    """
    Returns a compact feature vector used by a (mock) yield model.
    """
    soil_score = soil_index(soil.get("ph", 6.8), soil.get("moisture", 0.4))
    stress = weather_stress_index(weather.get("temp_c", 28.0),
                                  weather.get("rainfall_mm", 20.0),
                                  weather.get("humidity", 60.0))
    return {
        "ndvi_mean": ndvi_stats["mean"],
        "ndvi_p75": ndvi_stats["p75"],
        "soil_score": soil_score,
        "weather_stress": stress
    }

def mock_yield_prediction(features: dict) -> float:
    """
    Toy linear blend to get a believable yield number (tons/ha).
    Increase ndvi, soil -> yield up; increase stress -> yield down.
    """
    base = 2.5  # baseline tons/ha
    yield_t_ha = (base
                  + 1.8 * features["ndvi_mean"]
                  + 0.8 * features["ndvi_p75"]
                  + 1.2 * features["soil_score"]
                  - 1.5 * features["weather_stress"])
    return float(max(0.2, yield_t_ha))
