
"""
geospatial_utils.py
-------------------
Helpers for coordinates, tile keys, and MOCK fetchers of satellite + weather + soil.
DEMO-ONLY. Replace mock fetchers with real providers (Sentinel Hub/EE, weather APIs, soil maps).
"""
from __future__ import annotations
import hashlib, math
from dataclasses import dataclass
from typing import Tuple, Dict, Any

@dataclass(frozen=True)
class GeoPoint:
    lat: float
    lon: float

    def validate(self) -> None:
        if not (-90 <= self.lat <= 90):
            raise ValueError(f"Latitude out of range: {self.lat}")
        if not (-180 <= self.lon <= 180):
            raise ValueError(f"Longitude out of range: {self.lon}")

def tile_key(point: GeoPoint, date: str) -> str:
    point.validate()
    raw = f"{round(point.lat, 5)}|{round(point.lon, 5)}|{date}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]

def _mock_weather(point: GeoPoint) -> Dict[str, float]:
    # Sweet-looking but simple sinusoid variations by lat/lon
    t = 26.0 + 4.0 * math.sin(point.lat/10.0) * math.cos(point.lon/10.0)
    rain = 20.0 + 10.0 * math.cos(point.lat/7.0)
    hum = 60.0 + 10.0 * math.sin(point.lon/13.0)
    return {"temp_c": round(t, 2), "rainfall_mm": round(rain, 2), "humidity": round(hum, 2)}

def _mock_soil(point: GeoPoint) -> Dict[str, float]:
    ph = 6.5 + 0.5 * math.sin(point.lat/8.0)
    moisture = 0.35 + 0.1 * math.cos(point.lon/9.0)
    return {"ph": round(ph, 2), "moisture": round(moisture, 3)}

def mock_fetch_satellite_tile(point: GeoPoint, date: str) -> Dict[str, Any]:
    """
    Mock satellite + aux data response with metadata stubs.
    """
    key = tile_key(point, date)
    return {
        "tile_key": key,
        "provider": "MOCK-SENTINEL",
        "date": date,
        "epsg": 4326,
        "bounds": {
            "min_lat": point.lat - 0.005,
            "min_lon": point.lon - 0.005,
            "max_lat": point.lat + 0.005,
            "max_lon": point.lon + 0.005,
        },
        "bands": ["RED", "GREEN", "BLUE", "NIR"],
        "cloud_cover_estimate": 8.1,  # %
        "weather": _mock_weather(point),
        "soil": _mock_soil(point),
        "note": "Replace with real API calls; this is placeholder metadata for demos."
    }
