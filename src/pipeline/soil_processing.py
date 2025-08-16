"""
soil_processing.py
------------------
Demo-oriented soil utilities for a Crop Yield Prediction pipeline.

This module provides:
- SoilSample dataclass for typed soil records
- soil_health_score(): combines pH + moisture + NPK balance into [0,1]
- macronutrient_balance_score(): evaluates N-P-K balance
- recommend_fertilizer(): text suggestion based on NPK + pH
- normalize_soil_features(): helper for model features

NOTE: This is prototype code for demos/hackathons (NOT production).
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any
import math

@dataclass(frozen=True)
class SoilSample:
    ph: float                     # 0..14
    moisture: float               # 0..1 fraction of field capacity
    n_kg_ha: float                # Nitrogen (kg/ha)
    p_kg_ha: float                # Phosphorus (kg/ha)
    k_kg_ha: float                # Potassium (kg/ha)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SoilSample":
        return SoilSample(
            ph=float(d.get("ph", 6.8)),
            moisture=float(d.get("moisture", 0.4)),
            n_kg_ha=float(d.get("n_kg_ha", 90)),
            p_kg_ha=float(d.get("p_kg_ha", 40)),
            k_kg_ha=float(d.get("k_kg_ha", 40)),
        )

def gaussian_peak(x: float, center: float, sigma: float) -> float:
    """Returns ~1 when x ~ center; falls off by sigma."""
    return math.exp(-((x - center) ** 2) / (2 * sigma ** 2))

def macronutrient_balance_score(n: float, p: float, k: float) -> float:
    """
    Dummy balance heuristic: favors N:P:K near 2:1:1 (common for cereals in early stages).
    Returns a score in [0, 1].
    """
    target = (2.0, 1.0, 1.0)
    # Normalize by P to compare ratios safely
    if p <= 0:  # avoid divide-by-zero
        p = 1e-6
    rn, rp, rk = n/p, 1.0, k/p
    # Gaussian closeness to target ratios
    s1 = gaussian_peak(rn, target[0], 0.8)
    s2 = gaussian_peak(rp, target[1], 0.2)
    s3 = gaussian_peak(rk, target[2], 0.6)
    return max(0.0, min(1.0, (s1 + s2 + s3) / 3.0))

def soil_health_score(sample: SoilSample) -> float:
    """
    Blend of pH suitability, moisture suitability, and NPK balance.
    - pH optimal around ~6.5–7.2 (peak ~6.8)
    - moisture optimal around ~0.35–0.45 (peak ~0.4)
    """
    ph_score = gaussian_peak(sample.ph, 6.8, 0.45)
    moist_score = gaussian_peak(sample.moisture, 0.40, 0.15)
    npk_score = macronutrient_balance_score(sample.n_kg_ha, sample.p_kg_ha, sample.k_kg_ha)
    return float(max(0.0, min(1.0, 0.4*ph_score + 0.3*moist_score + 0.3*npk_score)))

def recommend_fertilizer(sample: SoilSample) -> str:
    """
    Very simple rule-based suggestion string for demos.
    """
    msgs = []
    if sample.ph < 6.2:
        msgs.append("Apply agricultural lime to raise pH slightly.")
    elif sample.ph > 7.5:
        msgs.append("Consider elemental sulfur/acidifying fertilizer to lower pH.")
    # Crude thresholds (demo)
    if sample.n_kg_ha < 80: msgs.append("Increase Nitrogen (e.g., urea).")
    if sample.p_kg_ha < 35: msgs.append("Add Phosphorus (e.g., DAP).")
    if sample.k_kg_ha < 35: msgs.append("Add Potassium (e.g., MOP).")
    if not msgs:
        msgs.append("Soil nutrients look balanced. Maintain current schedule.")
    return " ".join(msgs)

def normalize_soil_features(sample: SoilSample) -> Dict[str, float]:
    """
    Prepare features for ML model (simple scaling for demo).
    """
    # Scale NPK to ~0..1 based on rough expected ranges
    n_s = min(1.0, sample.n_kg_ha / 150.0)
    p_s = min(1.0, sample.p_kg_ha / 90.0)
    k_s = min(1.0, sample.k_kg_ha / 90.0)
    return {
        "soil_ph": sample.ph,
        "soil_moisture": sample.moisture,
        "soil_n_scaled": n_s,
        "soil_p_scaled": p_s,
        "soil_k_scaled": k_s,
        "soil_health_score": soil_health_score(sample),
    }

if __name__ == "__main__":
    demo = SoilSample.from_dict({"ph": 6.6, "moisture": 0.38, "n_kg_ha": 95, "p_kg_ha": 38, "k_kg_ha": 45})
    print("Soil:", asdict(demo))
    print("Health score:", soil_health_score(demo))
    print("Recommendation:", recommend_fertilizer(demo))
    print("Normalized features:", normalize_soil_features(demo))
