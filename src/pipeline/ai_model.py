"""
ai_model.py
-----------
Mock ML model that fuses satellite (NDVI), weather, and soil features
to produce a crop yield prediction (tons/ha).

- MockYieldModel (sklearn-like): fit(), predict(), predict_single()
- generate_mock_training_data(): synthetic dataset generator
- save_model()/load_model(): pickle-based persistence (demo only)

Dependencies: scikit-learn, numpy, pandas (for the demo train function).
This is PROTOTYPE code for demos/hackathons.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np
import pickle

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import r2_score
except Exception:
    RandomForestRegressor = None
    r2_score = None

FEATURE_ORDER = [
    "ndvi_mean",
    "ndvi_p75",
    "temp_c",
    "rainfall_mm",
    "humidity",
    "soil_ph",
    "soil_moisture",
    "soil_n_scaled",
    "soil_p_scaled",
    "soil_k_scaled",
    "soil_health_score",
]

@dataclass
class MockYieldModel:
    n_estimators: int = 120
    random_state: int = 42
    model: Optional[Any] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MockYieldModel":
        if RandomForestRegressor is None:
            raise RuntimeError("scikit-learn is not available in this environment.")
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self.model.predict(X)

    def predict_single(self, features: Dict[str, float]) -> float:
        x = np.array([[features.get(k, 0.0) for k in FEATURE_ORDER]], dtype=float)
        return float(self.predict(x)[0])

    def save_model(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"feature_order": FEATURE_ORDER, "sk_model": self.model}, f)

    @staticmethod
    def load_model(path: str) -> "MockYieldModel":
        with open(path, "rb") as f:
            blob = pickle.load(f)
        m = MockYieldModel()
        m.model = blob["sk_model"]
        return m

# ---------------------- Demo data generator ----------------------
def generate_mock_training_data(n: int = 500, seed: int = 7) -> (np.ndarray, np.ndarray):
    """
    Create synthetic samples that 'look' like fused satellite+weather+soil data.
    The target yield formula is hidden but depends on NDVI, soil health, and weather stress.
    """
    rng = np.random.default_rng(seed)
    ndvi_mean = rng.uniform(0.2, 0.9, n)
    ndvi_p75  = np.clip(ndvi_mean + rng.normal(0, 0.08, n), 0.2, 0.98)

    temp_c = rng.normal(28, 3.0, n)
    rainfall_mm = rng.normal(22, 8.0, n)
    humidity = rng.normal(60, 8.0, n)

    soil_ph = rng.normal(6.8, 0.4, n)
    soil_moisture = np.clip(rng.normal(0.40, 0.1, n), 0.05, 0.8)
    soil_n_scaled = np.clip(rng.beta(2, 2, n), 0, 1)
    soil_p_scaled = np.clip(rng.beta(2, 2, n), 0, 1)
    soil_k_scaled = np.clip(rng.beta(2, 2, n), 0, 1)

    # crude proxy of soil health
    soil_health_score = np.clip(
        np.exp(-((soil_ph - 6.8) ** 2) / (2 * 0.45 ** 2))*0.4 +
        np.exp(-((soil_moisture - 0.40) ** 2) / (2 * 0.15 ** 2))*0.3 +
        (soil_n_scaled + soil_p_scaled + soil_k_scaled)/3 * 0.3,
        0, 1
    )

    # stress: deviation from comfy bands
    def stress(a, lo, hi):
        return np.clip((np.maximum(0, lo - a) + np.maximum(0, a - hi)) / (hi - lo + 1e-6), 0, 1)
    stress_temp = stress(temp_c, 24, 30)
    stress_rain = stress(rainfall_mm, 10, 40)
    stress_hum  = stress(humidity, 50, 75)
    weather_stress = (stress_temp + stress_rain + stress_hum) / 3.0

    # hidden ground-truth function (non-linear)
    y = (2.5
         + 1.9 * ndvi_mean
         + 0.8 * ndvi_p75
         + 1.2 * soil_health_score
         - 1.6 * weather_stress
         + 0.2 * (soil_n_scaled + soil_p_scaled + soil_k_scaled)
         + rng.normal(0, 0.15, n))

    X = np.vstack([
        ndvi_mean, ndvi_p75, temp_c, rainfall_mm, humidity,
        soil_ph, soil_moisture, soil_n_scaled, soil_p_scaled, soil_k_scaled,
        soil_health_score
    ]).T

    return X.astype(float), y.astype(float)

# ---------------------- Demo training helper ----------------------
def demo_train_and_report() -> None:
    if RandomForestRegressor is None:
        raise RuntimeError("scikit-learn not available. Install scikit-learn to run the demo.")
    X, y = generate_mock_training_data(800, seed=11)
    model = MockYieldModel().fit(X, y)
    yhat = model.predict(X)
    score = r2_score(y, yhat) if r2_score else float("nan")
    print("Training samples:", len(y))
    print("R^2 (on synthetic in-sample):", round(float(score), 3))
    # quick feature importances
    importances = model.model.feature_importances_
    print("\nFeature Importances:")
    for name, imp in sorted(zip(FEATURE_ORDER, importances), key=lambda t: t[1], reverse=True):
        print(f"  {name:<18} {imp:.3f}")

if __name__ == "__main__":
    demo_train_and_report()

