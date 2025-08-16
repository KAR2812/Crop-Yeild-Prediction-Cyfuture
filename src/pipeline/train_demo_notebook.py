"""
train_demo_notebook.py  (demo)
-----------------------------
End-to-end demo:
1) Load mock satellite+weather+soil features
2) Build training matrix
3) Train RandomForest on synthetic fused features
4) Report R^2 and feature importances
5) Predict yield for a few sample coordinates

Tip: If you want this as a Jupyter Notebook, paste the cells into a new .ipynb.
"""

import pandas as pd
import numpy as np
from soil_processing import SoilSample, normalize_soil_features
from ai_model import MockYieldModel, FEATURE_ORDER, generate_mock_training_data
from geospatial_utils import GeoPoint, mock_fetch_satellite_tile
from satellite_processing import generate_mock_tile, compute_ndvi, summarize_indices

# 1) Synthetic training on fused features
X, y = generate_mock_training_data(900, seed=21)
model = MockYieldModel().fit(X, y)

# 2) Quick report
from sklearn.metrics import r2_score
yhat = model.predict(X)
print("Training samples:", len(y))
print("R^2 (in-sample, synthetic):", round(r2_score(y, yhat), 3))

# 3) Predict for a few real-looking points using mock metadata + soil CSV
coords = pd.read_csv("mock_data/soil_samples.csv")
pred_rows = []
for _, row in coords.iterrows():
    pt = GeoPoint(row["lat"], row["lon"])
    meta = mock_fetch_satellite_tile(pt, "2025-08-01")
    tile = generate_mock_tile(pt.lat, pt.lon, size=(224, 224))
    ndvi = compute_ndvi(tile["RED"], tile["NIR"])
    ndvi_stats = summarize_indices(ndvi)

    # soil features (scaled + score)
    soil = SoilSample(
        ph=row["ph"],
        moisture=row["moisture"],
        n_kg_ha=row["n_kg_ha"],
        p_kg_ha=row["p_kg_ha"],
        k_kg_ha=row["k_kg_ha"],
    )
    soil_feats = normalize_soil_features(soil)
    weather = meta["weather"]  # temp_c, rainfall_mm, humidity

    # Build feature vector in the exact order the model expects
    feat = {
        "ndvi_mean": ndvi_stats["mean"],
        "ndvi_p75": ndvi_stats["p75"],
        "temp_c": weather["temp_c"],
        "rainfall_mm": weather["rainfall_mm"],
        "humidity": weather["humidity"],
        **soil_feats,
    }
    x = np.array([[feat[k] for k in FEATURE_ORDER]], dtype=float)
    y_pred = model.predict(x)[0]

    pred_rows.append({
        "lat": row["lat"],
        "lon": row["lon"],
        "region": row["region"],
        "crop": row["crop"],
        "predicted_yield_t_ha": round(float(y_pred), 3),
        "temp_c": weather["temp_c"],
        "rainfall_mm": weather["rainfall_mm"],
        "humidity": weather["humidity"],
        **soil_feats
    })

pred_df = pd.DataFrame(pred_rows)
print("\nYield predictions (t/ha):")
print(pred_df[["region", "crop", "predicted_yield_t_ha"]])

# 4) Save a quick CSV artifact for your repo/demo
pred_df.to_csv("mock_data/predictions_demo.csv", index=False)
print("\nSaved:", "mock_data/predictions_demo.csv")
