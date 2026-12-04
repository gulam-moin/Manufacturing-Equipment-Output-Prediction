"""Load the trained model bundle and make predictions."""
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .config import MODEL_PATH, PERFORMANCE_LEVELS
from .features import prepare_features


class ModelNotTrainedError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_bundle(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise ModelNotTrainedError(f"Model file not found at {path}. Run `python train.py` first.")
    return joblib.load(path)


def performance_level(value: float, thresholds: list[float]) -> str:
    """Low / Medium / High, using the training-set tertiles saved with the model."""
    low_max, medium_max = thresholds
    if value < low_max:
        return PERFORMANCE_LEVELS[0]
    if value < medium_max:
        return PERFORMANCE_LEVELS[1]
    return PERFORMANCE_LEVELS[2]


def predict(records: list[dict]) -> list[dict]:
    bundle = load_bundle()
    features = prepare_features(pd.DataFrame(records))
    preds = bundle["pipeline"].predict(features)
    lo, hi = bundle["target_range"]
    results = []
    for value in preds:
        # The target is a count of parts and the training data spans
        # [lo, hi]; clip so the model never reports e.g. negative output.
        value = float(min(max(value, lo), hi))
        results.append({
            "predicted_parts_per_hour": round(value, 2),
            "performance_level": performance_level(value, bundle["level_thresholds"]),
        })
    return results


def predict_one(record: dict) -> dict:
    return predict([record])[0]
