"""ML Confidence Engine — a trained classifier's probability of an up / down
/ neutral move, used as a *confirmation* layer on top of the deterministic
quant engines (never as the sole signal source; see ensemble.py).
"""
from __future__ import annotations

import os

import joblib
import pandas as pd

from app.training.dataset import FEATURE_COLUMNS, build_features
from app.types import Bias, EngineResult

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "models", "ml_model.joblib")


class MLEngine:
    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self._model = None
        self._classes = None

    def is_trained(self) -> bool:
        return os.path.exists(self.model_path)

    def reset(self):
        """Drop the cached model so the next predict() reloads from disk."""
        self._model = None
        self._classes = None

    def _load(self):
        if self._model is None:
            bundle = joblib.load(self.model_path)
            self._model = bundle["model"]
            self._classes = list(bundle["model"].classes_)
        return self._model

    def predict(self, df: pd.DataFrame) -> EngineResult:
        if not self.is_trained():
            return EngineResult(
                name="ml_confidence",
                score=0.0,
                bias=Bias.NEUTRAL,
                details={"trained": False, "note": "No trained model found; run training/train_model.py first."},
            )

        model = self._load()
        feats = build_features(df)[FEATURE_COLUMNS].iloc[[-1]]
        if feats.isna().any(axis=None):
            return EngineResult(
                name="ml_confidence",
                score=0.0,
                bias=Bias.NEUTRAL,
                details={"trained": True, "note": "Insufficient warmup bars for feature computation."},
            )

        proba = model.predict_proba(feats)[0]
        prob_by_class = dict(zip(self._classes, proba))
        prob_up = float(prob_by_class.get(1, 0.0))
        prob_down = float(prob_by_class.get(-1, 0.0))
        prob_neutral = float(prob_by_class.get(0, 0.0))

        if prob_up >= prob_down and prob_up >= prob_neutral:
            bias, confidence = Bias.BULLISH, prob_up
        elif prob_down >= prob_up and prob_down >= prob_neutral:
            bias, confidence = Bias.BEARISH, prob_down
        else:
            bias, confidence = Bias.NEUTRAL, prob_neutral

        return EngineResult(
            name="ml_confidence",
            score=round(float(confidence) * 100, 1),
            bias=bias,
            details={
                "trained": True,
                "prob_up": round(prob_up, 4),
                "prob_down": round(prob_down, 4),
                "prob_neutral": round(prob_neutral, 4),
            },
        )
