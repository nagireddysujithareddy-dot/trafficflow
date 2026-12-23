"""Prediction models behind one abstract interface.

Predictor.evaluate() is a template method: it is written once in the base class and
works for every subclass because each one supplies its own fit/predict (polymorphism).
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from threadpoolctl import threadpool_limits

from .features import FEATURES, MANUAL_FEATURES
from .models import CongestionLevel
from .utils import require_trained, timed

LEVELS = [int(level) for level in CongestionLevel]


class Predictor(ABC):
    name = "abstract"

    def __init__(self):
        self.is_trained = False
        self._train_accuracy = 0.0

    @timed
    def fit(self, data: pd.DataFrame) -> "Predictor":
        self._fit(data)
        self.is_trained = True
        self._train_accuracy = float((self.predict(data) == data["target"]).mean())
        return self

    @abstractmethod
    def _fit(self, data: pd.DataFrame): ...

    @abstractmethod
    def _predict(self, data: pd.DataFrame) -> np.ndarray: ...

    @require_trained
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._predict(data)).astype(int)

    def predict_with_confidence(self, data: pd.DataFrame):
        """(levels, confidence). Simple models use their training accuracy."""
        return self.predict(data), np.full(len(data), self._train_accuracy)

    def evaluate(self, data: pd.DataFrame) -> dict:
        actual, predicted = data["target"].astype(int), self.predict(data)
        changed = (actual != data["level_now"]).to_numpy()
        return {
            "model": self.name,
            "accuracy": accuracy_score(actual, predicted),
            "macro_f1": f1_score(actual, predicted, labels=LEVELS, average="macro",
                                 zero_division=0),
            # Share of truly High/Severe hours that were predicted High/Severe.
            "congestion_recall": recall_score(actual >= 2, predicted >= 2, zero_division=0),
            # Accuracy on the hard cases: hours when the level changes.
            "change_accuracy": float((predicted == actual)[changed].mean())
                               if changed.any() else 0.0,
            "confusion": confusion_matrix(actual, predicted, labels=LEVELS).tolist(),
        }


class PersistencePredictor(Predictor):
    """Baseline 1: the next hour will be the same as this hour."""

    name = "Persistence"

    def _fit(self, data):
        pass

    def _predict(self, data):
        return data["level_now"]


class HistoricalProfilePredictor(Predictor):
    """Baseline 2: the usual level for this road, hour and day type."""

    name = "Historical profile"
    _keys = ["segment_id", "hour", "is_weekend"]

    def _fit(self, data):
        self._table = data.groupby(self._keys)["target"].agg(lambda s: s.mode().iloc[0])

    def _predict(self, data):
        keys = pd.MultiIndex.from_frame(data[self._keys])
        return self._table.reindex(keys).fillna(0).to_numpy()


class SklearnPredictor(Predictor):
    """Shared code for scikit-learn classifiers; subclasses only build the estimator."""

    features = FEATURES

    def __init__(self):
        super().__init__()
        self._estimator = self._build()

    @abstractmethod
    def _build(self): ...

    def _fit(self, data):
        self._estimator.fit(data[self.features], data["target"].astype(int))

    def _predict(self, data):
        return self._estimator.predict(data[self.features])

    @require_trained
    def predict_with_confidence(self, data):
        proba = self._estimator.predict_proba(data[self.features])
        return self._estimator.classes_[proba.argmax(axis=1)], proba.max(axis=1)


class RandomForestPredictor(SklearnPredictor):
    name = "Random forest"

    def _build(self):
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                      class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=42)

    def feature_importance(self) -> pd.Series:
        return pd.Series(self._estimator.feature_importances_, index=self.features).sort_values()


class ManualInputPredictor(RandomForestPredictor):
    """Random forest that needs only what a person can enter in the dashboard form."""

    name = "Random forest (typed input)"
    features = MANUAL_FEATURES


class GradientBoostingPredictor(SklearnPredictor):
    name = "Gradient boosting"

    def _build(self):
        return HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1,
                                              l2_regularization=1.0, early_stopping=False,
                                              class_weight="balanced", random_state=42)

    def _fit(self, data):
        # On a dataset this small, thread overhead makes many threads slower than one.
        with threadpool_limits(limits=1):
            super()._fit(data)


ALL_PREDICTORS = (PersistencePredictor, HistoricalProfilePredictor,
                  RandomForestPredictor, GradientBoostingPredictor)
