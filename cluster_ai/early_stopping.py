"""Deterministic patience-based early stopping for training loops."""
from __future__ import annotations

import math


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 0.0):
        if type(patience) is not int or patience < 1:
            raise ValueError("patience must be a positive integer.")
        if isinstance(min_delta, bool) or not isinstance(min_delta, (int, float)):
            raise ValueError("min_delta must be a finite non-negative number.")
        if not math.isfinite(float(min_delta)) or min_delta < 0:
            raise ValueError("min_delta must be a finite non-negative number.")
        self.patience = patience
        self.min_delta = float(min_delta)
        self.best = math.inf
        self.bad_evaluations = 0
        self.stopped = False

    def update(self, metric: float) -> bool:
        if isinstance(metric, bool) or not isinstance(metric, (int, float)):
            raise ValueError("metric must be a finite number.")
        value = float(metric)
        if not math.isfinite(value):
            raise ValueError("metric must be a finite number.")
        if self.stopped:
            return True
        if value < self.best - self.min_delta:
            self.best = value
            self.bad_evaluations = 0
            return False
        self.bad_evaluations += 1
        if self.bad_evaluations >= self.patience:
            self.stopped = True
        return self.stopped
