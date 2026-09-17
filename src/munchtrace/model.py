from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


@dataclass
class FrameClassifier:
    feature_cols: list[str]
    seed: int
    model: LogisticRegression | None = None

    def fit(self, df: pd.DataFrame, label_col: str) -> None:
        model = LogisticRegression(max_iter=300, random_state=self.seed)
        model.fit(df[self.feature_cols], df[label_col].astype(int))
        self.model = model

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        return self.model.predict_proba(df[self.feature_cols])[:, 1]
