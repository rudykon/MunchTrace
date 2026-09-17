from __future__ import annotations

import numpy as np
import pandas as pd


class PPGQualityFusion:
    """Placeholder interface for future PPG quality-aware fusion."""

    def apply(self, probs: np.ndarray, frame_df: pd.DataFrame) -> np.ndarray:
        if "ppg_quality" not in frame_df.columns:
            return probs
        q = frame_df["ppg_quality"].astype(float).clip(0.0, 1.0).to_numpy()
        return probs * q
