"""Glycaemic outcome metrics computed from a true-BG trace (mg/dL)."""
from __future__ import annotations

import numpy as np

from .env import magni_risk


def glycaemic_metrics(bg: np.ndarray) -> dict[str, float]:
    bg = np.asarray(bg, dtype=float)
    risks = np.array([magni_risk(b) for b in bg])
    fbg = 1.509 * (np.log(np.maximum(bg, 1.0)) ** 1.084 - 5.381)
    return {
        "tir_70_180": float(np.mean((bg >= 70) & (bg <= 180)) * 100),
        "tbr_70": float(np.mean(bg < 70) * 100),
        "tbr_54": float(np.mean(bg < 54) * 100),
        "tar_180": float(np.mean(bg > 180) * 100),
        "tar_250": float(np.mean(bg > 250) * 100),
        "mean_bg": float(np.mean(bg)),
        "cv_bg": float(np.std(bg) / np.mean(bg) * 100),
        "lbgi": float(np.mean(10 * np.minimum(fbg, 0) ** 2)),
        "hbgi": float(np.mean(10 * np.maximum(fbg, 0) ** 2)),
        "mean_risk": float(np.mean(risks)),
    }
