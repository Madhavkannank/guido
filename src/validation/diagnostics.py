"""
Prediction quality diagnostics for GUIDO evaluation pipelines.

Detects failure modes observed in historical artifacts without requiring
heavyweight optional dependencies (uses only stdlib + NumPy):
  - Constant-predictor collapse (near-zero probability variance)
  - Underpowered splits (too few positive or negative events for stable AUROC)
  - Exact confusion-matrix counts (TP, TN, FP, FN) alongside predicted probabilities
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


def diagnose_predictions(
    y_true: Any,
    y_prob: Any,
    y_pred: Optional[Any] = None,
    threshold: float = 0.5,
    min_events: int = 20,
    collapse_std_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Compute confusion counts and flag prediction-collapse or low-event issues."""
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()

    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true has {yt.shape[0]} items, y_prob has {yp.shape[0]}"
        )
    if yt.size == 0:
        raise ValueError("Cannot diagnose empty prediction arrays.")

    finite_mask = np.isfinite(yp)
    n_non_finite = int((~finite_mask).sum())
    if y_pred is None:
        pred = (np.where(finite_mask, yp, 0.0) >= threshold).astype(int)
    else:
        pred = np.asarray(y_pred, dtype=int).ravel()
        if pred.shape[0] != yt.shape[0]:
            raise ValueError(
                f"Length mismatch: y_true has {yt.shape[0]} items, y_pred has {pred.shape[0]}"
            )

    n_samples = int(yt.size)
    n_events = int((yt == 1).sum())
    n_non_events = int((yt == 0).sum())

    tp = int(((yt == 1) & (pred == 1)).sum())
    tn = int(((yt == 0) & (pred == 0)).sum())
    fp = int(((yt == 0) & (pred == 1)).sum())
    fn = int(((yt == 1) & (pred == 0)).sum())

    valid_probs = yp[finite_mask]
    if valid_probs.size > 0:
        prob_std = float(np.std(valid_probs))
        prob_min = float(np.min(valid_probs))
        prob_max = float(np.max(valid_probs))
        unique_probs = int(np.unique(np.round(valid_probs, 6)).size)
    else:
        prob_std = 0.0
        prob_min = float("nan")
        prob_max = float("nan")
        unique_probs = 0

    constant_collapse = bool(valid_probs.size == 0 or prob_std < collapse_std_tol)
    single_class_pred = bool(int(np.unique(pred).size) < 2)
    underpowered = bool(n_events < min_events or n_non_events < min_events)

    warnings: List[str] = []
    if n_non_finite > 0:
        warnings.append(f"{n_non_finite} non-finite probability values detected.")
    if constant_collapse:
        warnings.append(
            f"Constant-predictor collapse detected (prob std={prob_std:.2e} < {collapse_std_tol:.0e})."
        )
    elif single_class_pred:
        warnings.append(
            f"All predicted classes are identical at threshold={threshold:.2f}."
        )
    if underpowered:
        warnings.append(
            f"Underpowered split (events={n_events}, non_events={n_non_events}, min_events={min_events}); "
            "AUROC may be unstable."
        )

    return {
        "n_samples": n_samples,
        "n_events": n_events,
        "n_non_events": n_non_events,
        "threshold": float(threshold),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "prob_std": round(prob_std, 6),
        "prob_min": round(prob_min, 6) if np.isfinite(prob_min) else None,
        "prob_max": round(prob_max, 6) if np.isfinite(prob_max) else None,
        "unique_probs": unique_probs,
        "constant_prediction_collapse": constant_collapse,
        "single_class_prediction": single_class_pred,
        "underpowered_events": underpowered,
        "warnings": warnings,
    }
