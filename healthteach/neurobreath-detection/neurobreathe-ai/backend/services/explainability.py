from typing import Any, Dict, List, Sequence

import numpy as np


def get_global_feature_importance(model: Any, feature_names: Sequence[str], limit: int = 5) -> List[Dict[str, Any]]:
    importances = np.asarray(model.feature_importances_, dtype=float)
    if importances.ndim != 1 or len(importances) != len(feature_names):
        raise RuntimeError("Model feature importance does not match the configured feature order.")

    total = float(importances.sum())
    if total <= 0:
        return []

    ranked_indices = np.argsort(importances)[::-1]
    return [
        {
            "feature": str(feature_names[index]),
            "importance": round(float(importances[index] / total), 6)
        }
        for index in ranked_indices[:limit]
        if importances[index] > 0
    ]
