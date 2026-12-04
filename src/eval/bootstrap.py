"""Bootstrap Confidence Interval (95% CI) Calculator for Benchmark Metrics."""

from __future__ import annotations
import numpy as np
from typing import Dict, List, Tuple


def calculate_bootstrap_ci(
    matches: List[bool | int],
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Calculate empirical bootstrap confidence interval on binary accuracy metrics.
    
    Args:
        matches: List of binary outcomes (1 for correct/match, 0 for incorrect).
        n_bootstrap: Number of bootstrap iterations.
        confidence_level: Desired coverage (default 0.95 for 95% CI).
        seed: Random seed for reproducibility.
        
    Returns:
        Dict containing mean, lower_bound, upper_bound, and std_error.
    """
    if not matches:
        return {"mean": 0.0, "lower_bound": 0.0, "upper_bound": 0.0, "std_error": 0.0}

    arr = np.array(matches, dtype=np.float32)
    n = len(arr)
    rng = np.random.default_rng(seed)

    # Generate bootstrap sample indices of shape (n_bootstrap, n)
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    bootstrap_means = np.mean(arr[indices], axis=1)

    alpha = 1.0 - confidence_level
    lower_pct = (alpha / 2.0) * 100
    upper_pct = (1.0 - (alpha / 2.0)) * 100

    lower_bound = float(np.percentile(bootstrap_means, lower_pct))
    upper_bound = float(np.percentile(bootstrap_means, upper_pct))
    mean_val = float(np.mean(arr))
    std_error = float(np.std(bootstrap_means))

    return {
        "mean": round(mean_val, 4),
        "lower_bound": round(lower_bound, 4),
        "upper_bound": round(upper_bound, 4),
        "std_error": round(std_error, 4),
        "ci_string": f"{mean_val * 100:.1f}% [95% CI: {lower_bound * 100:.1f}% – {upper_bound * 100:.1f}%]",
    }
