"""Cost-model parameter calibration."""

import numpy as np


def fit(rows):
    """Fit max(compute, memory) + launch + wave overhead to profiler µs."""
    x = np.asarray([row["features"] for row in rows], dtype=float)
    y = np.asarray([row["profile_us"] for row in rows], dtype=float)
    if len(y) < 8 or x.shape != (len(y), 4) or not np.isfinite(x).all() or not np.isfinite(y).all() or min(y) <= 0:
        raise ValueError("need at least eight finite, positive profiler samples")

    # Sweep effective compute/bandwidth ratios, then fit three nonnegative
    # terms. Relative residuals keep large training shapes from dominating.
    typical = np.maximum(np.median(x[:, :2], axis=0), 1e-12)
    best = None
    for ratio in np.geomspace(0.02, 50, 81):
        compute, memory = ratio / typical[0], 1 / typical[1]
        bound = np.maximum(x[:, 0] * compute, x[:, 1] * memory)
        design = np.column_stack((bound, x[:, 2], x[:, 3])) / y[:, None]
        for mask in range(1, 8):
            active = [i for i in range(3) if mask & (1 << i)]
            weights = np.zeros(3)
            weights[active] = np.linalg.lstsq(design[:, active], np.ones(len(y)), rcond=None)[0]
            if np.any(weights < 0):
                continue
            error = float(np.mean((design @ weights - 1) ** 2))
            coeffs = (weights[0] * compute, weights[0] * memory, weights[1], weights[2])
            if best is None or error < best[0]:
                best = (error, tuple(map(float, coeffs)))
    return best[1]
