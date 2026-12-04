"""Single-return synthetic perturbations. Row provenance supports paired analysis."""

import numpy as np


def corrupt(points, settings, seed, max_range=60.0):
    p = np.asarray(points)
    if p.ndim != 2 or p.shape[1] != 4 or not np.isfinite(p).all():
        raise ValueError("Expected finite N x 4 XYZI")
    if not np.issubdtype(p.dtype, np.floating) or max_range <= 0:
        raise ValueError("Expected floating-point returns and positive range")
    if np.any((p[:, 3] < 0) | (p[:, 3] > 1)):
        raise ValueError("Intensity must lie in [0,1]")
    alpha, dropout, sigma, scatter = (
        settings[k] for k in ("alpha", "dropout", "sigma", "scatter")
    )
    if (
        not np.isfinite([alpha, dropout, sigma, scatter]).all()
        or min(alpha, sigma) < 0
        or not (0 <= dropout <= 1 and 0 <= scatter <= 1)
    ):
        raise ValueError("Invalid rain parameters")
    out = p.copy()
    rng = np.random.default_rng(seed)
    r = np.linalg.norm(p[:, :3], axis=1)
    if np.any(r <= 0) or np.any(r > max_range + 1e-4):
        raise ValueError("Return outside sensor range")
    out[:, 3] *= np.exp(-2 * alpha * r)
    probability = np.clip(
        dropout * (0.55 * r / max_range + 0.45 * (1 - out[:, 3])), 0, 1
    )
    keep = rng.random(len(p)) >= probability
    new_r = (
        np.clip(r + rng.normal(0, sigma, len(r)), 1e-5, max_range)
        if sigma
        else r.copy()
    )
    false = (rng.random(len(p)) < scatter) & (r > 0.5)
    new_r[false] = rng.uniform(0.25, r[false] * 0.98)
    out[false, 3] = rng.uniform(0.01, 0.12, false.sum())
    out[:, :3] *= (new_r / r)[:, None]
    selected = keep | false
    return out[selected], np.flatnonzero(selected), false[selected]
