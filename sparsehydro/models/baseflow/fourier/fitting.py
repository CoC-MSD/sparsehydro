"""Fit Fourier seasonality coefficients from dry-weather flow."""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd

from .seasonality import FourierSeasonalPattern, Seasonality


def fit_fourier_seasonalities(
    datetimes, flow_cfs, seasonalities: list[Seasonality] | tuple[Seasonality, ...], *,
    trend_cfs: np.ndarray | None = None, max_iterations: int = 200, tolerance: float = 1e-10,
) -> FourierSeasonalPattern:
    """MAP fit of the seasonalities on (training dry-weather) flow.

    With ``trend_cfs=None`` the trend is a flat, unpenalized intercept ``m``;
    otherwise the given trend ``T(t)`` is the level. The model is
    ``y = T (1 + X_mult b) + X_add b + e`` on absmax-scaled flow.
    """
    t = pd.DatetimeIndex(datetimes)
    q = np.asarray(flow_cfs, dtype=float)
    if len(t) != len(q) or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("Fourier fitting needs aligned, finite flow and timestamps")
    if not seasonalities:
        raise ValueError("Enable at least one seasonality")
    y_scale = float(np.abs(q).max()) or 1.0
    y = q / y_scale
    flat = trend_cfs is None
    trend = None if flat else np.asarray(trend_cfs, dtype=float) / y_scale
    if trend is not None and (trend.shape != q.shape or not np.isfinite(trend).all()):
        raise ValueError("trend_cfs must be finite and aligned with the flow")

    blocks, multiplicative, prior = [np.ones((len(q), 1))], [False], [np.inf]
    for s in seasonalities:
        x = s.features(t)
        if s.mode == "multiplicative" and not flat:
            x = x * trend[:, None]
        blocks.append(x)
        multiplicative += [s.mode == "multiplicative"] * x.shape[1]
        prior += [s.prior_scale] * x.shape[1]
    z = np.hstack(blocks)
    target = y if flat else y - trend
    gram, moment, total = z.T @ z, z.T @ target, float(target @ target)
    multiplicative, penalty = np.asarray(multiplicative), 1 / np.square(prior)

    # Flat multiplicative columns are m * X; alternate m, sigma and the ridge solve.
    level = float(y.mean()) if flat else 1.0
    sigma2 = float(np.var(target)) or 1e-12
    beta = np.zeros(z.shape[1])
    for _ in range(max_iterations):
        d = np.where(multiplicative & flat, level, 1.0)
        a = gram * np.outer(d, d) + sigma2 * np.diag(penalty)
        b = d * moment
        new = np.linalg.solve(a, b)
        rss = max(total - 2 * new @ b + new @ (gram * np.outer(d, d)) @ new, 1e-300)
        sigma2_new = rss / len(q)
        converged = (np.max(np.abs(new - beta)) <= tolerance * max(1.0, np.max(np.abs(new)))
                     and abs(sigma2_new - sigma2) <= tolerance * sigma2)
        beta, sigma2 = new, sigma2_new
        if flat:
            level = float(beta[0])
        if converged:
            break
    else:
        warnings.warn("Fourier MAP fit did not fully converge; inspect the seasonal settings", stacklevel=2)

    fitted, start = [], 1
    for s in seasonalities:
        coefficients = beta[start:start + 2 * s.fourier_order]
        start += 2 * s.fourier_order
        fitted.append(replace(s, coefficients=tuple(
            coefficients if s.mode == "multiplicative" else coefficients * y_scale)))
    return FourierSeasonalPattern(tuple(fitted), "flat" if flat else "rolling", y_scale)
