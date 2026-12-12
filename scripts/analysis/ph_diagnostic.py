"""Score test for a time-varying coefficient in a one-predictor Cox model."""

import numpy as np
from scipy.stats import norm


def log_time_score_test(strata, x, times, beta):
    """Test x times log(event time), with Breslow ties and a common beta.

    The strata are the descending-time risk-set indices from prepare_strata_index.
    The time multiplier is shared by every person at risk at that event time.
    Projecting out the fitted constant coefficient gives the efficient information.
    """
    x = np.asarray(x, dtype=float)
    times = np.asarray(times, dtype=float)
    if x.ndim != 1 or times.shape != x.shape:
        raise ValueError("Expected one time and one score per patient")
    if not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError("Log-time tests require positive, finite follow-up")
    if not np.isfinite(beta) or not np.isfinite(x).all():
        return np.nan, np.nan

    blocks = []
    for order, starts, ends, deaths, status in strata:
        values = x[order]
        eta = beta * values
        weights = np.exp(eta - eta.max())
        mass = weights.cumsum()[ends]
        mean = (weights * values).cumsum()[ends] / mass
        second = (weights * values**2).cumsum()[ends] / mass
        observed = (values * status).cumsum()
        total = observed[ends] - np.r_[0.0, observed][starts]
        residual = total - deaths * mean
        information = deaths * np.maximum(second - mean**2, 0.0)
        blocks.append((np.log(times[order[ends]]), residual, information))
    if not blocks:
        return np.nan, np.nan
    log_t, residual, info = (np.concatenate(v) for v in zip(*blocks))
    if info.sum() <= 0:
        return np.nan, np.nan
    centered = log_t - np.average(log_t, weights=info)
    variance = info @ centered**2
    if variance <= 0:
        return np.nan, np.nan
    z = float(centered @ residual / np.sqrt(variance))
    return z, float(2 * norm.sf(abs(z)))
