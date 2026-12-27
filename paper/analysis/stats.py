"""Small statistics helpers for the paper. Shares are fractions (0-1) unless a name says otherwise."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import pandas as pd

Z = 1.96


def wilson(k: float, n: float) -> Tuple[float, float]:
    """95% Wilson score interval for k of n."""
    if n == 0:
        return math.nan, math.nan
    p, d = k / n, 1 + Z * Z / n
    centre, half = (p + Z * Z / (2 * n)) / d, Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return centre - half, centre + half


def hhi(counts: Iterable[float]) -> float:
    """Herfindahl-Hirschman index on the 0-10,000 scale."""
    counts = list(counts)
    total = sum(counts)
    return sum((100 * c / total) ** 2 for c in counts)


def log_rr_ci(k1: float, n1: float, k0: float, n0: float) -> Tuple[float, float, float]:
    """Risk ratio (k1/n1)/(k0/n0) with a 95% log-normal interval."""
    rr = (k1 / n1) / (k0 / n0)
    se = math.sqrt(1 / k1 - 1 / n1 + 1 / k0 - 1 / n0)
    return rr, math.exp(math.log(rr) - Z * se), math.exp(math.log(rr) + Z * se)


def weighted_rr(w1: Iterable[float], n1: float, w0: Iterable[float], n0: float) -> Tuple[float, float, float]:
    """Rate ratio when each event carries a weight (fractional country credit)."""
    w1, w0 = list(w1), list(w0)
    rr = (sum(w1) / n1) / (sum(w0) / n0)
    se = math.sqrt(sum(w * w for w in w1) / sum(w1) ** 2 + sum(w * w for w in w0) / sum(w0) ** 2)
    return rr, math.exp(math.log(rr) - Z * se), math.exp(math.log(rr) + Z * se)


def standardised_rr(df: pd.DataFrame) -> Tuple[float, float, float]:
    """Directly standardised rate ratio over strata (rows: k1, n1, k0, n0), weights = pooled stratum size.

    Strata missing from either group carry no information about the ratio and are dropped.
    """
    d = df[(df.n1 > 0) & (df.n0 > 0)]
    w = (d.n1 + d.n0) / (d.n1 + d.n0).sum()
    p1, p0 = d.k1 / d.n1, d.k0 / d.n0
    r1, r0 = float((w * p1).sum()), float((w * p0).sum())
    v1, v0 = float((w**2 * p1 * (1 - p1) / d.n1).sum()), float((w**2 * p0 * (1 - p0) / d.n0).sum())
    rr, se = r1 / r0, math.sqrt(v1 / r1**2 + v0 / r0**2)
    return rr, math.exp(math.log(rr) - Z * se), math.exp(math.log(rr) + Z * se)


def share_table(df: pd.DataFrame, by: str = "vendor") -> pd.DataFrame:
    """Papers naming each vendor, and their share of the papers naming any vendor. A vendor counts once per paper,
    so shares can add to more than 1 when papers name several."""
    pairs = df.dropna(subset=[by]).drop_duplicates(["work_id", by])
    n = pairs.work_id.nunique()
    out = pairs.groupby(by).size().rename("papers").sort_values(ascending=False).to_frame()
    out["share"], out["n"] = out.papers / n, n
    return out


def mix_adjusted_share(home: pd.DataFrame, away: pd.DataFrame, min_away: int = 30) -> Tuple[float, float]:
    """Share at home, and the share expected if the home country bought its own mix of instrument classes (`c`) but
    chose vendors as everyone else does. Frames have c, k (domestic-vendor papers), n (all vendor papers); classes with
    fewer than min_away observations elsewhere are dropped from both."""
    d = home.merge(away, on="c", suffixes=("_h", "_a"))
    d = d[d.n_a >= min_away]
    w = d.n_h / d.n_h.sum()
    return float(d.k_h.sum() / d.n_h.sum()), float((w * d.k_a / d.n_a).sum())
