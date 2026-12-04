"""Decision and retrieval rules from *Alignment Without a Dictionary*."""
from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from math import exp, fsum, isclose, isfinite, log, log1p
from numbers import Integral, Real

import numpy as np


def _number(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _probability(value: Real, name: str) -> float:
    value = _number(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


@dataclass(frozen=True)
class QuotaPlan:
    """An optimal adjacent mixture and the range of equally optimal mean quotas."""
    wide_counts: tuple[int, ...]
    probabilities: tuple[float, ...]
    mean_wide: float
    open_fraction: float
    optimal_mean_interval: tuple[float, float]
    worst_loss: float
    inside_miss_loss: float
    outside_miss_loss: float


def _miss_chance(hit: float, attempts: int) -> float:
    if attempts == 0:
        return 1.0
    if hit == 1:
        return 0.0
    return exp(attempts * log1p(-hit))


def open_quota(
    budget: int,
    detail_hit: float,
    wide_hit: float,
    outside: float | Sequence[float],
    *,
    inside_loss: float = 1.0,
    outside_loss: float = 1.0,
) -> QuotaPlan:
    """Minimize worst expected loss over the specified outside-frequency interval.

    On the hypothetical all-miss path, allocate the returned number of wide
    questions with the returned probabilities. Remaining questions are detail
    probes. Independent informative hits resolve the target, and a single
    available fallback must attain both miss losses. Tests are prepaid.
    The mean counts the plan before observing replies, even if a hit ends it.
    Zero trials and hit rates 0 or 1 are supported by their finite-game values.
    When numerical ties occur, return the smallest optimal mean as the example.
    """
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    budget = int(budget)
    detail_hit = _probability(detail_hit, "detail_hit")
    wide_hit = _probability(wide_hit, "wide_hit")
    if isinstance(outside, Real):
        low = high = _probability(outside, "outside")
    else:
        try:
            low, high = outside
        except (TypeError, ValueError) as error:
            raise ValueError("outside must be a probability or (low, high)") from error
        low = _probability(low, "outside lower bound")
        high = _probability(high, "outside upper bound")
        if low > high:
            raise ValueError("outside lower bound exceeds upper bound")
    inside_loss = _number(inside_loss, "inside_loss")
    outside_loss = _number(outside_loss, "outside_loss")
    if min(inside_loss, outside_loss) <= 0:
        raise ValueError("miss losses must both be positive")

    scale = max(inside_loss, outside_loss)
    inside = [(inside_loss / scale) * _miss_chance(detail_hit, budget - m)
              for m in range(budget + 1)]
    beyond = [(outside_loss / scale) * _miss_chance(wide_hit, m)
              for m in range(budget + 1)]
    # Convex interpolation leaves only vertices and endpoint-risk crossings.
    candidates = [(m, 0.0) for m in range(budget + 1)]
    if low != high:
        for m in range(budget):
            left = inside[m] - beyond[m]
            right = inside[m + 1] - beyond[m + 1]
            if left < 0 < right:
                candidates.append((m, -left / (right - left)))
    scored = []
    for m, p in candidates:
        a, b = inside[m], beyond[m]
        if p:
            a = fsum(((1-p) * a, p * inside[m+1]))
            b = fsum(((1-p) * b, p * beyond[m+1]))
        risk = max(fsum(((1-e)*a, e*b)) for e in (low, high))
        scored.append((risk, m, p, a, b))
    best = min(row[0] for row in scored)
    ties = sorted((row for row in scored if isclose(row[0], best, rel_tol=2e-15, abs_tol=0)),
                  key=lambda row: row[1] + row[2])
    risk, m, p, a, b = ties[0]
    mean = m + p
    return QuotaPlan(
        wide_counts=(m, m+1) if p else (m,),
        probabilities=(1-p, p) if p else (1.0,),
        mean_wide=mean, open_fraction=mean/budget if budget else 0.0,
        optimal_mean_interval=(mean, ties[-1][1] + ties[-1][2]),
        worst_loss=risk * scale, inside_miss_loss=a * scale, outside_miss_loss=b * scale,
    )


@dataclass(frozen=True)
class CalibrationPlan:
    """One minimax route distribution and its excess over known-environment risk."""
    excess_loss: float
    detail_pair: float
    mixed_pair: float
    wide_pair: float
    skip: float
    parity_advantage: float
    effective_price: float


def paired_calibration(
    delta: float, c_detail: float = 0.0, c_wide: float = 0.0, *, contract: str = "fixed",
) -> CalibrationPlan:
    """Price missing same-case calibration in the two-environment XOR experiment.

    Both binary readings independently flip with probability delta. A same-kind
    pair reads *different* named probes. Prices are in units of one mistake.
    'fixed' requires two reads. 'optional' permits an immediate fair blind guess.
    Known-environment comparators obey the same contract and pay the same prices.
    A marginal error rate alone does not cover correlated flips.
    """
    delta = _probability(delta, "delta")
    if delta > 0.5:
        raise ValueError("delta must be at most 0.5 for this error-rate parameterization")
    d = _number(c_detail, "c_detail")
    w = _number(c_wide, "c_wide")
    if min(d, w) < 0:
        raise ValueError("probe prices must be nonnegative")
    if contract not in ("fixed", "optional"):
        raise ValueError("contract must be 'fixed' or 'optional'")
    g = (1 - 2*delta)**2 / 2
    h = abs(d-w) if contract == "fixed" else d+w
    if not isfinite(h):
        raise ValueError("combined probe price exceeds the floating-point range")
    # A balanced same-kind mixture, a cross-kind pair, and the cheap fallback.
    balance = mixed = fallback = 0.0
    if h >= g:
        loss, fallback = 0.0, 1.0
    elif h <= g / 3:
        loss, balance, mixed = g/3, 1/3, 2/3
    elif h <= g / 2:
        loss, mixed, fallback = (g-h)/2, .5, .5
    else:
        fallback = h/g
        mixed = 1 - fallback
        loss = h*mixed
    detail = wide = balance / 2
    skip = 0.0
    if contract == "optional":
        skip = fallback
    elif d <= w:
        detail += fallback
    else:
        wide += fallback
    return CalibrationPlan(loss, detail, mixed, wide, skip, g, h)


@dataclass(frozen=True)
class RetrievalResult:
    """Posterior mass per owner. Finite log mass preserves very small support."""
    probabilities: dict[Hashable, float]
    log_probabilities: dict[Hashable, float]
    abstained: bool


def _match_vector(values: Iterable[bool], size: int, name: str) -> np.ndarray:
    arr = np.asarray(tuple(values))
    if arr.shape != (size,) or arr.dtype.kind != "b":
        raise ValueError(f"{name} must contain one boolean per enrolled prototype")
    return arr


def soft_retrieve(
    owners: Sequence[Hashable],
    name_matches: Iterable[bool],
    field_matches: Iterable[Iterable[bool]] = (),
    background_probs: Iterable[float] = (),
    *,
    alpha: float,
) -> RetrievalResult:
    """Update empirical joint prototypes with the lexical-escape mixture.

    An owner may have multiple registered word/part prototypes. Each match vector
    is in the same prototype order. The name-matched prior weights its matching
    owners equally and then splits each owner's weight among matched prototypes.
    The open prior makes all registered owners equiprobable. A field yields
    likelihood (1-alpha)*match + alpha*background, with field probabilities
    supplied from independently calibrated observations. Fields multiply on a
    single prototype before summation over an owner. Empty hard support abstains.
    """
    alpha = _probability(alpha, "alpha")
    owners = tuple(owners)
    if not owners:
        raise ValueError("at least one enrolled prototype is required")
    try:
        totals = Counter(owners)
    except TypeError as error:
        raise ValueError("each owner must be hashable") from error
    name_hits = _match_vector(name_matches, len(owners), "name_matches")
    hits_by_owner = Counter(owner for owner, hit in zip(owners, name_hits) if hit)
    neg_inf = -float("inf")
    log_alpha = log(alpha) if alpha else neg_inf
    log_exact = log1p(-alpha) if alpha < 1 else neg_inf
    weights = []
    for owner, hit in zip(owners, name_hits):
        opened = log_alpha - log(len(totals)) - log(totals[owner])
        closed = log_exact - log(len(hits_by_owner)) - log(hits_by_owner[owner]) if hit else neg_inf
        weights.append(float(np.logaddexp(opened, closed)))
    weights = np.asarray(weights)
    for matches, background in zip(field_matches, background_probs, strict=True):
        mask = _match_vector(matches, len(owners), "field_matches")
        background = _probability(background, "background probability")
        if background == 0:
            raise ValueError("field background probabilities must be positive")
        noise = log_alpha + log(background)
        weights += np.where(mask, np.logaddexp(log_exact, noise), noise)
    owner_logs = dict.fromkeys(totals, neg_inf)
    for owner, weight in zip(owners, weights):
        owner_logs[owner] = float(np.logaddexp(owner_logs[owner], weight))
    normalizer = float(np.logaddexp.reduce(list(owner_logs.values())))
    if normalizer == neg_inf:
        return RetrievalResult(dict.fromkeys(totals, 0.0), owner_logs, True)
    normalized = {owner: weight-normalizer for owner, weight in owner_logs.items()}
    return RetrievalResult({owner: exp(weight) for owner, weight in normalized.items()}, normalized, False)
