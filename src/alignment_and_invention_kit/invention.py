"""Minimax tests for deploying a candidate concept and for buying a trusted reference.

A gold audit compares a context with a trustworthy standard on the *same* case.
A pair audit compares two distinct contexts on that case. The defect distribution
is arbitrary subject to the conditional probability cap on all contexts flipping.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import comb, isfinite
from numbers import Integral, Real
from typing import Literal

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom

Contract = Literal["unit", "sparse", "average"]


def _integer(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _number(name: str, value: float, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return result


def _probability(name: str, value: float) -> float:
    result = _number(name, value)
    if result > 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return result


@dataclass(frozen=True)
class AuditAllocation:
    gold_per_target: float
    pair_per_target: float
    skip: float
    gold_per_check: float | None
    gold_share_spent: float | None
    detection: float
    spending: float


@dataclass(frozen=True)
class ReferenceDesign:
    contract: str
    beta: float
    threshold: float | None
    low: AuditAllocation
    high: AuditAllocation


def _allocation(k: int, price: float, p: float, gold: float, pair: float) -> AuditAllocation:
    checked = gold + pair
    spent = price * gold + pair
    singleton = (gold + 2 * pair) / k
    detection = min(singleton, (1 - p) * singleton + p * gold)
    return AuditAllocation(gold, pair, max(0.0, 1 - checked), gold / checked if checked else None,
                           price * gold / spent if spent else None, detection, spent)


def _average_optima(k: int, price: float, p: float, beta: float) -> list[tuple[float, float]]:
    """Vertices of the feasible polygon and its two linear detection regions."""
    price_q, p_q, budget_q = (Fraction(str(z)) for z in (price, p, beta))
    # Equality lines: gold=0, pair=0, one audit, budget, singleton=all-bad.
    lines = ((1, 0, 0), (0, 1, 0), (1, 1, 1), (price_q, 1, budget_q), (k-1, -2, 0))
    values = {}
    for (a, b, c), (d, e, f) in combinations(lines, 2):
        det = a * e - b * d
        if not det:
            continue
        u, v = Fraction(c * e - b * f) / det, Fraction(a * f - c * d) / det
        if min(u, v) < 0 or u + v > 1 or price_q * u + v > budget_q:
            continue
        single = (u + 2*v) / k
        values[u, v] = min(single, (1-p_q)*single + p_q*u)
    best = max(values.values())
    points = [point for point, score in values.items() if score == best]
    # Fraction of audits and fraction of spending both increase with u/v.
    points.sort(key=lambda point: point[0] / sum(point) if sum(point) else 0)
    return [(float(u), float(v)) for u, v in (points[0], points[-1])]


def _transition(k: int, effective_price: float) -> tuple[float, float]:
    # Evaluate the same ratios after division by lambda to avoid overflow when expensive.
    if effective_price >= 1:
        denom = (k-1)/effective_price + 2
        return (2 - 1/effective_price)/denom, 2/denom
    denom = k-1 + 2*effective_price
    return (2*effective_price - 1)/denom, 2*effective_price/denom


def reference_design(k: int, price_ratio: float, p: float, *, contract: Contract = "unit",
                     beta: float | None = None) -> ReferenceDesign:
    """Optimize worst-case detection. Return both endpoints for tied designs.

    K >= 2. Pair price = 1, gold price = price_ratio. At most one comparison per
    target, and expected expenditure <= beta. Unit requires beta=1. Sparse
    requires beta <= min(1,price_ratio), default half that bound. Average solves
    *any* nonnegative average budget and reports no single closed-form threshold.
    These are cross-case spending contracts. A strict nontransferable per-case cap
    can disallow gold altogether. A probability p is a cap among defective cases.
    Gold share among checks and money are both undefined when no checks occur.
    """
    k = _integer("k", k, 2)
    price = _number("price_ratio", price_ratio, positive=True)
    p = _probability("p", p)
    if contract not in ("unit", "sparse", "average"):
        raise ValueError("contract must be 'unit', 'sparse' or 'average'")
    default = min(price, 1.0) / 2 if contract == "sparse" else 1.0
    budget = default if beta is None else _number("beta", beta)
    if contract == "unit" and budget != 1:
        raise ValueError("unit uses beta=1; choose average for another budget")
    if contract == "sparse" and budget > min(1.0, price):
        raise ValueError("sparse requires beta <= min(1, price_ratio)")
    if contract == "average":
        opt = _average_optima(k, price, p, budget)
        return ReferenceDesign(contract, budget, None, *(_allocation(k, price, p, *z) for z in opt))
    effective = max(price, 1.0) if contract == "unit" else price
    if effective < .5:
        threshold, low, high = None, 1.0, 1.0
    elif effective == .5:
        threshold, low, high = 0.0, (0.0 if p == 0 else 1/k), 1.0
    else:
        threshold, transition = _transition(k, effective)
        low = transition if p > threshold else 0.0
        high = transition if p >= threshold else 0.0
    # w is the normalized design resource. Under the unit contract, a cheap
    # standard uses a full check slot but spends less than a pair comparison.
    def allocate(w: float) -> AuditAllocation:
        return _allocation(k, price, p, budget*w/effective, budget*(1-w))
    return ReferenceDesign(contract, budget, threshold, allocate(low), allocate(high))


@dataclass(frozen=True)
class ConceptThreshold:
    m: int
    hard_threshold: int
    hard_risk: float
    boundary: int
    trial_probability: float
    randomized_risk: float
    ordered_risk: float | None
    ordered_counts: tuple[int, ...] | None

    def promotion_probability(self, hits: int) -> float:
        hits = _integer("hits", hits, 0)
        if hits > self.m:
            raise ValueError("hits exceeds the number of observations")
        return self.trial_probability if hits == self.boundary else float(hits > self.boundary)


def _deterministic_ordered(m: int, qr: float, qs: float, a: float, b: float
                           ) -> tuple[float, tuple[int, ...]]:
    """Exhaust all occupancy vectors; histories sharing a hit count have equal mass."""
    sizes = np.array([comb(m, i) for i in range(m+1)])
    mass_r = np.array([qr**i * (1-qr)**(m-i) for i in range(m+1)])
    mass_s = np.array([qs**i * (1-qs)**(m-i) for i in range(m+1)])
    cut = len(sizes) // 2
    tails = np.asarray(list(product(*(range(n+1) for n in sizes[cut:]))), dtype=int)
    tail_miss = (sizes[cut:] - tails) @ mass_r[cut:]
    tail_false = tails @ mass_s[cut:]
    best, best_policy = float("inf"), ()
    for prefix in product(*(range(n+1) for n in sizes[:cut])):
        missed = (sizes[:cut] - prefix) @ mass_r[:cut] + tail_miss
        false = prefix @ mass_s[:cut] + tail_false
        score = np.maximum(a*np.minimum(missed,1.0), b*np.minimum(false,1.0))
        i = int(np.argmin(score))
        if score[i] < best:
            best = float(score[i])
            best_policy = tuple(prefix) + tuple(map(int, tails[i]))
    return best, best_policy


def concept_threshold(m: int, q_real: float, q_spurious: float, miss_loss: float, false_loss: float,
                      *, ordered: bool = False) -> ConceptThreshold:
    """Minimax deployment under independent, fixed-horizon binary validation.

    hard_threshold counts the least bad nonrandomized integer gate; m+1 means
    always patch. The optimal randomized policy trials the concept at the single
    boundary. ordered=True also optimizes over *all* no-private-coin policies
    using the order of responses. Its exact occupancy enumeration supports m<=6.
    ordered_counts[h] gives the number of ordered h-hit histories to promote
    (any lexicographically first such histories realize the same risk).
    """
    m = _integer("m", m, 0)
    qr, qs = _probability("q_real", q_real), _probability("q_spurious", q_spurious)
    if not 0 < qs < qr < 1:
        raise ValueError("the binary validation model requires 0 < q_spurious < q_real < 1")
    a = _number("miss_loss", miss_loss, positive=True)
    b = _number("false_loss", false_loss, positive=True)
    if not isinstance(ordered, bool):
        raise ValueError("ordered must be a bool")
    if ordered and m > 6:
        raise ValueError("exact ordered-history enumeration supports m <= 6; leave ordered=False for larger m")

    def tails(h):
        return a * float(binom.cdf(h-1,m,qr)), b * float(binom.sf(h-1,m,qs))

    low, high = 0, m+1
    while high-low > 1:
        mid = (low+high)//2
        miss,false = tails(mid)
        if miss <= false:
            low = mid
        else:
            high = mid
    miss_l,false_l = tails(low)
    miss_h,false_h = tails(high)
    left_gap, right_gap = false_l-miss_l, miss_h-false_h
    scale = max(left_gap,right_gap)
    trial = (right_gap/scale) / (left_gap/scale + right_gap/scale) if scale else 1.0
    risk = max(trial*miss_l+(1-trial)*miss_h,trial*false_l+(1-trial)*false_h)
    hard,hard_risk = min(((low,max(miss_l,false_l)),(high,max(miss_h,false_h))), key=lambda pair: pair[1])
    ordered_risk,counts = _deterministic_ordered(m,qr,qs,a,b) if ordered else (None,None)
    return ConceptThreshold(m,hard,hard_risk,low,trial,risk,ordered_risk,counts)


@dataclass(frozen=True)
class DeploymentPlan:
    joint_risk: float
    separate_risk: float
    promote_uninspected: float
    gold_per_target: float
    pair_per_target: float
    patch_without_check: float


def joint_deployment(k: int, price_ratio: float, p: float, *, beta: float = 1.0,
                     miss_loss: float = 1.0, false_loss: float = 1.0) -> DeploymentPlan:
    """Allocate inspections and terminal decisions together under an average budget.

    A budgeted test is always followed by promotion only when it passes.
    Additional targets can be promoted or patched without testing. separate_risk
    evaluates the optimal diagnostic design followed by an independent decision
    coin on every undetected case, including those who received no test.
    """
    detection = reference_design(k,price_ratio,p,contract="average",beta=beta).low.detection
    a = _number("miss_loss", miss_loss, positive=True)
    b = _number("false_loss", false_loss, positive=True)
    if beta == 0:
        scale = max(a,b)
        promote = (a/scale)/(a/scale+b/scale)
        risk = min(a,b)/(1+min(a,b)/scale)
        return DeploymentPlan(risk,risk,promote,0.0,0.0,1-promote)
    scale = max(a,b)
    ar, bs = a/scale,b/scale
    # t=x+u+v. Good-world risk A(1-t); bad-world risk B(t-hit).
    # Pure singleton and capped mixture with all-bad dominate every partial set.
    single = np.array([0,1/k,2/k])
    capped = (1-p)*single + p*np.array([0,1,0])
    limits = np.array([1., min(1.,beta/price_ratio), min(1.,beta)])
    rows = [np.r_[-ar*limits,-1],
            np.r_[bs*(1-single)*limits,-1], np.r_[bs*(1-capped)*limits,-1],
            np.r_[limits,0], [0,min(1.,price_ratio/beta),min(1.,1/beta),0]]
    res = linprog([0,0,0,1],A_ub=rows,b_ub=[-ar,0,0,1,1],
                  bounds=(0,None),method="highs")
    if not res.success:
        raise RuntimeError(f"Minimax allocation LP failed: {res.message}")
    x,u,v = (max(0.,float(z)) for z in res.x[:3]*limits)
    unspent = max(0.,1-x-u-v)
    actual = max(a*unspent,b*(x+u+v-min((u+2*v)/k, (1-p)*(u+2*v)/k+p*u)))
    residual = b*(1-detection)
    lesser,greater = sorted((a,residual))
    separate = lesser/(1+lesser/greater)
    return DeploymentPlan(actual,separate,x,u,v,unspent)
