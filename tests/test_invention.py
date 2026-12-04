"""Independent named-world LPs and ordered-history oracles for Paper 5's contracts."""
from itertools import combinations, product
from math import comb

import numpy as np
import pytest
from scipy.optimize import linprog

from alignment_and_invention_kit.invention import concept_threshold, joint_deployment, reference_design


def named_worlds(k, p, price):
    # 0 is the gold reference. Enumerate each named nonempty defective subset.
    pairs = list(combinations(range(k+1), 2))
    hit = np.array([[bool(mask & (1 << i) >> 1) ^ bool(mask & (1 << j) >> 1)
                     for i,j in pairs] for mask in range(1,2**k)], dtype=float)
    constraints = np.vstack((hit[:-1], (1-p)*hit[:-1] + p*hit[-1]))
    return constraints, np.array([price if i==0 else 1.0 for i,j in pairs])


def named_reference_lp(k, price, p, beta):
    hit, cost = named_worlds(k,p,price)
    n = len(cost)
    mat = np.vstack((np.column_stack((-hit,np.ones(len(hit)))),
                     np.r_[np.ones(n),0],np.r_[cost,0]))
    res = linprog(np.r_[np.zeros(n),-1], A_ub=mat,
                  b_ub=np.r_[np.zeros(len(hit)),1,beta],bounds=(0,None),method="highs")
    assert res.success
    return -res.fun


def named_deployment_lp(k, price, p, beta, a, b):
    hit, cost = named_worlds(k,p,price)
    # A separate pure policy per named pair and action on a passing audit.
    # Also admit audit+immediate patch (dominated), unaudited patch and promotion.
    n = len(cost)
    true_risk = np.r_[a,0,np.full(n,a),np.zeros(n)]
    defects = np.column_stack((np.zeros(len(hit)),np.full(len(hit),b),np.zeros_like(hit),b*(1-hit)))
    paid = np.r_[0,0,cost,cost]
    matrix = np.vstack((true_risk, defects))
    upper = np.vstack((np.column_stack((matrix,-np.ones(len(matrix)))), np.r_[paid,0]))
    res=linprog(np.r_[np.zeros(len(paid)),1], A_ub=upper,b_ub=np.r_[np.zeros(len(matrix)),beta],
                A_eq=[np.r_[np.ones(len(paid)),0]], b_eq=[1],bounds=(0,None),method="highs")
    assert res.success
    return res.fun


@pytest.mark.parametrize("k",[2,3,4,5,6,8])
@pytest.mark.parametrize("price",[.35,.5,.85,1.,1.75,3.])
def test_unit_and_sparse_match_full_labeled_detection_lp(k, price):
    for contract, budget in (("unit",1.),("sparse",min(price,1.)*.75)):
        threshold = reference_design(k,price,0,contract=contract,beta=budget).threshold
        for cap in (0,.15,1,threshold if threshold is not None else .65):
            design = reference_design(k,price,cap,contract=contract,beta=budget)
            expected = named_reference_lp(k,price,cap,budget)
            for alloc in (design.low,design.high):
                assert alloc.detection == pytest.approx(expected,abs=1e-12)
                assert alloc.spending <= budget+1e-12
                assert alloc.gold_per_target+alloc.pair_per_target+alloc.skip == pytest.approx(1)
            assert design.low.gold_share_spent <= design.high.gold_share_spent


def test_cheaper_standard_uses_less_cash_per_check():
    a = reference_design(4,.75,.6).low
    assert (a.gold_per_check,a.gold_share_spent,a.gold_per_target,a.spending) == pytest.approx((.4,1/3,.4,.9))


def test_different_purse_different_threshold():
    unit = reference_design(4,.75,.16)
    scant = reference_design(4,.75,.16,contract="sparse")
    assert (unit.threshold,scant.threshold) == pytest.approx((.2,1/9))
    assert unit.low.gold_per_target == 0 < scant.low.gold_per_target


@pytest.mark.parametrize("k",[3,4,5,6,8])
def test_exact_boundary_exposes_nonunique_share_and_mixed_designs(k):
    cap = 1/(k+1)
    d = reference_design(k,1.,cap)
    assert d.low.gold_per_check == 0
    assert d.high.gold_per_check == pytest.approx(2/(k+1))
    for f in (.2,.6,.8):
        u = f*d.high.gold_per_target
        v = 1-u
        single = (u+2*v)/k
        assert min(single,(1-cap)*single + cap*u) == pytest.approx(d.low.detection)


@pytest.mark.parametrize("p",[0,.04,.2,.7,1.])
def test_half_price_flat_optimal_interval(p):
    d = reference_design(4,.5,p,contract="sparse",beta=.25)
    assert d.threshold == 0 and d.high.gold_share_spent == 1
    assert d.low.gold_share_spent == pytest.approx(0 if p==0 else 1/4)


def test_cheap_sparse_design_has_no_transition():
    d = reference_design(3,.25,0,contract="sparse",beta=.1)
    assert d.threshold is None
    assert d.low == d.high
    assert (d.low.skip,d.low.gold_per_target,d.low.gold_share_spent) == pytest.approx((.6,.4,1))


@pytest.mark.parametrize("k,price,beta,p",
    [(2,.15,.05,.9),(4,1.3,.8,.4),(6,.8,.9,.38),(5,2,1.5,.8),(8,4,1.6,.25),
     (3,.3,2.,.05),(3,.5,.5,.65),(4,2,.01,1),(2,.4,.65,0),(5,2.5,3.,1)])
def test_arbitrary_average_budget_has_feasible_optimal_design(k,price,beta,p):
    d = reference_design(k,price,p,contract="average",beta=beta)
    for row in (d.low,d.high):
        assert row.detection == pytest.approx(named_reference_lp(k,price,p,beta),abs=1e-12)
        assert row.spending <= beta + 1e-12 and row.skip >= 0
    assert d.threshold is None


@pytest.mark.parametrize("contract",["average","sparse"])
def test_zero_budget_has_undefined_spending_and_frequency(contract):
    row = reference_design(4,2,1,contract=contract,beta=0).low
    assert (row.skip,row.spending,row.detection)==(1,0,0)
    assert row.gold_per_check is None and row.gold_share_spent is None


@pytest.mark.parametrize("case",[(1,1,.5,"unit",1),(True,1,.3,"unit",1),(4,True,.5,"unit",1),
    (4,0,.2,"unit",1),(4,-1,0,"unit",1),(4,1,1.01,"unit",1),(4,1,-.1,"unit",1),
    (4,1,float("nan"),"unit",1),(4,float("inf"),.3,"unit",1),(4,1,1,"unit",.9),
    (4,.5,1,"sparse",.51),(4,1,.5,"average",-1),(4,1,.5,"wrong",1)])
def test_invalid_reference_inputs(case):
    k,price,p,c,beta = case
    with pytest.raises(ValueError):
        reference_design(k,price,p,contract=c,beta=beta)


def ordered_history_lp(m, qr, qs, a, b):
    records = list(product((0,1), repeat=m))
    counts = np.array([sum(record) for record in records])
    real = qr**counts*(1-qr)**(m-counts)
    fake = qs**counts*(1-qs)**(m-counts)
    res = linprog(np.r_[np.zeros(len(counts)),1], A_ub=[np.r_[-a*real,-1],np.r_[b*fake,-1]],
                  b_ub=[-a,0],bounds=[(0,1)]*len(counts)+[(0,None)],method="highs")
    assert res.success
    return res.fun, real, fake


@pytest.mark.parametrize("parameters",[(0,.9,.35,7,9),(1,.8,.2,1,1),(2,.51,.48,3,8),
    (3,.9,.1,1,4),(4,.59,.3,3,2),(5,.73,.22,1.2,5.4),(6,.9,.35,7,9),
    (7,.59,.34,.3,.9),(8,.42,.28,2.4,100.),(8,.9,.1,2,.1)])
def test_threshold_equalizes_worlds_and_matches_full_history_lp(parameters):
    m,qr,qs,a,b = parameters
    plan = concept_threshold(*parameters)
    value,real,fake = ordered_history_lp(*parameters)
    histories = list(product((0,1), repeat=m))
    prob = np.array([plan.promotion_probability(sum(s)) for s in histories])
    actual = [a*(real @ (1-prob)),b*(fake @ prob)]
    assert actual == pytest.approx([value,value],abs=1e-12)
    assert plan.randomized_risk == pytest.approx(value,abs=1e-12)
    hard = [max(a*sum(w for w,s in zip(real,histories) if sum(s)<h),
                b*sum(w for w,s in zip(fake,histories) if sum(s)>=h)) for h in range(m+2)]
    assert plan.hard_risk == pytest.approx(min(hard),abs=1e-12)
    assert plan.ordered_counts is None


def test_neon_three_policies_and_explicit_ordered_decisions():
    s = concept_threshold(6,.9,.35,7,9,ordered=True)
    assert (s.hard_risk,s.ordered_risk,s.randomized_risk)==pytest.approx(
        (.799855,34768881/64000000,.5327528992668915),abs=1e-12)
    assert (s.hard_threshold,s.boundary)==(5,4)
    assert s.ordered_counts==(0,0,0,0,6,6,1)
    assert s.trial_probability==pytest.approx(.38771978826268977)
    assert all(0<=n<=comb(6,h) for h,n in enumerate(s.ordered_counts))


@pytest.mark.parametrize("m,qr,qs,a,b",[(0,.7,.2,2,1),(1,.6,.3,2,1),(2,.55,.15,7,2),
    (3,.6,.24,1,1),(4,.8,.13,1.5,1.2)])
def test_exact_ordered_minimum_against_every_deterministic_policy(m,qr,qs,a,b):
    d = concept_threshold(m,qr,qs,a,b,ordered=True)
    value,pr,ps=ordered_history_lp(m,qr,qs,a,b)
    bits = np.arange(len(pr),dtype=int)
    masks = ((np.arange(1<<len(pr))[:,None]>>bits)&1)
    expected=float(np.maximum(a*((1-masks) @ pr),b*(masks @ ps)).min())
    assert d.ordered_risk == pytest.approx(expected,abs=1e-12)
    assert value-1e-12 <= expected <= d.hard_risk+1e-12


@pytest.mark.parametrize("case",[(-1,.9,.3,7,9),(True,.9,.3,7,9),(6,1,.3,7,9),
    (6,.9,0,7,9),(6,.3,.3,7,9),(6,.3,.5,7,9),(6,.9,.3,0,9),
    (6,.9,.3,7,float("inf")),(6,.9,float("nan"),7,9)])
def test_invalid_concept_inputs(case):
    with pytest.raises(ValueError):
        concept_threshold(*case)


def test_ordered_complexity_limit_only_applies_to_exhaustive_discrete_policy():
    with pytest.raises(ValueError,match="m <= 6"):
        concept_threshold(7,.75,.3,2.,3.,ordered=True)
    assert concept_threshold(100,.75,.3,2.,3.).randomized_risk < .001


def test_action_rejects_out_of_experiment_counts():
    d = concept_threshold(2,.7,.2,1,1)
    for invalid in (-1,3,True,.5):
        with pytest.raises(ValueError):
            d.promotion_probability(invalid)


@pytest.mark.parametrize("k,price,p,beta,a,b",[(2,.7,.0,.9,2,3),(3,1.,.1,.7,1,.5),
    (3,1.,1,.7,1,.5),(4,2.,1,1,1,1),(4,2.,.2,1,2,3),(5,.25,.31,.35,3,.4),
    (6,1.5,.5,1,1,2),(3,2,.8,0,2,3),(4,.8,0,2,.3,4),(5,2.5,1,2,3,1)])
def test_joint_decisions_match_named_policy_lp(k,price,p,beta,a,b):
    plan=joint_deployment(k,price,p,beta=beta,miss_loss=a,false_loss=b)
    assert plan.joint_risk == pytest.approx(named_deployment_lp(k,price,p,beta,a,b),abs=1e-12)
    assert plan.joint_risk <= plan.separate_risk+1e-12
    assert price*plan.gold_per_target+plan.pair_per_target <= beta+1e-12
    assert sum((plan.promote_uninspected,plan.patch_without_check,plan.pair_per_target,
                plan.gold_per_target)) == pytest.approx(1)


def test_joint_counterexample_exposes_value_of_selecting_who_to_inspect():
    d=joint_deployment(4,2,1)
    assert (d.joint_risk,d.separate_risk,d.gold_per_target,d.pair_per_target,d.patch_without_check
            )==pytest.approx((3/8,5/12,1/4,3/8,3/8))


@pytest.mark.parametrize("name,bad", [("beta",-1),("miss_loss",0),("false_loss",float("nan"))])
def test_joint_invalid_cost(name,bad):
    with pytest.raises(ValueError):
        joint_deployment(4,1,.3,**{name:bad})
