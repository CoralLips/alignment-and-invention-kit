"""Independent finite-game and joint-lexicon checks for Paper 4's public API."""
from itertools import product
from math import exp, isfinite

import numpy as np
import pytest
from scipy.optimize import brentq, linprog

from alignment_and_invention_kit.alignment import open_quota, paired_calibration, soft_retrieve


def matrix_game(costs):
    costs = np.asarray(costs)
    n = costs.shape[1]
    result = linprog(
        [0.]*n + [1.], A_ub=np.column_stack((costs,-np.ones(costs.shape[0]))),
        b_ub=np.zeros(costs.shape[0]), A_eq=[[1.]*n+[0.]], b_eq=[1.],
        bounds=[(0.,1.)]*n + [(None,None)], method="highs",
    )
    assert result.success
    return result.fun


@pytest.mark.parametrize("s,count",[(.01,3),(.035,2),(.05,2),(.08,1),(1/3,0),(.8,1),(.97,2)])
def test_published_complete_reversal(s,count):
    plan=open_quota(3,s,.5,.16,inside_loss=.75,outside_loss=.75)
    assert plan.wide_counts==(count,)
    assert plan.open_fraction==pytest.approx(count/3)
    assert plan.optimal_mean_interval==(count,count)


@pytest.mark.parametrize("j,left,right",[(2,.01,.04),(1,.03,.09),(0,.08,.2),(0,.5,.7),(1,.9,.97)])
def test_s2b_boundary_retains_both_optima(j,left,right):
    e,t,b=.16,.5,3
    s=brentq(lambda rate:(1-e)*rate*(1-rate)**(b-j-1)-e*t*(1-t)**j,left,right,xtol=1e-15)
    plan=open_quota(b,s,t,e,inside_loss=.75,outside_loss=.75)
    assert plan.optimal_mean_interval==pytest.approx((j,j+1))


@pytest.mark.parametrize("budget,s,t,prior,ci,co",[
    (3,.5,.5,(0,1),1,1), (2,.92,.06,(.05,.82),1.9,.8),
    (5,.72,.34,(0,.28),3.,.8), (4,.61,.91,(.3,1),.32,2.1),
    (7,.35,.61,(.47,.51),1.4,.7), (9,.85,.54,(.1,.22),.35,1.2),
    (1,.35,.89,(.21,.9),.45,.75), (3,0,.6,(0,1),1,2),
    (3,.65,0,(.61,.76),1,2), (3,1,.44,(.25,.7),1.2,.9),
    (6,.34,1,(.71,.99),2.1,1.), (3,0,0,(.25,.5),1,1),
    (0,.55,.33,(.22,.57),.15,.95), (1,.9,.8,(0,0),1,2), (1,.9,.8,(1,1),2,1),
])
def test_s2_against_unrestricted_simplex_lp(budget,s,t,prior,ci,co):
    modes=np.asarray([[ci*(1-s)**(budget-m) for m in range(budget+1)],
                      [co*(1-t)**m for m in range(budget+1)]])
    costs=np.asarray([[(1-e),e] for e in prior]) @ modes
    plan=open_quota(budget,s,t,prior,inside_loss=ci,outside_loss=co)
    joint=modes[:,plan.wide_counts] @ np.asarray(plan.probabilities)
    assert len(plan.wide_counts)==1 or plan.wide_counts[1]-plan.wide_counts[0]==1
    assert sum(plan.probabilities)==pytest.approx(1)
    assert np.dot(plan.wide_counts,plan.probabilities)==pytest.approx(plan.mean_wide)
    assert tuple(joint)==pytest.approx((plan.inside_miss_loss,plan.outside_miss_loss))
    assert plan.worst_loss==pytest.approx(matrix_game(costs),abs=2e-11)


def test_open_quota_almost_fair_mixture():
    plan=open_quota(3,.5,.5,(0,1))
    assert plan.wide_counts==(1,2)
    assert plan.probabilities==pytest.approx((.5,.5))
    assert plan.worst_loss==pytest.approx(.375)


def test_quota_no_budget_shared_fallback():
    plan=open_quota(0,.4,.6,(.1,.7),inside_loss=1,outside_loss=2)
    assert plan.open_fraction==0 and plan.wide_counts==(0,)
    assert plan.worst_loss==pytest.approx(1.7)


def test_nearly_perfect_free_hits_yield_flat_interval():
    assert open_quota(5,1,1,(0,1)).optimal_mean_interval==(1,4)


def test_scale_equivariance_for_tiny_units():
    base=open_quota(8,.7,.41,(.2,.7),inside_loss=.8,outside_loss=1.)
    scaled=open_quota(8,.7,.41,(.2,.7),inside_loss=.8e-90,outside_loss=1e-90)
    assert scaled.mean_wide==pytest.approx(base.mean_wide)
    assert scaled.worst_loss/1e-90==pytest.approx(base.worst_loss)


@pytest.mark.parametrize("args,kwargs",[
    ((-1,.5,.5,.1),{}),((True,.5,.5,.1),{}),((2.0,.5,.5,.1),{}),
    ((2,-.5,.5,.1),{}),((2,.5,1.01,.1),{}),((2,.5,.5,(-.01,.1)),{}),
    ((2,.5,.5,(.5,.1)),{}),((2,.5,.5,(.1,.2,.3)),{}),((2,.5,.5,None),{}),
    ((2,.5,.5,.1),{"inside_loss":0}),((2,.5,.5,.1),{"outside_loss":float("inf")}),
    ((2,float("nan"),.5,.1),{}),
])
def test_invalid_quota_arguments(args,kwargs):
    with pytest.raises(ValueError):
        open_quota(*args,**kwargs)


def raw_pair_game(delta,d,w,contract):
    """Three hidden rows; actual XOR error integrated over two independent bits."""
    eps=sum((delta if a else 1-delta)*(delta if b else 1-delta)
            for a,b in product((False,True),repeat=2) if a!=b)
    # Available actions: DD, DW, WW. Single reads offer the same accuracy as a blind guess.
    costs=np.asarray([[2*d+eps,d+w+.5,2*w+.5],
                      [2*d+.5,d+w+.5,2*w+eps],
                      [2*d+.5,d+w+eps,2*w+.5]])
    if contract=="optional":
        costs=np.column_stack((costs,[.5,.5,.5],[.5+d,.5+d,.5+d],[.5+w,.5+w,.5+w]))
    oracle_p=matrix_game(costs[:2])
    oracle_q=costs[2].min()
    return costs-[ [oracle_p], [oracle_p], [oracle_q] ]


@pytest.mark.parametrize("delta,d,w",[
    (0,0,0),(.1,0,0),(.2,.025,.025),(.3,.01,.03),(.4,.01,.03),
    (.5,0,0),(.5,.2,.65),(.18,.2,.02),(.11,0,.17),(.25,.12,.01),
    (0,1/6,0),(0,.25,0),(0,.5,0),(.25,.125,0),(.17,0,.41),(.3,.03,.01),
])
@pytest.mark.parametrize("contract",["fixed","optional"])
def test_priced_calibration_matches_raw_game(delta,d,w,contract):
    plan=paired_calibration(delta,d,w,contract=contract)
    costs=raw_pair_game(delta,d,w,contract)
    q=[plan.detail_pair,plan.mixed_pair,plan.wide_pair]
    if contract=="optional":
        q.extend([plan.skip,0.,0.])
    else:
        assert plan.skip==0
    assert min(q)>=0 and sum(q)==pytest.approx(1.)
    assert plan.excess_loss==pytest.approx(matrix_game(costs),abs=1e-12)
    assert max(costs @ q)==pytest.approx(plan.excess_loss,abs=1e-12)


@pytest.mark.parametrize("delta",[0,.1,.2,.3,.4,.499999,.5])
def test_mandatory_equal_price(delta):
    plan=paired_calibration(delta,.04,.04)
    assert plan.excess_loss==pytest.approx((1-2*delta)**2/6,abs=1e-16)
    if delta<.5:
        assert (plan.detail_pair,plan.mixed_pair,plan.wide_pair)==pytest.approx((1/6,2/3,1/6))


@pytest.mark.parametrize("args,kwargs",[
    ((-.01,),{}),((.5001,),{}),((float("nan"),),{}),((False,),{}),
    ((.2,-.1,0),{}),((.2,0,float("inf")),{}),((.2,),{"contract":"budget_only"}),
])
def test_calibration_rejects_invalid_contract(args,kwargs):
    with pytest.raises(ValueError):
        paired_calibration(*args,**kwargs)


def test_name_prior_equalizes_owners_before_prototypes():
    res=soft_retrieve(["A","A","B","C"],[True,True,True,False],alpha=.3)
    assert res.probabilities==pytest.approx({"A":.45,"B":.45,"C":.1})
    assert not res.abstained


@pytest.mark.parametrize("alpha",[0,.001,.01,.07,.5,1])
def test_soft_gallery_agrees_with_prototype_channel(alpha):
    owners=("A","B","A","C")
    matching=[True,False,False,True]
    fields=np.asarray([[0,1,1,0],[1,1,0,1],[1,0,1,0]],bool)
    bg=[.06,.3,.21]
    weight=(1-alpha)*np.asarray([.5,0,0,.5])+alpha*np.asarray([1/6,1/3,1/6,1/3])
    for observed,noise in zip(fields,bg):
        weight*= (1-alpha)*observed + alpha*noise
    total=weight.sum()
    expect={k: (weight[np.array(owners)==k].sum()/total if total else 0.) for k in set(owners)}
    got=soft_retrieve(owners,matching,fields,bg,alpha=alpha)
    assert got.probabilities==pytest.approx(expect)
    assert got.abstained==(total==0)


def test_only_consistent_joint_prototype_can_survive():
    # A has both words in its catalogue, but on incompatible prototypes.
    res=soft_retrieve(["A","A","B"],[True]*3,[[True,False,True],[False,True,True]],[.5,.5],alpha=0)
    assert res.probabilities=={"A":0.,"B":1.}


def test_rejected_name_recovers_enrolled_shapes_with_positive_escape():
    hard=soft_retrieve(["A","B","B"],[False]*3,alpha=0)
    soft=soft_retrieve(["A","B","B"],[False]*3,alpha=.001)
    assert hard.abstained and hard.probabilities=={"A":0.,"B":0.}
    assert not soft.abstained and soft.probabilities==pytest.approx({"A":.5,"B":.5})
    assert "C" not in soft.probabilities


def test_log_output_retains_tiny_true_support():
    fields=[[False,True]]*100
    result=soft_retrieve(["A","B"],[False,False],fields,[1e-60]*len(fields),alpha=.1)
    assert result.probabilities["B"]==pytest.approx(1.)
    assert isfinite(result.log_probabilities["A"]) and result.log_probabilities["A"] < -1000


def test_entire_gallery_reordered_without_changing_scores():
    owners=["R","G","G","B"]
    masks=[[True,True,False,True],[True,False,True,True],[False,True,False,True]]
    permutation=[3,1,2,0]
    a=soft_retrieve(owners,masks[0],masks[1:],[.12,.67],alpha=.03)
    b=soft_retrieve([owners[i] for i in permutation],[masks[0][i] for i in permutation],
                    [[row[i] for i in permutation] for row in masks[1:]],[.12,.67],alpha=.03)
    assert a.probabilities==pytest.approx(b.probabilities)
    assert all(exp(a.log_probabilities[k])==pytest.approx(v) for k,v in a.probabilities.items())


@pytest.mark.parametrize("owners,names,fields,bg,alpha",[
    ([],[],[],[],.1),(["A"],[True],[],[],-.1),(["A"],[True],[],[],1.1),
    (["A"],[1],[],[],.1),(["A","B"],[True],[],[],.1),(["A"],[True],[[True]],[],.1),
    (["A"],[True],[],[.5],.1),(["A"],[True],[[False]],[0],.1),
    (["A"],[True],[[True,False]],[.2],.1),([[]],[True],[],[],.1),
])
def test_retrieval_rejects_malformed_gallery(owners,names,fields,bg,alpha):
    with pytest.raises(ValueError):
        soft_retrieve(owners,names,fields,bg,alpha=alpha)
