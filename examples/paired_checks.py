"""Synthetic catalogue and four-site inspection, using the public installed API."""
from alignment_and_invention_kit import (concept_threshold, joint_deployment, open_quota,
                                         paired_calibration, reference_design, soft_retrieve)


def main():
    quotas=[open_quota(3,s,.5,.16,inside_loss=.75,outside_loss=.75).mean_wide
            for s in (.01,.04,.10,.40,.80,.99)]
    print("Wide questions as detail reliability improves:", quotas)
    print("Pair calibration, 10% independent error:",paired_calibration(.1).excess_loss)
    for alpha in (0,.1):
        r=soft_retrieve(["rack A","rack B"],[True,False],[[False,True]],[.2],alpha=alpha)
        print("Catalogue",alpha,"abstained =",r.abstained,r.probabilities)
    plan=reference_design(4,2,1)
    print("Four sites, gold costs double. Frequency among checks:",plan.high.gold_per_check,
          "fraction of expenditure:",plan.high.gold_share_spent)
    risk=joint_deployment(4,2,1)
    print("Joint loss versus separate design:",risk.joint_risk,risk.separate_risk)
    trial=concept_threshold(6,.9,.35,7,9,ordered=True)
    print("Six checks, count / sequence / randomized loss:",
          trial.hard_risk,trial.ordered_risk,trial.randomized_risk)


if __name__=="__main__":
    main()
