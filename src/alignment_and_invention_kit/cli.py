"""Command-line interface for the six finite models."""
import argparse
from dataclasses import asdict
import json
import math
import sys

from . import (concept_threshold, joint_deployment, open_quota,
               paired_calibration, reference_design, soft_retrieve)


def parser():
    main = argparse.ArgumentParser(prog="alignment-invention", description=__doc__)
    subs = main.add_subparsers(dest="command", required=True)
    quota = subs.add_parser("quota", help="allocate prepaid detail and wide questions")
    quota.add_argument("budget", type=int)
    quota.add_argument("detail_hit", type=float)
    quota.add_argument("wide_hit", type=float)
    quota.add_argument("outside", type=float)
    quota.add_argument("--outside-high",type=float)
    quota.add_argument("--inside-loss",type=float,default=1.)
    quota.add_argument("--outside-loss",type=float,default=1.)
    pair=subs.add_parser("calibration",help="price missing same-case calibration")
    pair.add_argument("delta",type=float)
    pair.add_argument("--detail-cost",type=float,default=0.)
    pair.add_argument("--wide-cost",type=float,default=0.)
    pair.add_argument("--contract",choices=("fixed","optional"),default="fixed")
    ref=subs.add_parser("reference",help="design reference versus peer comparisons")
    joint=subs.add_parser("deployment",help="jointly optimize checks and deployment")
    for sub in (ref,joint):
        sub.add_argument("k",type=int)
        sub.add_argument("price_ratio",type=float)
        sub.add_argument("p",type=float)
        sub.add_argument("--beta",type=float,default=1. if sub is joint else None)
    ref.add_argument("--contract",choices=("unit","sparse","average"),default="unit")
    joint.add_argument("--miss-loss",type=float,default=1.)
    joint.add_argument("--false-loss",type=float,default=1.)
    birth=subs.add_parser("threshold",help="evaluate promotion after independent witness tests")
    birth.add_argument("m",type=int)
    for f in ("q_real","q_spurious","miss_loss","false_loss"):
        birth.add_argument(f,type=float)
    birth.add_argument("--ordered",action="store_true")
    query=subs.add_parser("retrieve",help="update registered prototypes using a JSON request")
    query.add_argument("input",help="JSON file path, or - for stdin")
    return main


def main(argv=None):
    options=parser()
    a=options.parse_args(argv)
    try:
        if a.command=="quota":
            outside=a.outside if a.outside_high is None else (a.outside,a.outside_high)
            result=open_quota(a.budget,a.detail_hit,a.wide_hit,outside,
                              inside_loss=a.inside_loss,outside_loss=a.outside_loss)
        elif a.command=="calibration":
            result=paired_calibration(a.delta,a.detail_cost,a.wide_cost,contract=a.contract)
        elif a.command=="reference":
            result=reference_design(a.k,a.price_ratio,a.p,contract=a.contract,beta=a.beta)
        elif a.command=="deployment":
            result=joint_deployment(a.k,a.price_ratio,a.p,beta=a.beta,miss_loss=a.miss_loss,false_loss=a.false_loss)
        elif a.command=="threshold":
            result=concept_threshold(a.m,a.q_real,a.q_spurious,a.miss_loss,a.false_loss,ordered=a.ordered)
        else:
            if a.input=="-":
                request=json.load(sys.stdin)
            else:
                with open(a.input,encoding="utf-8-sig") as f:
                    request=json.load(f)
            if not isinstance(request,dict) or not all(isinstance(x,str) for x in request.get("owners",())):
                raise ValueError("The CLI expects a JSON object with string owner names")
            result=soft_retrieve(**request)
        payload=asdict(result)
        if a.command=="retrieve":
            payload["log_probabilities"]={k:None if v==-math.inf else v for k,v in payload["log_probabilities"].items()}
        print(json.dumps(payload,indent=2,ensure_ascii=True,allow_nan=False))
    except (ValueError, TypeError, OSError) as exc:
        options.error(str(exc))
    return 0


if __name__=="__main__":
    main()
