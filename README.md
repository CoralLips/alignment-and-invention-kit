# Alignment and Invention Kit

A small Python library for two decisions. When partners lack a shared dictionary, allocate questions and keep plausible referents available. When a proposed rule may fail across contexts, decide which checks to buy and when to promote the rule. Each result specifies the observation, budget and loss model it uses.

Install the included wheel with Python 3.10 or later. NumPy and SciPy are the runtime dependencies.

```bash
python -m pip install dist/alignment_and_invention_kit-0.1.0-py3-none-any.whl
```

```python
from alignment_and_invention_kit import reference_design, concept_threshold
ref = reference_design(4, 2, 1, contract="unit")
print(round(ref.high.gold_per_check, 3), round(ref.high.gold_share_spent, 3))  # 0.4, 0.571
rule = concept_threshold(6, .90, .35, 7, 9, ordered=True)
print(round(rule.randomized_risk, 3))  # 0.533
```

## Align referents

| Function | What you specify | What you get |
|---|---|---|
| `open_quota` | Prepaid questions, detail and wide hit rates, frequency or interval for an outside target, losses of a common fallback | Minimax distribution over the number of wide questions on the hypothetical all-miss route, optimal mean range and worst loss |
| `paired_calibration` | Independent per-read flip probability, prices in units of one mistake, compulsory two reads or permission to stop | Excess loss from missing same-case calibration, relative to a mechanism-informed policy facing the same nuisance regime, and probabilities of the three pair types or skipping |
| `soft_retrieve` | Enrolled prototype owners, exact name hits, successive part-level hit vectors, calibrated background probabilities and smoothing mass | Normalized owner probabilities, log masses and an abstention flag. Each prototype retains its own combination of attributes |

With three prepaid questions and outside probability 0.16, increasing detail reliability can produce **3 → 2 → 1 → 0 → 1 → 2** wide questions. Under compulsory equally priced reads the calibration excess is `(1−2δ)²/6`. Independent errors with δ=0.4 leave 1/150. For unequal prices, use `fixed` for compulsory pairs or `optional` if a team can deliver a blind guess immediately. A marginal flip rate alone cannot price dependent errors.

```python
from alignment_and_invention_kit import soft_retrieve
result = soft_retrieve(["A","B"], [True,False], [[False,True]], [.2], alpha=.1)
print(result.probabilities)  # B stays reachable even though its name did not match
```

Smoothing changes probabilities inside the enrolled catalogue. A missing object requires a separate enrolment action. In the KiloGram replay the same answers on 2,482 ambiguous-name queries yielded 12.59% top-one accuracy under literal matching and 19.67% under fitted smoothing. This empirical result used held-out speakers and context-specific background estimates; the example above uses two synthetic owners.

![Wide-question quotas and paired calibration](assets/alignment_prices.png)

## Test a proposed concept

| Function | Contract and units |
|---|---|
| `reference_design(k, price_ratio, p, *, contract, beta)` | At most one check per target. A pair check costs 1, a gold-reference check costs λ. Conditional on a spurious split, `p` bounds the probability **all** new contexts reverse. `unit` pools one pair price per target on average. `sparse` pools β≤min(1,λ); its default is half that upper bound. `average` accepts a general average budget. Inspect `low` and `high` at tied optima |
| `concept_threshold(m, q_real, q_spurious, miss_loss, false_loss, *, ordered)` | A fixed, previously generated candidate, conditionally independent identically distributed binary witnesses, a prepaid horizon and two externally supplied deployment losses. Returns the best count cutoff and the randomized decision at the boundary. `ordered=True` additionally enumerates deterministic use of ordered records for small horizons |
| `joint_deployment` | HiGHS linear program for the same crossing experiment, with detection and the final patch/promote action optimized together under an average budget. Reports separately optimized detection followed by a uniform promotion rule for comparison |

For the unit contract let L=max(1,λ). Above the cap threshold `(2L−1)/(k−1+2L)`, one optimal design spends `2λ/(k−1+2λ)` of its actual money on the standard. Its share of **completed checks** is `2/(k+1)`. The sparse contract has a different threshold, and below a half-price gold check there need not be a jump. Hard spending limits imposed separately on every single target describe a different feasible set.

At four contexts, gold charged twice the pair price, average budget one and unrestricted common reversal, the joint optimum is 3/8. Converting the separately optimized detection into a deployment decision gives 5/12. These are worst-case excess losses in a specified game. For the six-witness example, count cutoff, best deterministic use of order and randomized trials yield 0.800, 0.543 and 0.533 respectively. Trial probability at a boundary controls deployment across comparable cases.

![Reference expenditure and concept promotion](assets/invention_frontiers.png)

## Run it

```bash
alignment-invention quota 3 0.8 0.5 0.16 --inside-loss 0.75 --outside-loss 0.75
alignment-invention calibration 0.25 --detail-cost 0.01 --wide-cost 0.03 --contract fixed
alignment-invention reference 4 2 1 --contract unit
alignment-invention deployment 4 2 1 --beta 1
alignment-invention threshold 6 .9 .35 7 9 --ordered
python examples/paired_checks.py
```

For retrieval, run `alignment-invention retrieve FILE.json` (or `-` for standard input). Fields are `owners`, `name_matches`, `field_matches`, `background_probs` and `alpha`. Use string owner names in JSON. A null log mass denotes zero support.

The source and an independently installed wheel run the same regression suite. Install `.[release]` for development and run `python -B verify_toolkit.py` to test, rebuild twice, verify the installed entry point and regenerate both figures. [Example](examples/paired_checks.py) · [中文说明](README_CN.md)

**Citation.** Chengyi Liang, *Alignment Without a Dictionary*, v1.1 (Paper 4, [https://doi.org/10.5281/zenodo.24850818](https://doi.org/10.5281/zenodo.24850818)), and *When to Invent a Concept*, v1.1 (Paper 5, [https://doi.org/10.5281/zenodo.24850828](https://doi.org/10.5281/zenodo.24850828)). Companion preprints: *The Price of Diagnosis*, v1.3 (Paper 3, [https://doi.org/10.5281/zenodo.24850738](https://doi.org/10.5281/zenodo.24850738)) and *Formal models of understanding and semantic information* (Paper 1, [https://doi.org/10.5281/zenodo.24460714](https://doi.org/10.5281/zenodo.24460714)). Code is MIT licensed. [License](LICENSE)
