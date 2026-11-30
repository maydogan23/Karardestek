# Reproducibility Package

Explainable Multi-Agent Reinforcement Learning for Post-Disaster Humanitarian
Resource Allocation: Coordination Value and Validated Counterfactual Explanations.

This package contains the source code and result files needed to reproduce every
quantitative claim, table, and figure in the manuscript.

## Environment

- Python 3.10+
- numpy, scipy, matplotlib, torch

```
pip install numpy scipy matplotlib torch
```

All scripts assume they are run from this directory, so that the modules import
each other directly. No external paths or cloud storage are required.

## Files

Source modules:
- `disaster_env.py` — the Dec-POMDP environment, the social-cost model
  (logistics + deprivation), and the heuristic baseline policies.
- `agent_mappo.py` — the coordinated MAPPO agent (CTDE) and the counterfactual
  attribution used for the explanations.
- `experiments.py` — training, evaluation, and the experiment functions
  (core metrics, statistics, generalization, coordination ablation,
  faithfulness, effect sizes, bootstrap CIs).

Result builders:
- `paper_pipeline.py` — end-to-end pipeline: train, save agents, build all
  results including convergence. Resume-aware helpers avoid retraining.
- `build_master.py` — builds `master_results.json` from already-trained agents
  (no retraining).
- `B2_wilcoxon_master.py` — recomputes the Table 2 p-values with the paired
  Wilcoxon signed-rank test at the master setting; writes
  `wilcoxon_table2_MASTER.json`.
- `exp_cost_ratio_sweep.py` — standalone cost-ratio sensitivity (retrains per
  ratio); writes `cost_ratio_sweep.json` and `tab5_cost_ratio.tex`.
- `cell_explanation_extension.py` — explanation-quality panel (faithfulness,
  stability, sparsity, deletion-rank) and the counterfactual decision-support
  override; writes `explanation_extension.json`.

Output generators:
- `make_tables.py` — LaTeX tables (Tables 1–4) from `master_results.json`.
- `make_figures.py` — figures (PDF + PNG) from `master_results.json`.

Result files (precomputed):
- `master_results.json` — core metrics, generalization, coordination ablation,
  statistics. Evaluation bank: eval_seeds 9000–9059.
- `wilcoxon_table2_MASTER.json` — paired Wilcoxon p-values for Table 2.
- `coordination_learned.json` — mechanism vs. learned coordination value.
- `cost_ratio_sweep.json` — cost-ratio sensitivity results.
- `explanation_extension.json` — explanation panel and decision-support.

## Reproducing tables and figures from the provided results

```
python make_tables.py master_results.json tables
python make_figures.py master_results.json figures
```

`make_tables.py` and `make_figures.py` read the reported Table 2 p-values from
`wilcoxon_table2_MASTER.json` (the paired Wilcoxon signed-rank test). The
Mann-Whitney p stored inside `master_results.json` is not the reported
statistic and is retained only as an internal cross-check.

## Reproducing the results from scratch

```
python paper_pipeline.py          # smoke test of the full pipeline
python B2_wilcoxon_master.py      # Table 2 Wilcoxon p-values
python exp_cost_ratio_sweep.py    # cost-ratio sensitivity
```

For the full-scale run, set 10 seeds and n_updates=2500 as documented in the
function defaults.

## Notes on experimental discipline

- Single evaluation bank. All reported tables draw from one evaluation bank,
  eval_seeds 9000–9059. Mixing banks produces cross-table inconsistencies.
- Paired test. The evaluation is paired (identical scenarios across policies),
  so the reported significance test is the paired Wilcoxon signed-rank test,
  not Mann-Whitney U.
- Honest negatives. The risk-neutral policy's tail (CVaR) behavior is reported
  as a diagnostic, not optimized. Explanation faithfulness is reported against a
  random-attribution floor, not against rule-based policies whose faithfulness
  is tautologically near one.
