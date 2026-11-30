# =============================================================================
# B2 — Table 2 p-values via WILCOXON signed-rank, at the MASTER setting
# -----------------------------------------------------------------------------
# master_results.json's p-values were computed with mannwhitneyu
# (experiments.py), but the paper reports "Wilcoxon". This script recomputes
# the Table 2 p-values with the paired Wilcoxon signed-rank test, using the
# EXACT master setting:
#     n_updates=2500, 10 seeds, eval_seeds = range(9000, 9060)   <-- 9000s
# It retrains the agents, extracts paired per-scenario social-cost vectors, and
# writes wilcoxon_table2_MASTER.json. It does not modify any existing file.
#
# mannwhitney_p_check is kept as a reproduction sanity check: if those values
# match the master's MW p-values (1.74e-9 / 3.66e-5 / 7.77e-10), the retrained
# agents reproduced the master run, so the Wilcoxon p-values genuinely belong
# to the 6798 run.
#
# Usage (from the folder containing this file and the other .py modules):
#     python B2_wilcoxon_master.py
# =============================================================================
import json
import numpy as np

from disaster_env import (evaluate_policy,
                          DeprivationPriorityPolicy, BalancingTransferPolicy,
                          GreedyProportionalPolicy)
from experiments import default_env, train_agents, cliffs_delta, bootstrap_ci
from scipy.stats import wilcoxon, mannwhitneyu

# ----- EXACT master setting -----
EVAL_SEEDS  = list(range(9000, 9060))   # master bank (9000s)
TRAIN_SEEDS = list(range(10))
N_UPDATES   = 2500
EPS         = 16


def evaluate(policy, cfg, s):
    # evaluate_policy(policy, cfg, [s]) -> (summary, [episode]); episode.social_cost
    return float(evaluate_policy(policy, cfg, [int(s)])[1][0].social_cost)


def agent_per_scenario(agents, cfg, seeds):
    # same agent_costs definition as exp_statistics: per scenario, mean over
    # the seed-agents (pairing is at the scenario level)
    return np.array([
        float(np.mean([evaluate(a, cfg, s) for a in agents]))
        for s in seeds])


def main():
    import multiprocessing as mp
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    cfg = default_env()

    print(f"\nTraining: {len(TRAIN_SEEDS)} seeds x {N_UPDATES} updates ...")
    agents = train_agents(cfg, TRAIN_SEEDS, n_updates=N_UPDATES,
                          eps_per_update=EPS, n_workers=1, verbose=True)

    print("\nEvaluation (9000-9060 bank) ...")
    agent_vec = agent_per_scenario(agents, cfg, EVAL_SEEDS)

    rows = {}
    for P in (DeprivationPriorityPolicy(), BalancingTransferPolicy(),
              GreedyProportionalPolicy()):
        rival = np.array([evaluate(P, cfg, s) for s in EVAL_SEEDS])
        _, p_wil = wilcoxon(agent_vec, rival, alternative="less")
        _, p_mw  = mannwhitneyu(agent_vec, rival, alternative="less")  # check
        d = cliffs_delta(agent_vec, rival)
        lo, hi = bootstrap_ci(rival - agent_vec)
        rows[P.name] = {"agent_mean": float(agent_vec.mean()),
                        "rival_mean": float(rival.mean()),
                        "wilcoxon_p": float(p_wil),
                        "mannwhitney_p_check": float(p_mw),
                        "cliffs_delta": float(d),
                        "ci95_advantage": [float(lo), float(hi)]}
        print(f"{P.name:24s} agent={agent_vec.mean():.0f} rival={rival.mean():.0f} "
              f"Wilcoxon p={p_wil:.2e}  (MW check={p_mw:.2e})  d={d:.2f}  "
              f"CI=[{lo:.0f},{hi:.0f}]")

    out = {"test": "wilcoxon_signed_rank_paired_one_sided",
           "eval_seeds": "9000-9059 (master bank)", "n_seeds": len(TRAIN_SEEDS),
           "n_eval_scenarios": len(EVAL_SEEDS), "n_updates": N_UPDATES,
           "agent_mean_cost": float(agent_vec.mean()), "comparisons": rows}
    with open("wilcoxon_table2_MASTER.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n>>> wilcoxon_table2_MASTER.json written.")
    print(">>> CHECK 1: agent ~6798 and rivals near 7556/7251/7588.")
    print(">>> CHECK 2: if 'MW check' values are near 1.74e-9/3.66e-5/7.77e-10,")
    print(">>>          the retrained agents reproduced the master run, so the")
    print(">>>          Wilcoxon p-values genuinely belong to the 6798 run.")


if __name__ == "__main__":
    main()
