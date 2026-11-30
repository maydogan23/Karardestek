"""Build every paper result from the agents trained by train_one.py (no training).

Usage: python rerun_fixed/build_results.py <section>
  section in: core | ablation | generalization | statistics | explanation | sweep | merge
Each section writes rerun_fixed/out/<section>.json; `merge` assembles
rerun_fixed/master_results_fixed.json (same schema as master_results.json),
rerun_fixed/wilcoxon_table2_FIXED.json, rerun_fixed/cost_ratio_sweep_fixed.json
and rerun_fixed/explanation_extension_fixed.json.

All evaluation code is the ORIGINAL code from experiments.py /
paper_pipeline.py / cell_explanation_extension.py / exp_cost_ratio_sweep.py;
only the agents differ (trained with the fixed scenario sampler).
"""
import os, sys, json, glob, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, torch
torch.set_num_threads(1)
from dataclasses import replace
from scipy.stats import wilcoxon, mannwhitneyu

from disaster_env import (evaluate_policy, DeprivationPriorityPolicy,
                          BalancingTransferPolicy, GreedyProportionalPolicy)
from agent_mappo import AgentConfig, CoordinatedMAPPO
from experiments import (default_env, exp_core, exp_convergence, exp_generalization,
                         exp_statistics, faithfulness, random_explanation_floor,
                         cliffs_delta, bootstrap_ci)
from paper_pipeline import clean_coordination_value
from exp_cost_ratio_sweep import cfg_for_ratio, per_scenario_costs, best_heuristic_costs

EVAL = list(range(9000, 9060))
FAITH = list(range(9100, 9125))
SWEEP_EVAL = list(range(1000, 1060))
SWEEP_FAITH = list(range(2000, 2010))
SEEDS = list(range(10))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)


def load(arm, r=1.0):
    cfg = cfg_for_ratio(default_env(), r)
    if arm == "off":
        cfg = replace(cfg, allow_transfer=False)
    agents, curves = [], []
    for sd in SEEDS:
        b = pickle.load(open(os.path.join(HERE, "agents", f"{arm}_r{r}_s{sd}.pkl"), "rb"))
        ag = CoordinatedMAPPO(cfg, AgentConfig(seed=sd, hidden_dim=b["hidden_dim"]))
        ag.actor.load_state_dict({k: torch.from_numpy(v) for k, v in b["weights"].items()})
        ag.actor.eval(); ag.name = "coordinated_MARL"
        agents.append(ag); curves.append({"train_mean_cost": b["train_mean_cost"]})
    return agents, curves, cfg


def save(name, obj):
    json.dump(obj, open(os.path.join(OUT, f"{name}.json"), "w"), indent=2)
    print("saved", name)


def sec_core():
    ags, curves, cfg = load("on")
    save("core", {"agent_core": exp_core(ags, cfg, EVAL, FAITH),
                  "convergence": exp_convergence(curves)})


def _paired_ci_pct(off, on, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed); off = np.asarray(off); on = np.asarray(on)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(off), len(off)); mo = off[i].mean()
        vals.append(100 * (mo - on[i].mean()) / mo)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def sec_ablation():
    cfg = default_env()
    on, _, cfg_on = load("on"); off, _, cfg_off = load("off")
    on_costs = [float(evaluate_policy(a, cfg_on, EVAL)[0]["mean_social_cost"]) for a in on]
    off_costs = [float(evaluate_policy(a, cfg_off, EVAL)[0]["mean_social_cost"]) for a in off]
    gain = 100.0 * (np.mean(off_costs) - np.mean(on_costs)) / np.mean(off_costs)
    # ORIGINAL CI (bootstrap over seeds, as in paper_pipeline.learned_coordination_value)
    rng = np.random.default_rng(0); n = len(on_costs); vals = np.empty(5000)
    onc, offc = np.asarray(on_costs), np.asarray(off_costs)
    for b in range(5000):
        idx = rng.integers(0, n, n); mo = offc[idx].mean()
        vals[b] = 100.0 * (mo - onc[idx].mean()) / mo
    # ADDITIONAL: paired scenario-bootstrap CI (what the manuscript text describes)
    on_scen = np.mean([per_scenario_costs(a, cfg_on, EVAL) for a in on], axis=0)
    off_scen = np.mean([per_scenario_costs(a, cfg_off, EVAL) for a in off], axis=0)
    save("ablation", {
        "coordination_ablation": clean_coordination_value(cfg, EVAL),
        "coordination_ablation_learned": {
            "transfer_on_cost": on_costs, "transfer_off_cost": off_costs,
            "coordination_value_pct": float(gain),
            "coordination_value_ci95_overseeds": [float(np.percentile(vals, 2.5)),
                                                  float(np.percentile(vals, 97.5))],
            "coordination_value_ci95_paired_scenarios": _paired_ci_pct(off_scen, on_scen),
            "method": "learned_policy_ablation_matched_budget_and_scenario_stream"}})


def sec_generalization():
    ags, _, cfg = load("on")
    save("generalization", {"generalization": exp_generalization(ags, cfg, EVAL)})


def sec_statistics():
    ags, _, cfg = load("on")
    st = exp_statistics(ags, cfg, EVAL, FAITH)
    # Wilcoxon table (same definitions as B2_wilcoxon_master.py)
    agent_vec = np.mean([per_scenario_costs(a, cfg, EVAL) for a in ags], axis=0)
    rows = {}
    for P in (DeprivationPriorityPolicy(), BalancingTransferPolicy(), GreedyProportionalPolicy()):
        rival = per_scenario_costs(P, cfg, EVAL)
        lo, hi = bootstrap_ci(rival - agent_vec)
        rows[P.name] = {"agent_mean": float(agent_vec.mean()), "rival_mean": float(rival.mean()),
                        "wilcoxon_p": float(wilcoxon(agent_vec, rival, alternative="less")[1]),
                        "mannwhitney_p_check": float(mannwhitneyu(agent_vec, rival, alternative="less")[1]),
                        "cliffs_delta": float(cliffs_delta(agent_vec, rival)),
                        "n_scenarios_agent_better": int((agent_vec < rival).sum()),
                        "ci95_advantage": [float(lo), float(hi)]}
    save("statistics", {"statistical_tests": st,
                        "wilcoxon": {"test": "wilcoxon_signed_rank_paired_one_sided",
                                     "eval_seeds": "9000-9059 (master bank)",
                                     "n_seeds": len(ags), "n_eval_scenarios": len(EVAL),
                                     "n_updates": 2500, "agent_mean_cost": float(agent_vec.mean()),
                                     "comparisons": rows}})


def sec_explanation():
    from cell_explanation_extension import explanation_panel, random_floor_panel, override_cost
    ags, _, cfg = load("on")
    panels = [explanation_panel(a, cfg, FAITH) for a in ags]
    agg = lambda k: {"mean": float(np.mean([p[k] for p in panels])),
                     "std": float(np.std([p[k] for p in panels])),
                     "per_seed": [float(p[k]) for p in panels]}
    ov = [override_cost(a, cfg, list(range(9000, 9030))) for a in ags]
    # structural reference: UNTRAINED agent with the same explanation method
    un = CoordinatedMAPPO(cfg, AgentConfig(seed=0))
    un_panel = explanation_panel(un, cfg, FAITH)
    save("explanation", {
        "explanation_panel": {"faithfulness": agg("faithfulness"), "stability": agg("stability"),
                              "sparsity": agg("sparsity"),
                              "random_faithfulness_floor": random_floor_panel(cfg, FAITH),
                              "n_agents": len(ags)},
        "decision_support": {k: float(np.mean([o[k] for o in ov]))
                             for k in ("agent_cost_mean", "override_cost_mean",
                                       "override_penalty_pct_mean")},
        "untrained_agent_reference": un_panel})


def sec_sweep():
    rows = []
    for r in (0.5, 1.0, 2.0):
        ags, _, cfg = load("on", r)
        means, served, faith, mat = [], [], [], []
        for ag in ags:
            s, _ = evaluate_policy(ag, cfg, SWEEP_EVAL)
            means.append(float(s["mean_social_cost"])); served.append(float(s["mean_served_ratio"]))
            fc = faithfulness(ag, cfg, SWEEP_FAITH, expected_method=lambda o, e, a=ag: a.explain_expected(o, e))
            faith.append(float(fc.mean()) if len(fc) else float("nan"))
            mat.append(per_scenario_costs(ag, cfg, SWEEP_EVAL))
        amean = np.asarray(mat).mean(axis=0)
        bh_name, bh = best_heuristic_costs(cfg, SWEEP_EVAL)
        lo, hi = bootstrap_ci(bh - amean)
        rows.append({"ratio_r": r,
                     "label": {1.0: "1:1 (main)", 2.0: "1:2 deprivation-dominant",
                               0.5: "2:1 logistics-dominant"}[r],
                     "deprivation_cap": cfg.deprivation_cap, "unmet_penalty": cfg.unmet_penalty,
                     "agent_mean_cost": float(np.mean(means)), "agent_std_cost": float(np.std(means)),
                     "best_heuristic": bh_name, "best_heuristic_cost": float(bh.mean()),
                     "advantage_pct": float(100 * (bh.mean() - np.mean(means)) / bh.mean()),
                     "wilcoxon_p_paired": float(wilcoxon(amean, bh, alternative="less")[1]),
                     "cliffs_delta": float(cliffs_delta(amean, bh)),
                     "advantage_ci95": [float(lo), float(hi)],
                     "agent_served_ratio": float(np.mean(served)),
                     "agent_faithfulness_mean": float(np.mean(faith)),
                     "agent_faithfulness_std": float(np.std(faith)),
                     "random_explanation_floor": float(random_explanation_floor(cfg, SWEEP_FAITH))})
        print("sweep row", r, "done")
    save("sweep", {"method": "cost_ratio_sensitivity_retrained_per_ratio (fixed sampler)",
                   "note": "r=1.0 row reuses the main agents (identical training config).",
                   "n_seeds": 10, "n_updates": 2500, "n_eval_scenarios": 60,
                   "ratios": [0.5, 1.0, 2.0], "results": rows})


def merge():
    rd = lambda n: json.load(open(os.path.join(OUT, f"{n}.json")))
    cfg = default_env()
    m = {"regime": {"scarcity": cfg.scarcity_factor, "burst": cfg.burst_prob, "n_orgs": cfg.n_orgs,
                    "n_districts": cfg.n_districts, "horizon": cfg.horizon},
         "config": {"seeds": SEEDS, "n_updates": 2500, "eps_per_update": 16, "n_workers": 1,
                    "device": "cpu", "note": "fixed training-scenario sampler"}}
    m.update(rd("core")); m.update(rd("ablation")); m.update(rd("generalization"))
    st = rd("statistics"); m["statistical_tests"] = st["statistical_tests"]
    json.dump(m, open(os.path.join(HERE, "master_results_fixed.json"), "w"), indent=2)
    json.dump(st["wilcoxon"], open(os.path.join(HERE, "wilcoxon_table2_FIXED.json"), "w"), indent=2)
    json.dump(rd("sweep"), open(os.path.join(HERE, "cost_ratio_sweep_fixed.json"), "w"), indent=2)
    json.dump(rd("explanation"), open(os.path.join(HERE, "explanation_extension_fixed.json"), "w"), indent=2)
    print("merged")


if __name__ == "__main__":
    {"core": sec_core, "ablation": sec_ablation, "generalization": sec_generalization,
     "statistics": sec_statistics, "explanation": sec_explanation, "sweep": sec_sweep,
     "merge": merge}[sys.argv[1]]()
