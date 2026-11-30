"""
experiments.py — Consolidated, reproducible experiment suite.

Explainable Coordinated Multi-Agent Resource Allocation for Disaster Response.
Runs over the audited engine (disaster_env.py, agent_mappo.py). Every experiment
is an independent, seeded, reproducible function; run_all() orchestrates them and
writes a single master_results.json.

Experiments
-----------
  train_agents(cfg, seeds)            -> list of trained CoordinatedMAPPO agents
  exp_core(...)                       -> performance + faithfulness (the core claim)
  exp_coordination_ablation(...)      -> value of inter-org transfer (allow_transfer)
  exp_generalization(...)             -> zero-shot OOD + scarcity spectrum + stress
  exp_statistics(...)                 -> 10-seed Mann-Whitney + Cliff's delta + CI
  run_all(...)                        -> everything, serialized to master_results.json

Honesty notes (kept with the code so claims and code never drift):
  * Agent optimizes EXPECTED team cost. CVaR is NOT a training objective (it did
    not reliably reduce evaluation-CVaR in this exogenous-tail regime); it appears
    only as a reporting metric and as the language of the explanation. risk_coef=0.
  * Faithfulness is measured against the environment's TRUE cost decomposition
    (marginal_deprivation, which sums to the charged deprivation_cost) — not a
    separate flattering oracle.
  * Scale generalization (varying #districts) is NOT supported: the policy network
    has a fixed input dimension. Reported as an honest limitation, not hidden.
  * All randomness is seeded; results are reproducible for a fixed (seed, n_workers).
"""
from __future__ import annotations
import os, json, time
import numpy as np
from dataclasses import replace
from scipy.stats import spearmanr, mannwhitneyu

from disaster_env import (
    EnvConfig, DisasterAllocationEnv, evaluate_policy, RegimeFactory,
    DeprivationPriorityPolicy, BalancingTransferPolicy,
    GreedyProportionalPolicy, RandomPolicy,
)
from agent_mappo import AgentConfig, CoordinatedMAPPO


# ----------------------------------------------------------------------------
# Defaults (override via run_all arguments)
# ----------------------------------------------------------------------------
def default_env() -> EnvConfig:
    """Operationally-relevant moderate-scarcity / asymmetric-endowment base regime.

    Calibrated so that (i) logistics and deprivation costs compete on the SAME
    order of magnitude (genuine efficiency-vs-suffering trade-off), (ii) inter-org
    endowment asymmetry makes lateral transfer economically valuable (measurable
    coordination channel), and (iii) service is not capped so low that cost is
    dominated by unavoidable exogenous unmet demand. Cost-scale parameters
    (transport_cost_unit, transfer_cost_unit, deprivation_cap, ...) live in
    EnvConfig defaults and are inherited here automatically."""
    return EnvConfig(n_orgs=3, n_districts=12, horizon=12,
                     scarcity_factor=1.0, inventory_asymmetry=0.9, burst_prob=0.30)

BASELINES = lambda: [DeprivationPriorityPolicy(), BalancingTransferPolicy(),
                     GreedyProportionalPolicy(), RandomPolicy()]


# ----------------------------------------------------------------------------
# Explanation + faithfulness utilities
# ----------------------------------------------------------------------------
def explain_cf_any(policy, obs, env, bump: float = 2.0) -> np.ndarray:
    """Model-agnostic counterfactual explanation for ANY policy with act(obs,env).
    Fix the chosen action; perturb each district's deprivation; read the change in
    that district's allocation. Normalized to unit absolute mass."""
    N = env.cfg.n_districts; K = env.cfg.n_orgs; spec = env.action_spec()
    actions = policy.act(obs, env)
    def total():
        t = np.zeros(N)
        for k in range(K):
            a = actions[k]
            if spec["mode"] == "structured":
                t += env._structured_to_allocation(k, int(a[0]), int(a[1]))
            else:
                t += env._decode_alloc(a[:N])
        return t
    base = total(); attr = np.zeros(N); saved = env.deprivation_time.copy()
    for j in range(N):
        env.deprivation_time = saved.copy(); env.deprivation_time[j] += bump
        attr[j] = total()[j] - base[j]
    env.deprivation_time = saved
    tot = np.abs(attr).sum()
    return attr / tot if tot > 1e-12 else attr


def faithfulness(policy, cfg, seeds, expected_method=None) -> np.ndarray:
    """Per-state Spearman(|explanation|, true marginal_deprivation). If
    expected_method (agent.explain_expected) is given, use it (full coverage);
    else use the model-agnostic counterfactual. Returns array of per-state rho."""
    corr = []
    for s in seeds:
        env = DisasterAllocationEnv(cfg); obs = env.reset(episode_seed=s); done = False
        while not done:
            attr = expected_method(obs, env) if expected_method else explain_cf_any(policy, obs, env)
            actions = policy.act(obs, env)
            obs, r, done, info = env.step(actions)
            o = info["marginal_deprivation"]
            if np.ptp(o) < 1e-9 or np.ptp(np.abs(attr)) < 1e-9:
                continue
            rho, _ = spearmanr(np.abs(attr), o)
            if not np.isnan(rho):
                corr.append(rho)
    return np.array(corr)


def random_explanation_floor(cfg, seeds, rng_seed=0) -> float:
    """Zero-faithfulness control: a random explanation vs the oracle."""
    rng = np.random.RandomState(rng_seed); floor = []
    for s in seeds:
        env = DisasterAllocationEnv(cfg); obs = env.reset(episode_seed=s); done = False
        while not done:
            a = DeprivationPriorityPolicy().act(obs, env)
            obs, r, done, info = env.step(a)
            o = info["marginal_deprivation"]
            if np.ptp(o) < 1e-9:
                continue
            rho, _ = spearmanr(rng.rand(len(o)), o)
            if not np.isnan(rho):
                floor.append(rho)
    return float(np.mean(floor)) if floor else float("nan")


# ----------------------------------------------------------------------------
# Statistics helpers
# ----------------------------------------------------------------------------
def cliffs_delta(a, b) -> float:
    """Effect size P(a>b)-P(a<b). Negative = a (agent cost) tends lower = better."""
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > y) for x in a for y in b)
    lt = sum((x < y) for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def bootstrap_ci(x, n_boot=2000, ci=95, rng_seed=0):
    rng = np.random.RandomState(rng_seed); x = np.asarray(x)
    boot = [np.mean(rng.choice(x, len(x), replace=True)) for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train_agents(cfg: EnvConfig, seeds, n_updates: int, eps_per_update: int,
                 n_workers: int, hidden_dim: int = 128, device: str = "cpu",
                 verbose: bool = True, return_history: bool = False):
    """Train one CoordinatedMAPPO per seed (expected-cost objective).
    If return_history=True, also return the list of per-agent training histories
    (used by exp_convergence to show learning curves / convergence)."""
    agents = []; histories = []
    for sd in seeds:
        acfg = AgentConfig(seed=sd, hidden_dim=hidden_dim,
                           episodes_per_update=eps_per_update, n_workers=n_workers,
                           device=device, risk_neutral=True, risk_coef=0.0)
        ag = CoordinatedMAPPO(cfg, acfg); ag.name = "coordinated_MARL"
        t0 = time.time(); hist = ag.train(n_updates=n_updates, verbose=False)
        agents.append(ag); histories.append(hist)
        if verbose:
            print(f"  [train] seed {sd} done in {time.time()-t0:.0f}s")
    if return_history:
        return agents, histories
    return agents


# ----------------------------------------------------------------------------
# EXPERIMENT 1 — core: performance + faithfulness
# ----------------------------------------------------------------------------
def _full_metric_row(policy, cfg, eval_seeds, faith_seeds, expected_method=None):
    """All paper metrics for one policy: mean, CVaR90, gini, served, faithfulness."""
    s, _ = evaluate_policy(policy, cfg, eval_seeds)
    fc = faithfulness(policy, cfg, faith_seeds, expected_method=expected_method)
    return {
        "mean_social_cost": float(s["mean_social_cost"]),
        "cvar90_social_cost": float(s["cvar90_social_cost"]),
        "service_gini": float(s["mean_service_gini"]),
        "served_ratio": float(s["mean_served_ratio"]),
        "faithfulness": float(fc.mean()) if len(fc) else float("nan"),
    }


def exp_core(agents, cfg, eval_seeds, faith_seeds):
    keys = ["mean_social_cost", "cvar90_social_cost", "mean_service_gini", "mean_served_ratio"]
    perf = {k: [] for k in keys}; faith = []
    for ag in agents:
        s, _ = evaluate_policy(ag, cfg, eval_seeds)
        for k in keys:
            perf[k].append(float(s[k]))
        fc = faithfulness(ag, cfg, faith_seeds,
                          expected_method=lambda o, e, a=ag: a.explain_expected(o, e))
        faith.append(float(fc.mean()) if len(fc) else float("nan"))

    # FULL metric rows for every heuristic (single consistent source -> fills the
    # comparison table; heuristics use the model-agnostic counterfactual for faith)
    heuristics_full = {}
    for P in BASELINES():
        heuristics_full[P.name] = _full_metric_row(P, cfg, eval_seeds, faith_seeds)

    return {
        "mean_social_cost": perf["mean_social_cost"],
        "cvar90_social_cost": perf["cvar90_social_cost"],
        "service_gini": perf["mean_service_gini"],
        "served_ratio": perf["mean_served_ratio"],
        "faithfulness": faith,
        "random_explanation_floor": random_explanation_floor(cfg, faith_seeds),
        "heuristics_full_metrics": heuristics_full,
    }


# ----------------------------------------------------------------------------
# EXPERIMENT 2 — coordination ablation (value of inter-org transfer)
# ----------------------------------------------------------------------------
def exp_coordination_ablation(cfg, seeds, eval_seeds, n_updates, eps_per_update,
                              n_workers, agents_on=None):
    """Fair ablation: identical budget/seeds, only allow_transfer differs.
    agents_on (transfer ON) may be reused; transfer-OFF is trained here."""
    cfg_on = replace(cfg, allow_transfer=True)
    cfg_off = replace(cfg, allow_transfer=False)
    if agents_on is None:
        agents_on = train_agents(cfg_on, seeds, n_updates, eps_per_update, n_workers)
    print("  [ablation] training transfer-OFF agents (matched budget)...")
    # REPRODUCIBILITY FIX: give the ablation-off arm an explicit, isolated
    # base_seed that does not depend on _collect_round state accumulated by the
    # reused agents_on. This ensures same seed → same OFF-agent regardless of
    # what happened in the main training arm.
    agents_off = []
    for sd in seeds:
        # train_env_seed=sd: the OFF arm sees the SAME training scenario stream
        # as the ON arm of seed sd (matched ablation); only allow_transfer differs.
        acfg = AgentConfig(seed=sd + 100_000, train_env_seed=sd, hidden_dim=128,
                           episodes_per_update=eps_per_update, n_workers=n_workers,
                           device="cpu", risk_neutral=True, risk_coef=0.0)
        ag = CoordinatedMAPPO(cfg_off, acfg); ag.name = "coordinated_MARL_no_transfer"
        ag.train(n_updates=n_updates, verbose=False)
        agents_off.append(ag)
        print(f"    [ablation-off] seed {sd} done")
    on_costs = [float(evaluate_policy(a, cfg_on, eval_seeds)[0]["mean_social_cost"]) for a in agents_on]
    off_costs = [float(evaluate_policy(a, cfg_off, eval_seeds)[0]["mean_social_cost"]) for a in agents_off]
    gain = 100.0 * (np.mean(off_costs) - np.mean(on_costs)) / np.mean(off_costs)
    return {"transfer_on_cost": on_costs, "transfer_off_cost": off_costs,
            "coordination_value_pct": float(gain)}


# ----------------------------------------------------------------------------
# EXPERIMENT 3 — generalization (zero-shot OOD, scarcity spectrum, stress)
# ----------------------------------------------------------------------------
def exp_generalization(agents, cfg, eval_seeds):
    rf = RegimeFactory(cfg)
    heuristics = [DeprivationPriorityPolicy(), BalancingTransferPolicy()]

    def agent_cost(c):
        return float(np.mean([evaluate_policy(a, c, eval_seeds)[0]["mean_social_cost"] for a in agents]))
    def best_heur(c):
        return float(min(evaluate_policy(P, c, eval_seeds)[0]["mean_social_cost"] for P in heuristics))
    def agent_served(c):
        return float(np.mean([evaluate_policy(a, c, eval_seeds)[0]["mean_served_ratio"] for a in agents]))
    def row(c, served=False):
        a, h = agent_cost(c), best_heur(c)
        d = {"agent": a, "best_heuristic": h, "advantage_pct": 100.0 * (h - a) / h}
        if served:
            d["served_ratio"] = agent_served(c)
        return d

    zero_shot = {name: row(c) for name, c in rf.generalization_regimes().items()}
    spectrum = {name: row(c, served=True) for name, c in rf.scarcity_regimes().items()}
    stress = {
        "extreme_scarce": row(replace(cfg, scarcity_factor=0.4)),
        "extreme_burst":  row(replace(cfg, burst_prob=0.60)),
    }
    return {"zero_shot_ood": zero_shot, "scarcity_spectrum": spectrum,
            "stress_test": stress,
            "scale_generalization": "not_supported_fixed_input_dim (honest limitation)"}


# ----------------------------------------------------------------------------
# EXPERIMENT 4 — statistical significance (multi-seed)
# ----------------------------------------------------------------------------
def exp_statistics(stat_agents, cfg, eval_seeds, faith_seeds):
    """Single authoritative multi-seed evaluation. Records, from the SAME run:
      - per-scenario agent cost (avg over seed-agents) vs each heuristic, with
        Mann-Whitney p, Cliff's delta, bootstrap 95% CI of the advantage;
      - FULL metric summary (mean cost, CVaR90, gini, served, faithfulness) for
        the agent AND every heuristic, so the main results table is consistent
        and complete (no missing cells, single source of truth)."""
    # per-scenario agent cost (avg over seed-agents) for significance testing
    agent_costs = np.array([
        float(np.mean([evaluate_policy(a, cfg, [s])[1][0].social_cost for a in stat_agents]))
        for s in eval_seeds])

    results = {}
    for P in (DeprivationPriorityPolicy(), BalancingTransferPolicy(), GreedyProportionalPolicy()):
        rival = np.array([float(evaluate_policy(P, cfg, [s])[1][0].social_cost) for s in eval_seeds])
        U, p = mannwhitneyu(agent_costs, rival, alternative="less")
        d = cliffs_delta(agent_costs, rival)
        lo, hi = bootstrap_ci(rival - agent_costs)
        results[P.name] = {"agent_mean": float(agent_costs.mean()),
                           "rival_mean": float(rival.mean()), "p_value": float(p),
                           "cliffs_delta": float(d), "ci95_advantage": [lo, hi]}

    # agent faithfulness across seeds
    faith_vals = []
    for ag in stat_agents:
        fc = faithfulness(ag, cfg, faith_seeds,
                          expected_method=lambda o, e, a=ag: a.explain_expected(o, e))
        if len(fc):
            faith_vals.append(float(fc.mean()))
    flo, fhi = bootstrap_ci(faith_vals)

    # FULL metric table — agent (avg over seeds) and every heuristic, same eval set
    def agent_metric(key):
        return float(np.mean([evaluate_policy(a, cfg, eval_seeds)[0][key] for a in stat_agents]))
    metric_keys = {"mean_social_cost": "mean", "cvar90_social_cost": "cvar90",
                   "mean_service_gini": "gini", "mean_served_ratio": "served"}
    metric_table = {"coordinated_MARL": {
        out: agent_metric(k) for k, out in metric_keys.items()}}
    metric_table["coordinated_MARL"]["faithfulness"] = float(np.mean(faith_vals))
    for P in (DeprivationPriorityPolicy(), BalancingTransferPolicy(), GreedyProportionalPolicy()):
        s, _ = evaluate_policy(P, cfg, eval_seeds)
        fc = faithfulness(P, cfg, faith_seeds)   # model-agnostic for heuristics
        metric_table[P.name] = {out: float(s[k]) for k, out in metric_keys.items()}
        metric_table[P.name]["faithfulness"] = float(fc.mean()) if len(fc) else float("nan")

    return {"n_seeds": len(stat_agents), "n_eval_scenarios": len(eval_seeds),
            "performance_vs_heuristics": results,
            "faithfulness_multiseed": {"mean": float(np.mean(faith_vals)),
                                       "ci95": [flo, fhi],
                                       "floor": random_explanation_floor(cfg, faith_seeds)},
            "full_metric_table": metric_table}


# ----------------------------------------------------------------------------
# EXPERIMENT 5 — convergence (learning curves; is training long enough?)
# ----------------------------------------------------------------------------
def exp_convergence(histories, tail_frac: float = 0.2):
    """Quantify whether training converged, from per-agent learning curves.

    For each seed we take train_mean_cost over updates. We report the mean curve
    (across seeds) and a convergence metric: the improvement still happening in
    the LAST `tail_frac` of training, relative to the TOTAL improvement. A small
    tail-improvement (<~5%) indicates the curve has flattened (converged); a large
    one indicates training was cut short and longer training would help.
    """
    curves = [np.asarray(h["train_mean_cost"], dtype=float) for h in histories
              if h.get("train_mean_cost")]
    if not curves:
        return {"error": "no history captured"}
    L = min(len(c) for c in curves)
    curves = np.stack([c[:L] for c in curves])          # (n_seeds, n_updates)
    mean_curve = curves.mean(axis=0)
    std_curve = curves.std(axis=0)

    start = float(mean_curve[0])
    end = float(mean_curve[-1])
    total_improvement = start - end                      # cost goes DOWN
    tail_start = int((1.0 - tail_frac) * L)
    tail_improvement = float(mean_curve[tail_start] - end)
    tail_ratio = (tail_improvement / total_improvement) if abs(total_improvement) > 1e-9 else float("nan")

    return {
        "n_updates": int(L),
        "n_seeds": int(curves.shape[0]),
        "start_cost": start,
        "end_cost": end,
        "total_improvement": float(total_improvement),
        "tail_improvement": tail_improvement,
        "tail_improvement_ratio": float(tail_ratio),   # <~0.05 => converged
        "converged": bool(tail_ratio < 0.05),
        # full curves saved for plotting (mean ± std)
        "mean_curve": [float(x) for x in mean_curve],
        "std_curve": [float(x) for x in std_curve],
    }



def run_all(out_path="master_results.json", cfg=None,
            seeds=tuple(range(10)), n_updates=600, eps_per_update=16, n_workers=8,
            eval_seeds=None, faith_seeds=None, do_statistics=True):
    """Run the full suite and serialize to out_path.

    Single unified seed set: the SAME trained agents feed core metrics, convergence,
    generalization, AND statistics — so every number in the paper comes from one
    consistent source (no 3-seed vs 10-seed discrepancy). Set do_statistics=False
    to skip the significance tests during quick checks.
    """
    cfg = cfg or default_env()
    eval_seeds = eval_seeds or list(range(9000, 9000 + 60))
    faith_seeds = faith_seeds or list(range(9100, 9100 + 25))
    eps = max(eps_per_update, n_workers)

    master = {
        "regime": {"scarcity": cfg.scarcity_factor, "burst": cfg.burst_prob,
                   "n_orgs": cfg.n_orgs, "n_districts": cfg.n_districts, "horizon": cfg.horizon},
        "config": {"seeds": list(seeds), "n_updates": n_updates, "eps_per_update": eps,
                   "n_workers": n_workers, "device": "cpu"},
    }

    # Train ONCE; reuse everywhere (single consistent source)
    print(f"[1/5] Training {len(seeds)} agents (single unified set)...")
    agents, histories = train_agents(
        cfg, seeds, n_updates, eps, n_workers, return_history=True)

    print("[2/5] Core metrics (agent + all heuristics, full metrics)...")
    master["agent_core"] = exp_core(agents, cfg, eval_seeds, faith_seeds)

    print("[3/5] Convergence (learning curves)...")
    master["convergence"] = exp_convergence(histories)

    print("[4/5] Coordination ablation...")
    master["coordination_ablation"] = exp_coordination_ablation(
        cfg, seeds, eval_seeds, n_updates, eps, n_workers, agents_on=agents)

    print("[5/5] Generalization...")
    master["generalization"] = exp_generalization(agents, cfg, eval_seeds)

    if do_statistics:
        print("[+] Statistical significance (same agents)...")
        master["statistical_tests"] = exp_statistics(agents, cfg, eval_seeds, faith_seeds)
    else:
        print("[+] Statistics skipped (do_statistics=False).")

    with open(out_path, "w") as f:
        json.dump(master, f, indent=2)
    print(f"\nSaved: {out_path} (exists={os.path.exists(out_path)})")
    return master


if __name__ == "__main__":
    # Quick smoke (tiny) — NOT paper settings; verifies the suite flows end-to-end.
    run_all(out_path="smoke_results.json", seeds=(0, 1),
            n_updates=8, eps_per_update=4, n_workers=1,
            eval_seeds=list(range(9000, 9006)), faith_seeds=list(range(9100, 9103)),
            do_statistics=True)
