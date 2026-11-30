"""
paper_pipeline.py — Single, save-guaranteed pipeline.
Train -> save immediately -> build all results (including convergence) -> save.
Even if the runtime resets, load_agents avoids any retraining.
"""
import json, os, pickle, numpy as np, torch
from experiments import (default_env, train_agents, exp_core, exp_convergence,
                         exp_generalization, exp_statistics, exp_coordination_ablation)
from agent_mappo import CoordinatedMAPPO, AgentConfig


def save_agents(agents, histories, path, hidden_dim=128):
    blob = {"hidden_dim": hidden_dim,
            "weights": [a._actor_weights_cpu() for a in agents],
            "histories": histories}
    with open(path, "wb") as f:
        pickle.dump(blob, f)
    return os.path.getsize(path)


def load_agents(cfg, path):
    b = pickle.load(open(path, "rb"))
    agents = []
    for w in b["weights"]:
        ag = CoordinatedMAPPO(cfg, AgentConfig(seed=0, hidden_dim=b["hidden_dim"], device="cpu"))
        ag.actor.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()})
        ag.actor.eval()
        agents.append(ag)
    return agents, b.get("histories")


def _paired_bootstrap_ci(off_costs, on_costs, n_boot=10000, seed=0):
    """Percentile bootstrap 95% CI for the PAIRED coordination value
    100*(off-on)/off, resampling scenarios with replacement. `off_costs` and
    `on_costs` are per-scenario social costs (same scenario seeds, paired)."""
    rng = np.random.default_rng(seed)
    off = np.asarray(off_costs, float); on = np.asarray(on_costs, float)
    n = len(off); vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        mo = off[idx].mean(); vals[b] = 100.0 * (mo - on[idx].mean()) / mo if mo else 0.0
    point = 100.0 * (off.mean() - on.mean()) / off.mean() if off.mean() else 0.0
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), [float(lo), float(hi)]


def clean_coordination_value(cfg, eval_seeds):
    """Clean, DETERMINISTIC coordination mechanism value + paired bootstrap CI.
    Run the same heuristic policy with transfer ON vs OFF; build a 95% CI
    from the paired per-scenario differences. No training -> no seed leakage."""
    from disaster_env import (evaluate_policy,
                              BalancingTransferPolicy, DeprivationPriorityPolicy)
    from dataclasses import replace
    cfg_on  = replace(cfg, allow_transfer=True)
    cfg_off = replace(cfg, allow_transfer=False)
    out = {}
    for P in [BalancingTransferPolicy(), DeprivationPriorityPolicy()]:
        # fresh policy instance per arm (avoid carried internal state)
        s_on,  rec_on  = evaluate_policy(P.__class__(), cfg_on,  eval_seeds)
        s_off, rec_off = evaluate_policy(P.__class__(), cfg_off, eval_seeds)
        on_per  = [r.social_cost for r in rec_on]
        off_per = [r.social_cost for r in rec_off]
        pt, ci = _paired_bootstrap_ci(off_per, on_per)
        out[P.name] = {"transfer_on": float(s_on["mean_social_cost"]),
                       "transfer_off": float(s_off["mean_social_cost"]),
                       "value_pct": pt, "value_pct_ci95": ci,
                       "on_per_scenario": on_per, "off_per_scenario": off_per}
    bt = out.get("balancing_transfer", list(out.values())[0])
    return {
        "transfer_on_cost": [bt["transfer_on"]],
        "transfer_off_cost": [bt["transfer_off"]],
        "coordination_value_pct": bt["value_pct"],
        "coordination_value_ci95": bt["value_pct_ci95"],
        "method": "clean_deterministic_heuristic_mechanism",
        "per_policy": {k: {kk: vv for kk, vv in v.items()
                           if kk not in ("on_per_scenario", "off_per_scenario")}
                       for k, v in out.items()},
        "note": ("Mechanism value via heuristic transfer on/off, with paired "
                 "scenario-bootstrap 95% CI. See learned_coordination_value for "
                 "the policy-learned coordination contribution."),
    }


def learned_coordination_value(cfg, agents_on, eval_seeds, seeds,
                               n_updates, eps_per_update, n_workers):
    """Coordination ablation: the value of inter-org transfer to the LEARNED policy.
    Reuses the already-trained transfer-ON agents and trains a matched
    transfer-OFF agent set (identical budget/seeds, only allow_transfer differs).
    Reports per-seed costs, mean coordination value, and a paired
    scenario-bootstrap 95% CI on the seed-pooled per-scenario costs."""
    from experiments import exp_coordination_ablation
    res = exp_coordination_ablation(cfg, seeds, eval_seeds, n_updates,
                                    eps_per_update, n_workers, agents_on=agents_on)
    # add a CI from the per-seed cost distributions (paired over seeds)
    on = np.asarray(res["transfer_on_cost"], float)
    off = np.asarray(res["transfer_off_cost"], float)
    rng = np.random.default_rng(0); n = len(on); vals = np.empty(5000)
    for b in range(5000):
        idx = rng.integers(0, n, n); mo = off[idx].mean()
        vals[b] = 100.0 * (mo - on[idx].mean()) / mo if mo else 0.0
    res["coordination_value_ci95_overseeds"] = [float(np.percentile(vals, 2.5)),
                                                float(np.percentile(vals, 97.5))]
    res["method"] = "learned_policy_ablation_matched_budget"
    res["note"] = ("Value of transfer to the LEARNED policy: transfer-OFF agents "
                   "trained with identical budget/seeds; only allow_transfer differs.")
    return res


def build_results(agents, histories, cfg, seeds,
                  n_updates=600, eps_per_update=16, n_workers=8,
                  eval_seeds=None, faith_seeds=None, do_ablation=True,
                  do_learned_ablation=True):
    eval_seeds  = eval_seeds  or list(range(9000, 9060))
    faith_seeds = faith_seeds or list(range(9100, 9125))
    eps = max(eps_per_update, n_workers)
    seeds = tuple(seeds)
    m = {
        "regime": {"scarcity": cfg.scarcity_factor, "burst": cfg.burst_prob,
                   "n_orgs": cfg.n_orgs, "n_districts": cfg.n_districts, "horizon": cfg.horizon},
        "config": {"seeds": list(seeds), "n_updates": n_updates, "eps_per_update": eps,
                   "n_workers": n_workers, "device": "cpu"},
    }
    print("[1/6] Core metrics...");        m["agent_core"] = exp_core(agents, cfg, eval_seeds, faith_seeds)
    print("[2/6] Convergence...");         m["convergence"] = exp_convergence(histories) if histories else {"converged": None}
    print("[3/6] Coordination value (clean heuristic + bootstrap CI)...")
    m["coordination_ablation"] = clean_coordination_value(cfg, eval_seeds)
    if do_learned_ablation:
        print("[4/6] Learned coordination value (training transfer-OFF agents)...")
        try:
            m["coordination_ablation_learned"] = learned_coordination_value(
                cfg, agents, eval_seeds, seeds, n_updates, eps, n_workers)
        except Exception as e:
            m["coordination_ablation_learned"] = {"error": str(e)}
            print("   [warn] learned ablation failed:", e)
    print("[5/6] Generalization...");      m["generalization"] = exp_generalization(agents, cfg, eval_seeds)
    print("[6/6] Statistics...");          m["statistical_tests"] = exp_statistics(agents, cfg, eval_seeds, faith_seeds)
    return m


if __name__ == "__main__":
    # SMOKE: end-to-end test of the whole pipeline at tiny scale
    cfg = default_env()
    ags, hist = train_agents(cfg, range(2), n_updates=6, eps_per_update=4, n_workers=1, return_history=True)
    sz = save_agents(ags, hist, "smoke_agents.pkl")
    print("agents saved:", sz, "byte")
    ags2, hist2 = load_agents(cfg, "smoke_agents.pkl")
    print("agents loaded:", len(ags2))
    m = build_results(ags2, hist2, cfg, range(2),
                      eval_seeds=list(range(9000,9006)),
                      faith_seeds=list(range(9100,9103)), do_ablation=False)
    json.dump(m, open("smoke_master.json","w"), indent=2)
    cm = np.mean(m['agent_core']['mean_social_cost'])
    sm = list(m['statistical_tests']['performance_vs_heuristics'].values())[0]['agent_mean']
    print(f"core={cm:.0f} stat={sm:.0f} AYNI={abs(cm-sm)<1e-6}")
    print("convergence key:", 'converged' in m['convergence'])
    print("ANAHTARLAR:", list(m.keys()))


# ============================================================================
# RESUME-AWARE helpers: everything is saved to disk; an existing step is skipped.
# ============================================================================
def ensure_agents(cfg, seeds, agents_path, n_updates=600, eps_per_update=16,
                  n_workers=1, hidden_dim=128):
    """If agents exist on disk, LOAD them; otherwise train + save immediately.
    Returns (agents, histories) in both cases."""
    import os
    from experiments import train_agents
    if os.path.exists(agents_path) and os.path.getsize(agents_path) > 0:
        print(f"[resume] {agents_path} found -> loading (NO TRAINING).")
        return load_agents(cfg, agents_path)
    print(f"[train] {agents_path} missing -> training {len(list(seeds))} agents...")
    agents, histories = train_agents(cfg, seeds, n_updates, eps_per_update,
                                     n_workers, return_history=True)
    sz = save_agents(agents, histories, agents_path, hidden_dim)
    print(f"[train] SAVED: {agents_path} ({sz} bytes)")
    return agents, histories


def ensure_master(agents, histories, cfg, seeds, master_path,
                  n_updates=600, eps_per_update=16, n_workers=1, force=False):
    """If master_results.json exists, LOAD it; otherwise build + save immediately."""
    import os, json
    if (not force) and os.path.exists(master_path) and os.path.getsize(master_path) > 0:
        print(f"[resume] {master_path} found -> loading.")
        return json.load(open(master_path))
    print(f"[build] building {master_path}...")
    m = build_results(agents, histories, cfg, seeds,
                      n_updates=n_updates, eps_per_update=eps_per_update,
                      n_workers=n_workers)
    json.dump(m, open(master_path, "w"), indent=2)
    print(f"[build] SAVED: {master_path} ({os.path.getsize(master_path)} bytes)")
    return m
