# Build master_results.json from existing trained agents (NO retraining)
import json, os, numpy as np
from experiments import (default_env, exp_core, exp_statistics,
                         exp_generalization, exp_coordination_ablation)

def build_master_from_agents(agents, cfg, seeds,
                             out_path="master_results.json",
                             n_updates=600, eps_per_update=16, n_workers=8,
                             eval_seeds=None, faith_seeds=None,
                             do_ablation=True):
    eval_seeds  = eval_seeds  or list(range(9000, 9060))
    faith_seeds = faith_seeds or list(range(9100, 9125))
    eps = max(eps_per_update, n_workers)
    seeds = tuple(seeds)

    master = {
        "regime": {"scarcity": cfg.scarcity_factor, "burst": cfg.burst_prob,
                   "n_orgs": cfg.n_orgs, "n_districts": cfg.n_districts,
                   "horizon": cfg.horizon},
        "config": {"seeds": list(seeds), "n_updates": n_updates,
                   "eps_per_update": eps, "n_workers": n_workers,
                   "device": "cpu", "note": "built from pre-trained agents"},
    }
    print("[1/4] Core metrics (agent + heuristics)...")
    master["agent_core"] = exp_core(agents, cfg, eval_seeds, faith_seeds)

    if do_ablation:
        print("[2/4] Coordination ablation (trains transfer-OFF agents; the 'dirty' arm)...")
        master["coordination_ablation"] = exp_coordination_ablation(
            cfg, seeds, eval_seeds, n_updates, eps, n_workers, agents_on=agents)

    print("[3/4] Generalization...")
    master["generalization"] = exp_generalization(agents, cfg, eval_seeds)

    print("[4/4] Statistics (same agents)...")
    master["statistical_tests"] = exp_statistics(agents, cfg, eval_seeds, faith_seeds)

    # convergence skipped (needs histories not captured in this run)
    master["convergence"] = {"converged": None, "note": "histories not captured; run separately"}

    with open(out_path, "w") as f:
        json.dump(master, f, indent=2)
    print(f"\nSaved: {out_path}  exists={os.path.exists(out_path)}")
    return master

if __name__ == "__main__":
    # quick test: tiny agents, no ablation (fast), just prove the path works
    from experiments import train_agents
    cfg = default_env()
    ags = train_agents(cfg, range(2), n_updates=6, eps_per_update=4, n_workers=1)
    m = build_master_from_agents(ags, cfg, range(2),
                                 out_path="smoke_master.json",
                                 eval_seeds=list(range(9000,9006)),
                                 faith_seeds=list(range(9100,9103)),
                                 do_ablation=False)
    print("core mean :", round(np.mean(m['agent_core']['mean_social_cost']),0))
    st = list(m['statistical_tests']['performance_vs_heuristics'].values())[0]
    print("stat mean :", round(st['agent_mean'],0), "(should match)")
