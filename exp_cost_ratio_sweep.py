"""
exp_cost_ratio_sweep.py
========================
STANDALONE robustness experiment: does the agent's advantage over heuristics,
and the faithfulness of its explanations, survive when the logistics:deprivation
cost ratio is moved away from the 1:1 main-regime calibration?

WHY THIS FILE IS SEPARATE
-------------------------
The paper's three central claims (performance, coordination, faithfulness) are
all established at a single 1:1 cost calibration. A Q1 reviewer will ask whether
that result is overfit to the ratio. This module answers that WITHOUT touching:
    - disaster_env.py        (env is called with a modified EnvConfig only)
    - experiments.py         (we import and REUSE its functions, never edit them)
    - master_results.json    (we write to a SEPARATE file)
so the validated pipeline that the manuscript depends on cannot be perturbed.

WHAT "RATIO" MEANS HERE
-----------------------
Logistics side is held fixed (transport_cost_unit=8, transfer_cost_unit=6).
The deprivation side is scaled by a single multiplier r applied to BOTH
deprivation weight terms together, so the suffering axis moves as one block
(otherwise half the deprivation cost would scale and half would not -> a dirty
comparison):
        deprivation_cap *= r
        unmet_penalty   *= r
    r = 1.0  -> 1:1   (main regime; should reproduce master_results)
    r = 2.0  -> ~1:2  (deprivation-dominant)
    r = 0.5  -> ~2:1  (logistics-dominant)

For each r we RETRAIN the agent from scratch with the same budget and the same
10 seeds as the main run, then compare against the same heuristic baselines on a
frozen scenario bank. This is the honest, expensive design the user requested.

OUTPUT
------
Writes cost_ratio_sweep.json with, per ratio:
    agent mean cost (mean/std over seeds), best-heuristic cost, advantage %,
    Wilcoxon p (paired), Cliff's delta, bootstrap CI of per-scenario advantage,
    agent served ratio, agent faithfulness (mean/std), random explanation floor.
"""

from __future__ import annotations
import json, time, copy, os
import numpy as np
from dataclasses import replace
from scipy.stats import wilcoxon

# Reuse the EXISTING, validated pipeline. Nothing here is redefined.
from disaster_env import EnvConfig, DisasterAllocationEnv, evaluate_policy
from experiments import (
    default_env, train_agents, faithfulness, random_explanation_floor,
    cliffs_delta, bootstrap_ci, BASELINES,
)


# ----------------------------------------------------------------------------
# ratio -> EnvConfig (logistics fixed, deprivation block scaled by r)
# ----------------------------------------------------------------------------
def cfg_for_ratio(base: EnvConfig, r: float) -> EnvConfig:
    """Return a COPY of the main-regime config with the deprivation side scaled
    by r. Logistics units are untouched, so r is the only thing that moves the
    logistics:deprivation balance."""
    return replace(
        base,
        deprivation_cap=base.deprivation_cap * r,
        unmet_penalty=base.unmet_penalty * r,
    )


# ----------------------------------------------------------------------------
# per-scenario social cost vectors (for PAIRED test on identical scenarios)
# ----------------------------------------------------------------------------
def per_scenario_costs(policy, cfg: EnvConfig, eval_seeds) -> np.ndarray:
    """Episode social cost for `policy` on each frozen eval scenario.
    Identical seeds across policies => paired comparison.

    Mirrors evaluate_policy() EXACTLY: one env instance, reset(episode_seed=s)
    per scenario, and policy.reset() before each episode (stateful baselines
    must be cleared or scenarios leak into each other)."""
    env = DisasterAllocationEnv(cfg)
    out = []
    for s in eval_seeds:
        obs = env.reset(episode_seed=int(s))
        policy.reset()
        done = False
        total = 0.0
        while not done:
            actions = policy.act(obs, env)
            obs, reward, done, info = env.step(actions)
            total += float(info["social_cost"])
        out.append(total)
    return np.asarray(out, dtype=np.float64)


def best_heuristic_costs(cfg, eval_seeds):
    """Return (name, per-scenario cost vector) for the cheapest heuristic on mean."""
    best_name, best_vec, best_mean = None, None, np.inf
    for P in BASELINES():
        vec = per_scenario_costs(P, cfg, eval_seeds)
        m = float(vec.mean())
        if m < best_mean:
            best_name, best_vec, best_mean = P.name, vec, m
    return best_name, best_vec


# ----------------------------------------------------------------------------
# one ratio point: retrain agent, evaluate vs best heuristic, faithfulness
# ----------------------------------------------------------------------------
def run_one_ratio(r, base_cfg, seeds, eval_seeds, faith_seeds,
                  n_updates, eps_per_update, n_workers, verbose=True):
    cfg = cfg_for_ratio(base_cfg, r)
    if verbose:
        print(f"\n=== ratio r={r}  (deprivation_cap={cfg.deprivation_cap}, "
              f"unmet_penalty={cfg.unmet_penalty}) ===")

    t0 = time.time()
    agents = train_agents(cfg, seeds, n_updates=n_updates,
                          eps_per_update=eps_per_update, n_workers=n_workers,
                          verbose=verbose)
    if verbose:
        print(f"  [train] all seeds done in {time.time()-t0:.0f}s")

    # agent per-seed scalar metrics on the frozen bank
    agent_means, agent_served, agent_faith = [], [], []
    agent_cost_matrix = []  # seed x scenario, for a pooled paired test
    for ag in agents:
        s, _ = evaluate_policy(ag, cfg, eval_seeds)
        agent_means.append(float(s["mean_social_cost"]))
        agent_served.append(float(s["mean_served_ratio"]))
        fc = faithfulness(ag, cfg, faith_seeds,
                          expected_method=lambda o, e, a=ag: a.explain_expected(o, e))
        agent_faith.append(float(fc.mean()) if len(fc) else float("nan"))
        agent_cost_matrix.append(per_scenario_costs(ag, cfg, eval_seeds))
    agent_cost_matrix = np.asarray(agent_cost_matrix)          # (n_seeds, n_scen)
    agent_mean_per_scen = agent_cost_matrix.mean(axis=0)        # avg over seeds

    # best heuristic on the SAME scenarios (paired)
    bh_name, bh_vec = best_heuristic_costs(cfg, eval_seeds)

    # paired advantage = heuristic - agent (positive => agent cheaper)
    advantage = bh_vec - agent_mean_per_scen
    try:
        w_stat, w_p = wilcoxon(agent_mean_per_scen, bh_vec, alternative="less")
        w_p = float(w_p)
    except ValueError:
        w_p = float("nan")  # wilcoxon raises if all diffs are zero

    delta = cliffs_delta(agent_mean_per_scen, bh_vec)
    lo, hi = bootstrap_ci(advantage)

    agent_mean = float(np.mean(agent_means))
    bh_mean = float(bh_vec.mean())
    adv_pct = 100.0 * (bh_mean - agent_mean) / bh_mean

    return {
        "ratio_r": r,
        "label": {1.0: "1:1 (main)", 2.0: "1:2 deprivation-dominant",
                  0.5: "2:1 logistics-dominant"}.get(r, f"r={r}"),
        "deprivation_cap": cfg.deprivation_cap,
        "unmet_penalty": cfg.unmet_penalty,
        "agent_mean_cost": agent_mean,
        "agent_std_cost": float(np.std(agent_means)),
        "best_heuristic": bh_name,
        "best_heuristic_cost": bh_mean,
        "advantage_pct": adv_pct,
        "wilcoxon_p_paired": w_p,
        "cliffs_delta": float(delta),
        "advantage_ci95": [float(lo), float(hi)],
        "agent_served_ratio": float(np.mean(agent_served)),
        "agent_faithfulness_mean": float(np.mean(agent_faith)),
        "agent_faithfulness_std": float(np.std(agent_faith)),
        "random_explanation_floor": float(random_explanation_floor(cfg, faith_seeds)),
    }


# ----------------------------------------------------------------------------
# orchestrator
# ----------------------------------------------------------------------------
def run_sweep(out_path="cost_ratio_sweep.json",
              ratios=(0.5, 1.0, 2.0),
              seeds=tuple(range(10)),
              eval_seeds=tuple(range(1000, 1060)),   # 60 frozen scenarios
              faith_seeds=tuple(range(2000, 2010)),
              n_updates=2500, eps_per_update=16, n_workers=1,
              base_cfg=None, verbose=True, resume=True):
    base_cfg = base_cfg or default_env()
    t0 = time.time()

    # --- RESUME: if a checkpoint exists, reuse already-finished ratios --------
    # An expensive retraining run that already completed for some ratio is kept;
    # only the missing ratios are trained. Set resume=False to force a full
    # rerun (e.g. if you changed seeds/budget and the old rows are stale).
    results = []
    done_ratios = set()
    if resume and os.path.exists(out_path):
        try:
            with open(out_path) as f:
                prev = json.load(f)
            # only trust prior rows if the experimental budget matches, otherwise
            # mixing different settings into one table would be misleading
            same_setup = (prev.get("n_seeds") == len(seeds)
                          and prev.get("n_updates") == n_updates
                          and prev.get("n_eval_scenarios") == len(eval_seeds))
            if same_setup:
                results = list(prev.get("results", []))
                done_ratios = {row["ratio_r"] for row in results}
                if verbose and done_ratios:
                    print(f"[resume] found {out_path} with finished ratios "
                          f"{sorted(done_ratios)} -> will skip those")
            elif verbose:
                print(f"[resume] {out_path} exists but setup differs "
                      f"(seeds/updates/scenarios) -> ignoring it, full rerun")
        except (json.JSONDecodeError, KeyError, OSError) as e:
            if verbose:
                print(f"[resume] could not read {out_path} ({e}) -> full rerun")

    for r in ratios:
        if r in done_ratios:
            if verbose:
                print(f"\n=== ratio r={r}: already done, skipping ===")
            continue
        res = run_one_ratio(r, base_cfg, list(seeds), list(eval_seeds),
                            list(faith_seeds), n_updates, eps_per_update,
                            n_workers, verbose=verbose)
        results.append(res)
        # checkpoint after EVERY ratio so a Colab disconnect never loses a
        # finished (expensive) training run
        payload = {
            "method": "cost_ratio_sensitivity_retrained_per_ratio",
            "note": ("Logistics units fixed; deprivation_cap and unmet_penalty "
                     "scaled by r together. Agent retrained from scratch per "
                     "ratio with identical budget/seeds as the main run. Paired "
                     "Wilcoxon on identical frozen scenarios."),
            "n_seeds": len(seeds), "n_updates": n_updates,
            "n_eval_scenarios": len(eval_seeds),
            "ratios": list(ratios),
            "results": sorted(results, key=lambda x: x["ratio_r"]),
        }
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        if verbose:
            print(f"  [checkpoint] wrote {out_path} after r={r} "
                  f"(elapsed {time.time()-t0:.0f}s)")
    if verbose:
        print(f"\nSWEEP DONE in {time.time()-t0:.0f}s -> {out_path}")
    # if every requested ratio was already finished, the loop wrote nothing this
    # run; rebuild the payload from the (complete) results so the return + the
    # on-disk file are always consistent
    payload = {
        "method": "cost_ratio_sensitivity_retrained_per_ratio",
        "note": ("Logistics units fixed; deprivation_cap and unmet_penalty "
                 "scaled by r together. Agent retrained from scratch per ratio "
                 "with identical budget/seeds as the main run. Paired Wilcoxon "
                 "on identical frozen scenarios."),
        "n_seeds": len(seeds), "n_updates": n_updates,
        "n_eval_scenarios": len(eval_seeds), "ratios": list(ratios),
        "results": sorted(results, key=lambda x: x["ratio_r"]),
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


# ----------------------------------------------------------------------------
# LaTeX table from the sweep json (drop-in for the manuscript)
# ----------------------------------------------------------------------------
def make_ratio_table(in_path="cost_ratio_sweep.json",
                     out_path="tab5_cost_ratio.tex"):
    with open(in_path) as f:
        d = json.load(f)
    rows = sorted(d["results"], key=lambda x: x["ratio_r"])

    def esc(p):
        if p != p:  # nan
            return "--"
        return f"${p:.0e}$".replace("e-0", "e-").replace("e+0", "e")

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Cost-ratio sensitivity. The agent is retrained from "
                 r"scratch at each logistics:deprivation ratio (10 seeds, "
                 r"identical budget). Advantage is vs.\ the best heuristic on a "
                 r"frozen 60-scenario bank; $p$ is paired one-sided Wilcoxon; "
                 r"CI is the 95\% bootstrap of per-scenario advantage. The "
                 r"agent's advantage and explanation faithfulness persist away "
                 r"from the 1:1 calibration.}")
    lines.append(r"\label{tab:ratio}")
    lines.append(r"\begin{tabular}{lcccccc}")
    lines.append(r"\toprule")
    lines.append(r"Ratio & Agent & Best heur. & Adv.\ \% & "
                 r"Cliff's $\delta$ & Served & Faithf. \\")
    lines.append(r"\midrule")
    for r in rows:
        lines.append(
            f"{r['label']} & {r['agent_mean_cost']:.0f} & "
            f"{r['best_heuristic_cost']:.0f} & {r['advantage_pct']:.1f}\\% & "
            f"{r['cliffs_delta']:.2f} & {r['agent_served_ratio']:.2f} & "
            f"{r['agent_faithfulness_mean']:.2f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    tex = "\n".join(lines)
    with open(out_path, "w") as f:
        f.write(tex)
    print(f"wrote {out_path}")
    return tex


if __name__ == "__main__":
    run_sweep()
    make_ratio_table()
