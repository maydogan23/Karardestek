"""Train ONE agent with the fixed training-scenario sampler and save it.

Usage: python rerun_fixed/train_one.py <arm> <seed> [ratio]
  arm = on   : main agent (transfer allowed)
  arm = off  : transfer-OFF ablation agent (same scenario stream as `on`)
  ratio      : cost-ratio multiplier r (default 1.0 = main regime)
Writes rerun_fixed/agents/<arm>_r<ratio>_s<seed>.pkl  (actor weights + history).
"""
import os, sys, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch
torch.set_num_threads(1)
from dataclasses import replace
from experiments import default_env
from exp_cost_ratio_sweep import cfg_for_ratio
from agent_mappo import AgentConfig, CoordinatedMAPPO

arm, seed = sys.argv[1], int(sys.argv[2])
r = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
N_UPDATES, EPS = 2500, 16
out = os.path.join(HERE, "agents", f"{arm}_r{r}_s{seed}.pkl")
if os.path.exists(out):
    print("exists, skip", out); sys.exit(0)

cfg = cfg_for_ratio(default_env(), r)
if arm == "on":
    acfg = AgentConfig(seed=seed, episodes_per_update=EPS, n_workers=1,
                       risk_neutral=True, risk_coef=0.0)
elif arm == "off":
    cfg = replace(cfg, allow_transfer=False)
    acfg = AgentConfig(seed=seed + 100_000, train_env_seed=seed, episodes_per_update=EPS,
                       n_workers=1, risk_neutral=True, risk_coef=0.0)
else:
    raise SystemExit("arm must be on/off")
t0 = time.time()
ag = CoordinatedMAPPO(cfg, acfg)
hist = ag.train(n_updates=N_UPDATES, verbose=False)
blob = {"hidden_dim": acfg.hidden_dim, "arm": arm, "seed": seed, "ratio": r,
        "n_updates": N_UPDATES, "eps_per_update": EPS,
        "weights": ag._actor_weights_cpu(),
        "train_mean_cost": hist["train_mean_cost"]}
pickle.dump(blob, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
print(f"done {out} in {time.time()-t0:.0f}s  final train cost {hist['train_mean_cost'][-1]:.1f}")
