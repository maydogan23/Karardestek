# Same as repro_seed.py but training draws FRESH scenarios every update
# (persistent env RNG seeded by the agent seed), to measure the impact of the
# fixed-16-scenario training issue.
import sys, json, numpy as np, torch
sys.path.insert(0, '/home/user/Karardestek')
torch.set_num_threads(1)
import agent_mappo
from dataclasses import replace
from disaster_env import DisasterAllocationEnv, evaluate_policy
orig = agent_mappo.CoordinatedMAPPO._collect_sequential
def patched(self, n_episodes):
    if not hasattr(self, "_train_env"):
        self._train_env = DisasterAllocationEnv(replace(self.env_cfg, seed=self.acfg.seed + 777))
        self._train_env.rng = np.random.default_rng(10_000 + self.acfg.seed)
    real = agent_mappo.DisasterAllocationEnv
    agent_mappo.DisasterAllocationEnv = lambda cfg: self._train_env
    try: return orig(self, n_episodes)
    finally: agent_mappo.DisasterAllocationEnv = real
agent_mappo.CoordinatedMAPPO._collect_sequential = patched
from experiments import default_env, train_agents, faithfulness
seed = int(sys.argv[1]); out = sys.argv[2]
cfg = default_env()
ag = train_agents(cfg, [seed], n_updates=2500, eps_per_update=16, n_workers=1)[0]
s,_ = evaluate_policy(ag, cfg, list(range(9000,9060)))
fc = faithfulness(ag, cfg, list(range(9100,9125)), expected_method=lambda o,e: ag.explain_expected(o,e))
res = {"seed": seed, "variant": "fresh_scenarios", "mean": s["mean_social_cost"],
       "cvar": s["cvar90_social_cost"], "served": s["mean_served_ratio"], "faith": float(fc.mean())}
json.dump(res, open(out,"w"), indent=1); print(json.dumps(res))
