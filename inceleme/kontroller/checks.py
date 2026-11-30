import sys, time, numpy as np
sys.path.insert(0, '/home/user/Karardestek')
from disaster_env import *
from experiments import default_env, BASELINES
from agent_mappo import AgentConfig, CoordinatedMAPPO
cfg = default_env(); ev = list(range(9000, 9060))

print("== 1) Heuristics on master bank ==")
for P in BASELINES():
    s,_ = evaluate_policy(P, cfg, ev)
    print(f"  {P.name:22s} mean={s['mean_social_cost']:.1f} cvar={s['cvar90_social_cost']:.1f} served={s['mean_served_ratio']:.4f} gini={s['mean_service_gini']:.4f}")

print("== 2) Effective scarcity (supply / realized demand) ==")
for name, c in RegimeFactory(cfg).scarcity_regimes().items():
    env = DisasterAllocationEnv(c); rat=[]
    for s in ev[:30]:
        env.reset(episode_seed=s); d = env.demand.sum(); sup = env.inventory.sum(); done=False
        a = {k: np.zeros(env.action_spec()['action_len'],dtype=np.int64) for k in range(c.n_orgs)}
        while not done:
            inv0 = env.inventory.sum(); _,_,done,info = env.step(a)
            sup += info['inventory'].sum()-inv0 if not done else 0
            d += info['next_demand'].sum() if not done else 0
        rat.append(env._init_stock_each*c.n_orgs/ (0.6) / d)  # total planned supply / realized demand
    print(f"  {name:9s} nominal kappa={c.scarcity_factor}  effective supply/demand={np.mean(rat):.3f}")

print("== 3) Training scenarios identical across updates? (n_workers=1) ==")
ag = CoordinatedMAPPO(cfg, AgentConfig(seed=0, risk_neutral=True))
b1,_ = ag._collect_sequential(16); b2,_ = ag._collect_sequential(16)
ag2 = CoordinatedMAPPO(cfg, AgentConfig(seed=7, risk_neutral=True)); b3,_ = ag2._collect_sequential(16)
dem = lambda b: np.stack([o[1:13] for o in b['obs'][0]])  # noisy demand obs of org 0
print("  update1 vs update2 demand obs identical:", np.allclose(dem(b1), dem(b2)))
print("  seed0 vs seed7 demand obs identical    :", np.allclose(dem(b1), dem(b3)))
t=time.time(); ag.train(n_updates=10, verbose=False); print(f"  10 updates took {time.time()-t:.1f}s")
