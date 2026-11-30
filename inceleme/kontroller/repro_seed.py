import sys, json, pickle, numpy as np, torch, collections
sys.path.insert(0, '/home/user/Karardestek')
torch.set_num_threads(1)
from disaster_env import evaluate_policy, DisasterAllocationEnv
from experiments import default_env, train_agents, faithfulness
seed = int(sys.argv[1]); out = sys.argv[2]
cfg = default_env()
ags, hist = train_agents(cfg, [seed], n_updates=2500, eps_per_update=16, n_workers=1, return_history=True)
ag = ags[0]
s,_ = evaluate_policy(ag, cfg, list(range(9000,9060)))
fc = faithfulness(ag, cfg, list(range(9100,9125)), expected_method=lambda o,e: ag.explain_expected(o,e))
# action usage diagnostics on the eval bank
cnt = collections.Counter()
for sd in range(9000,9060):
    env = DisasterAllocationEnv(cfg); obs = env.reset(episode_seed=sd); done=False
    while not done:
        a = ag.act(obs, env)
        for k in a: cnt[(int(a[k][0]), int(a[k][1]))] += 1
        obs,_,done,_ = env.step(a)
res = {"seed": seed, "mean": s["mean_social_cost"], "cvar": s["cvar90_social_cost"],
       "served": s["mean_served_ratio"], "faith": float(fc.mean()),
       "train_start": hist[0]["train_mean_cost"][0], "train_end": hist[0]["train_mean_cost"][-1],
       "action_counts": {f"{k[0]},{k[1]}": v for k,v in cnt.most_common()}}
json.dump(res, open(out,"w"), indent=1)
pickle.dump({k: v.cpu().numpy() for k,v in ag.actor.state_dict().items()}, open(out+".pkl","wb"))
print(json.dumps(res))
