import sys, numpy as np, torch
sys.path.insert(0, '/home/user/Karardestek'); torch.set_num_threads(1)
from experiments import default_env, faithfulness
from agent_mappo import AgentConfig, CoordinatedMAPPO
from cell_explanation_extension import explanation_panel, _gini
cfg = default_env(); fs = list(range(9100,9125))
# UNTRAINED agent: near-uniform action distribution -> "structural" baseline
ua = CoordinatedMAPPO(cfg, AgentConfig(seed=0))
fc = faithfulness(ua, cfg, fs, expected_method=lambda o,e: ua.explain_expected(o,e))
print(f"untrained-agent fidelity (same explain_expected): {fc.mean():.3f}")
p = explanation_panel(ua, cfg, fs[:10])
print("untrained-agent panel:", {k: round(v,3) for k,v in p.items()})
rng = np.random.default_rng(0)
print("Gini of a random U(0,1) 12-vector (avg):", round(np.mean([_gini(rng.random(12)) for _ in range(5000)]),3))
print("Gini of a uniform 12-vector:", _gini(np.ones(12)))
