# ============================================================================
# DISASTER RELIEF ALLOCATION — RESEARCH-READY ENVIRONMENT (single file)
# Risk-Grounded Explainable Multi-Agent Resource Allocation for Disaster Response
# Target journal: Omega
# ----------------------------------------------------------------------------
# This file provides EVERYTHING needed around the environment to run:
#   (1) TRAINING            — a clean Dec-POMDP step/reset API + batched rollouts
#   (2) ABLATION            — single-knob regime control (scarcity, risk channel,
#                             coordination on/off, observability, etc.)
#   (3) GENERALIZATION      — train vs. out-of-distribution (OOD) test regimes
#   (4) EVALUATION          — DETERMINISTIC evaluation on a FIXED scenario bank,
#                             policy-agnostic (DRL agents and heuristic baselines
#                             share one `act(observations)` interface)
#   (5) METRICS             — mean cost, CVaR (tail) cost, Gini (fairness
#                             DIAGNOSTIC), served ratio, transfer volume, unmet
#
# It deliberately contains NO neural network / no learning algorithm. Risk
# (CVaR) is applied at the LEARNING level (next file), so risk-neutral and
# risk-averse learners share the SAME environment — a clean ablation in which
# only the learner changes, never the world.
#
# ---------------------------------------------------------------------------
# MODELING DECISIONS AND THEIR LITERATURE GROUNDING (reviewer-defensible):
#   * Multi-organization, decentralized, partial observation -> Dec-POMDP
#       [Lee & Lee 2021, EJOR; Wu et al. 2021, IEEE RA-L].
#   * Own-stock + REAL lateral inter-org transfer (not a shared pool) -> genuine
#     coordination tension, departing from the centralized single-controller of
#       [Feng et al. 2026, Omega] and operationalizing the ship-vs-hold trade-off
#       [Zhang et al. 2024, Annals of OR].
#   * Superlinear (exponential) deprivation cost = human suffering; fairness is
#     EMERGENT (reported via a Gini diagnostic), not a separate objective
#       [Holguin-Veras et al. 2013; van Steenbergen et al. 2025, Transp. Sci.;
#        Yu et al. 2021, ESWA].
#   * Routing excluded (allocation + transfer only): low marginal value of joint
#     routing [Fadaki et al. 2025, TR-E; Vanvuchelen et al. 2024, EJOR].
#   * Controllable scarcity: learning-based allocation pays off mainly under
#     scarcity [Vanvuchelen et al. 2024], so scarcity must be a binding,
#     tunable knob -> dedicated ablation axis.
#   * Calibrated SYNTHETIC, non-stationary bursty demand [Feng et al. 2026];
#     NO real-world deployment is claimed. Demand intensities are parameterized,
#     not drawn from any single proprietary case.
#   * Terminal leftover penalty discourages hoarding / waste of unallocated
#     items [Fadaki et al. 2025].
#
# HONESTY GUARDRAILS (kept explicit in code):
#   - The environment returns RAW social cost; it never "shapes" rewards toward
#     a desired narrative.
#   - Evaluation is deterministic on a frozen scenario bank, so baselines and the
#     proposed method are compared on IDENTICAL demand realizations.
#   - `marginal_deprivation` is exposed as GROUND TRUTH for later explanation-
#     faithfulness measurement; it is computed from the same cost function the
#     environment actually uses (no separate, flattering oracle).
# ============================================================================

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field, replace
from typing import Dict, List, Tuple, Optional, Callable, Any


# ============================================================================
# 1. CONFIGURATION
# ============================================================================
@dataclass
class EnvConfig:
    # --- structural ---
    n_orgs: int = 3                 # K organizations (e.g., 1 GO + 2 NGOs)
    n_districts: int = 12           # N affected districts
    horizon: int = 12               # H decision periods (response phase)

    # --- supply / scarcity (THE binding knob) ---
    # total_supply = scarcity_factor * E[total demand over horizon]
    #   < 1.0 scarce (main regime), ~1.0 moderate, > 1.0 abundant
    scarcity_factor: float = 0.7
    init_supply_share: float = 0.6  # fraction of total supply as initial stock
    replenish_std_frac: float = 0.3 # std of per-period replenishment as frac of mean
    # --- inter-org resource asymmetry (THE coordination knob) ---
    # Initial stock is split UNEVENLY across organizations so that some start
    # over-supplied and others under-supplied relative to the demand near them.
    # Lateral transfer (coordination) is only economically valuable when such an
    # imbalance exists — under perfectly symmetric endowments transfer can only
    # add cost. Real humanitarian operations are characterized by exactly this
    # asymmetry (agencies arrive with different pre-positioned stocks), so a
    # nonzero default makes the coordination ablation meaningful AND realistic.
    # 0.0 -> equal split (legacy symmetric regime); 0.9 -> strongly asymmetric.
    # Total initial supply is PRESERVED regardless of asymmetry, so the scarcity
    # level (the binding constraint) is unchanged — only its distribution shifts.
    inventory_asymmetry: float = 0.7

    # --- demand (calibrated synthetic, non-stationary, bursty) ---
    demand_base_mean: float = 6.0
    demand_base_std: float = 2.0
    burst_prob: float = 0.15        # probability a district surges in a period
    burst_mult: float = 2.5         # surge multiplier (clustered arrivals)
    demand_persistence: float = 0.6 # AR(1) temporal correlation

    # --- costs ---
    # INTERVENTION 2: COST RE-CALIBRATION FOR A GENUINE EFFICIENCY-SUFFERING
    # TRADE-OFF. Previously logistics:deprivation ran ~1:1000, so social cost was
    # effectively one-dimensional (suffering only) and no Pareto trade-off existed.
    # Transport/transfer unit costs are raised and deprivation is bounded
    # (deprivation_cap) so the two axes compete on the SAME order of magnitude.
    # A policy now genuinely trades logistics expenditure against human suffering,
    # which is the central modeling premise of the paper.
    transport_cost_unit: float = 8.0    # logistics cost per unit per unit-distance
    transfer_cost_unit: float = 6.0     # inter-org transfer cost per unit per distance
    deprivation_scale: float = 1.0
    deprivation_growth: float = 0.5     # rate at which per-unit suffering saturates
    deprivation_cap: float = 12.0       # MAX per-unit deprivation weight (saturation ceiling)
    coordination_penalty: float = 0.5   # penalty for redundant double-allocation
    terminal_leftover_penalty: float = 2.0  # per-unit penalty for hoarded leftover stock
    unmet_penalty: float = 2.0  # per-unit DIRECT penalty for unmet demand (prevents service-avoidance)

    # --- observation (partial) ---
    obs_noise_std: float = 0.5
    neighbor_visibility: float = 0.5    # fraction of other-org info perceived
    full_observability: bool = False    # ablation switch: if True -> MDP (not Dec-POMDP)

    # --- action discretization ---
    # Two action modes:
    #   "structured" (DEFAULT): each org chooses a high-level allocation POLICY
    #     per period — (a) how much of its stock to deploy this period, and
    #     (b) which priority scheme to split that deployment across districts.
    #     This matches how real relief operators decide (a deployment level + a
    #     prioritization rule, not micro-managing every district), gives a compact
    #     action space that makes multi-agent credit assignment tractable, and is
    #     consistent with hierarchical relief-action modeling [Feng et al. 2026].
    #   "perdistrict" (LEGACY): a discrete level per district. Kept for ablation
    #     ("does the structured action space help?") and backward compatibility.
    action_mode: str = "structured"
    # structured-mode heads:
    deploy_levels: int = 5              # fraction-of-stock-to-deploy levels (0..1)
    n_priority_schemes: int = 4         # need / deprivation / distance / balanced
    # perdistrict-mode heads (legacy):
    alloc_levels: int = 4
    transfer_levels: int = 3
    alloc_capacity_frac: float = 1.3    # per-step alloc cap as frac of per-org demand share
    transfer_capacity_frac: float = 0.6 # per-step transfer cap as frac of alloc cap

    # --- coordination ablation ---
    allow_transfer: bool = True         # if False -> orgs cannot transfer (coordination off)
    debug_assert_oracle: bool = False   # if True -> assert oracle == cost decomposition each step

    # --- geography ---
    home_radius: float = 0.35
    map_size: float = 1.0
    spread_orgs: bool = True            # separated org anchors -> meaningful transfer cost

    # --- generalization / distribution shift (applied to TEST regimes) ---
    # multiplicative/additive shifts vs. the training distribution; 0 -> no shift
    shift_demand_mean: float = 0.0      # additive shift to demand_base_mean
    shift_burst_prob: float = 0.0       # additive shift to burst_prob
    shift_burst_mult: float = 0.0       # additive shift to burst_mult

    seed: int = 0

    def resolved(self) -> "EnvConfig":
        """Return a copy with generalization shifts folded into base parameters.
        Used so a TEST config is a real, self-consistent EnvConfig."""
        return replace(
            self,
            demand_base_mean=max(0.1, self.demand_base_mean + self.shift_demand_mean),
            burst_prob=float(np.clip(self.burst_prob + self.shift_burst_prob, 0.0, 1.0)),
            burst_mult=max(1.0, self.burst_mult + self.shift_burst_mult),
            shift_demand_mean=0.0, shift_burst_prob=0.0, shift_burst_mult=0.0,
        )


# ============================================================================
# 2. ENVIRONMENT  (Dec-POMDP simulator)
# ============================================================================
class DisasterAllocationEnv:
    """
    Action layout per agent k (flat integer vector),
        length = n_districts + (n_orgs - 1):
        - first n_districts entries: allocation level in [0, alloc_levels-1]
        - next (n_orgs-1) entries: transfer level in [0, transfer_levels-1]
          (transfer to each OTHER org; ignored if allow_transfer=False)
      Transfers apply BEFORE allocation within a period (fast coordination).
    Reward: shared team reward = -(social cost) where
        social cost = distance-weighted logistics + inter-org transfer cost
                      + superlinear deprivation + redundancy penalty
                      + (terminal) leftover penalty.
    """

    def __init__(self, config: EnvConfig):
        self.cfg = config.resolved()
        self.rng = np.random.default_rng(self.cfg.seed)
        self._build_geography()
        self._calibrate_supply()
        self.reset()

    # ---- geography ----------------------------------------------------------
    def _build_geography(self):
        c = self.cfg
        geo_rng = np.random.default_rng(c.seed + 999)  # geography fixed per seed
        self.district_xy = geo_rng.random((c.n_districts, 2)) * c.map_size
        if c.spread_orgs:
            angles = np.linspace(0, 2 * np.pi, c.n_orgs, endpoint=False)
            radius = 0.30 * c.map_size
            center = 0.5 * c.map_size
            self.org_xy = np.stack(
                [center + radius * np.cos(angles), center + radius * np.sin(angles)],
                axis=1,
            )
            self.org_xy += geo_rng.normal(0.0, 0.03 * c.map_size, self.org_xy.shape)
            self.org_xy = np.clip(self.org_xy, 0.0, c.map_size)
        else:
            self.org_xy = geo_rng.random((c.n_orgs, 2)) * c.map_size
        diff = self.org_xy[:, None, :] - self.district_xy[None, :, :]
        self.org_dist = np.linalg.norm(diff, axis=2)          # K x N
        odiff = self.org_xy[:, None, :] - self.org_xy[None, :, :]
        self.org_org_dist = np.linalg.norm(odiff, axis=2)     # K x K
        self.is_home = self.org_dist <= c.home_radius         # K x N

    # ---- supply calibration -------------------------------------------------
    def _calibrate_supply(self):
        c = self.cfg
        exp_total_demand = c.demand_base_mean * c.n_districts * c.horizon
        total_supply = c.scarcity_factor * exp_total_demand
        init_total = c.init_supply_share * total_supply
        replenish_total = (1.0 - c.init_supply_share) * total_supply
        self._init_stock_each = init_total / c.n_orgs
        self._replenish_mean = replenish_total / (c.n_orgs * c.horizon)
        self._replenish_std = c.replenish_std_frac * self._replenish_mean
        # action capacities derived from DEMAND (not fixed constants) so the
        # binding constraint is genuinely stock, not an artificial cap.
        per_period_demand = c.demand_base_mean * c.n_districts
        self._max_alloc_per_step = c.alloc_capacity_frac * per_period_demand / c.n_orgs
        self._max_transfer_per_step = c.transfer_capacity_frac * self._max_alloc_per_step

    # ---- reset --------------------------------------------------------------
    def reset(self, episode_seed: Optional[int] = None) -> Dict[int, np.ndarray]:
        """Reset to a new episode. If episode_seed is given, the demand stream is
        reproducible — essential for DETERMINISTIC evaluation across policies."""
        c = self.cfg
        if episode_seed is not None:
            self.rng = np.random.default_rng(episode_seed)
        self.t = 0
        # Asymmetric initial endowment across orgs (total preserved => scarcity
        # level unchanged). weights sum to n_orgs so that mean == _init_stock_each.
        asym = float(getattr(c, "inventory_asymmetry", 0.0))
        if asym > 1e-9 and c.n_orgs > 1:
            w = np.linspace(1.0 - asym, 1.0 + asym, c.n_orgs)
            w = w * (c.n_orgs / w.sum())   # normalize so mean weight == 1.0
            self.inventory = self._init_stock_each * w
        else:
            self.inventory = np.full(c.n_orgs, self._init_stock_each, dtype=np.float64)
        self._demand_latent = np.abs(
            self.rng.normal(c.demand_base_mean, c.demand_base_std, c.n_districts)
        )
        self.demand = self._draw_demand(initial=True)
        self.deprivation_time = np.zeros(c.n_districts, dtype=np.float64)
        self.cumulative_social_cost = 0.0
        return self._all_observations()

    # ---- demand process -----------------------------------------------------
    def _draw_demand(self, initial: bool = False) -> np.ndarray:
        c = self.cfg
        if not initial:
            shock = np.abs(self.rng.normal(c.demand_base_mean, c.demand_base_std,
                                           c.n_districts))
            self._demand_latent = (c.demand_persistence * self._demand_latent
                                   + (1 - c.demand_persistence) * shock)
        d = self._demand_latent.copy()
        burst_mask = self.rng.random(c.n_districts) < c.burst_prob
        d[burst_mask] *= c.burst_mult
        return np.maximum(d, 0.0)

    # ---- action decoding ----------------------------------------------------
    def _split_transfer(self, action: np.ndarray) -> np.ndarray:
        """Return the transfer-level sub-vector for either action mode."""
        c = self.cfg
        if c.action_mode == "structured":
            return action[2:2 + (c.n_orgs - 1)]
        else:
            return action[c.n_districts:]

    def _split_action(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # legacy perdistrict helper (kept for that mode)
        c = self.cfg
        return action[:c.n_districts], action[c.n_districts:]

    def _decode_alloc(self, levels: np.ndarray) -> np.ndarray:
        c = self.cfg
        frac = levels.astype(np.float64) / max(1, c.alloc_levels - 1)
        return frac * (self._max_alloc_per_step / c.n_districts)

    def _decode_transfer(self, levels: np.ndarray) -> np.ndarray:
        c = self.cfg
        frac = levels.astype(np.float64) / max(1, c.transfer_levels - 1)
        return frac * (self._max_transfer_per_step / max(1, c.n_orgs - 1))

    def _structured_to_allocation(self, org: int, deploy_idx: int,
                                  priority_idx: int) -> np.ndarray:
        """Convert a structured action (deploy level + priority scheme) into a
        concrete per-district allocation request for organization `org`.

        deploy_idx in [0, deploy_levels-1] -> fraction of CURRENT STOCK to deploy
            this period (0 .. 1). Capped by the per-step capacity so behavior
            stays comparable to the legacy mode.
        priority_idx selects how that deployment is split across districts:
            0 = need-proportional        (serve where observed demand is highest)
            1 = deprivation-prioritized  (serve where waiting has been longest)
            2 = distance-prioritized     (serve nearby districts cheaply first)
            3 = balanced                 (need x deprivation / distance)
        The scheme weights are computed from the org's CURRENT view of demand,
        deprivation and its own distances — quantities all available to the org.
        """
        c = self.cfg
        # how much to deploy this period
        deploy_frac = deploy_idx / max(1, c.deploy_levels - 1)
        budget = min(deploy_frac * self.inventory[org], self._max_alloc_per_step)
        budget = max(budget, 0.0)
        if budget <= 1e-9:
            return np.zeros(c.n_districts, dtype=np.float64)

        demand = self.demand
        dep = self.deprivation_time
        dist = self.org_dist[org]
        if priority_idx == 0:      # need-proportional
            w = demand.copy()
        elif priority_idx == 1:    # deprivation-prioritized
            w = (1.0 + dep) * (0.5 + demand)
        elif priority_idx == 2:    # distance-prioritized (closer = higher weight)
            w = demand / (1.0 + dist)
        else:                      # balanced
            w = ((1.0 + dep) * (0.5 + demand)) / (1.0 + dist)
        if w.sum() <= 1e-9:
            return np.zeros(c.n_districts, dtype=np.float64)
        shares = w / w.sum()
        return budget * shares

    def _other_org_indices(self, k: int) -> List[int]:
        return [j for j in range(self.cfg.n_orgs) if j != k]

    # ---- step ---------------------------------------------------------------
    def step(self, joint_action: Dict[int, np.ndarray]):
        c = self.cfg

        # PHASE A: inter-org transfers (if coordination enabled) --------------
        transfer_matrix = np.zeros((c.n_orgs, c.n_orgs), dtype=np.float64)
        if c.allow_transfer:
            for k in range(c.n_orgs):
                tlevels = self._split_transfer(joint_action[k])
                req = self._decode_transfer(tlevels)
                others = self._other_org_indices(k)
                tot = req.sum(); avail = self.inventory[k]
                if tot > avail and tot > 1e-9:
                    req = req * (avail / tot)
                for idx, dest in enumerate(others):
                    transfer_matrix[k, dest] = req[idx]
            self.inventory = (self.inventory
                              - transfer_matrix.sum(axis=1)
                              + transfer_matrix.sum(axis=0))
        transfer_cost = c.transfer_cost_unit * np.sum(transfer_matrix * self.org_org_dist)

        # PHASE B: allocation to districts ------------------------------------
        alloc = np.zeros((c.n_orgs, c.n_districts), dtype=np.float64)
        for k in range(c.n_orgs):
            if c.action_mode == "structured":
                deploy_idx = int(joint_action[k][0])
                priority_idx = int(joint_action[k][1])
                req = self._structured_to_allocation(k, deploy_idx, priority_idx)
            else:
                alevels, _ = self._split_action(joint_action[k])
                req = self._decode_alloc(alevels)
            tot = req.sum(); avail = self.inventory[k]
            if tot > avail and tot > 1e-9:
                req = req * (avail / tot)
            alloc[k] = req
            self.inventory[k] -= req.sum()
        district_received = alloc.sum(axis=0)

        # COSTS ---------------------------------------------------------------
        logistics_cost = c.transport_cost_unit * np.sum(alloc * self.org_dist)
        contributors = (alloc > 1e-9).sum(axis=0)
        redundancy_cost = c.coordination_penalty * np.maximum(contributors - 1, 0).sum()

        unmet = np.maximum(self.demand - district_received, 0.0)
        # --- INTERVENTION 1: THRESHOLD-FREE, SATURATING DEPRIVATION ----------
        # The previous mechanism used an *unbounded exponential* deprivation cost
        # gated by a reset threshold (unmet > 0.1*demand). That created a gaming
        # channel: a learned policy could keep unmet just under the threshold to
        # zero out deprivation_time, collapsing the exponential term — a cost drop
        # impossible for rule-based policies, which manifested as the served-ratio
        # paradox (same service, 1/3 the cost). We remove BOTH pathologies:
        #
        #   (a) NO reset threshold. Deprivation time accumulates continuously and
        #       monotonically with the *unmet fraction*, so it cannot be gamed by
        #       hovering at an arbitrary service boundary.
        #   (b) BOUNDED (saturating) per-unit suffering. Following the continuous
        #       Holguin-Veras deprivation form, marginal suffering rises with
        #       waiting time but SATURATES (logistic), so a single district can no
        #       longer dominate total cost by 65x, and the cost stays on the same
        #       order of magnitude as logistics (see INTERVENTION 2 calibration).
        unmet_frac = unmet / np.maximum(self.demand, 1e-9)        # in [0,1]
        self.deprivation_time = self.deprivation_time + unmet_frac  # monotone, no reset
        # saturating per-unit deprivation weight in [0, deprivation_cap)
        dep_weight = c.deprivation_cap * (
            1.0 - np.exp(-c.deprivation_growth * self.deprivation_time)
        )
        deprivation_cost = c.deprivation_scale * np.sum(unmet * dep_weight)
        # DIRECT (timing-independent) unmet penalty keeps under-service strictly
        # costly so the agent cannot lower cost by simply serving less.
        unmet_penalty_cost = c.unmet_penalty * np.sum(unmet)
        deprivation_cost = deprivation_cost + unmet_penalty_cost

        # CAPTURE this period's demand and service BEFORE demand is advanced.
        # (Bug fix: previously info["demand"] reported the NEXT period's demand
        #  because self.demand was reassigned before info was built.)
        demand_this_period = self.demand.copy()
        # per-district served ratio for THIS period (received / demand this period)
        served_ratio_vec = np.where(
            demand_this_period > 1e-9,
            np.minimum(district_received / demand_this_period, 1.0),
            1.0,
        )

        social_cost = logistics_cost + transfer_cost + deprivation_cost + redundancy_cost

        # replenishment + advance time ----------------------------------------
        self.inventory += np.maximum(
            self.rng.normal(self._replenish_mean, self._replenish_std, c.n_orgs), 0.0
        )
        self.t += 1
        done = self.t >= c.horizon

        leftover_cost = 0.0
        if done:
            leftover_cost = c.terminal_leftover_penalty * float(self.inventory.sum())
            social_cost += leftover_cost

        self.cumulative_social_cost += social_cost
        team_reward = -social_cost

        # ground-truth marginal deprivation (explanation-faithfulness reference).
        # CRITICAL: this MUST be the exact per-district decomposition of the
        # deprivation_cost the environment actually charges (above), so that
        # "explanation faithful to the oracle" means "faithful to the true cost
        # driver" — not to a separately-defined, flattering quantity.
        #
        # The charged cost is:
        #   deprivation_cost = scale * sum_j unmet_j * (exp(growth*dep_time_j) - 1)
        # so the per-district contribution (the true marginal suffering each
        # district contributes to THIS period's social cost) is exactly:
        #   md_j = scale * unmet_j * (exp(growth*dep_time_j) - 1)
        # using the SAME unmet and the SAME (already-updated) deprivation_time as
        # the cost term — no +1 offset (the earlier +1 double-counted one period),
        # and unmet (not full demand), so a district whose demand was already met
        # correctly contributes zero.
        marginal_deprivation = (
            c.deprivation_scale * unmet * dep_weight
            + c.unmet_penalty * unmet
        )
        # INVARIANT (verifiable, and asserted under DEBUG): the oracle is an exact
        # decomposition of the charged cost, i.e. marginal_deprivation.sum() ==
        # deprivation_cost (up to float error). This is what makes faithfulness a
        # test against the TRUE cost driver rather than a flattering proxy.
        if getattr(c, "debug_assert_oracle", False):
            assert abs(marginal_deprivation.sum() - deprivation_cost) < 1e-6, \
                "oracle is not an exact decomposition of deprivation_cost"

        if not done:
            self.demand = self._draw_demand(initial=False)

        info = {
            "logistics_cost": logistics_cost, "transfer_cost": transfer_cost,
            "deprivation_cost": deprivation_cost, "redundancy_cost": redundancy_cost,
            "leftover_cost": leftover_cost, "social_cost": social_cost,
            "allocation": alloc, "transfer_matrix": transfer_matrix,
            "district_received": district_received, "unmet": unmet,
            "demand": demand_this_period,                 # THIS period's demand (fixed)
            "served_ratio": served_ratio_vec,             # per-district, this period (fixed)
            "next_demand": self.demand.copy() if not done else demand_this_period,
            "deprivation_time": self.deprivation_time.copy(),
            "marginal_deprivation": marginal_deprivation,
            "inventory": self.inventory.copy(),
        }
        return self._all_observations(), team_reward, done, info

    # ---- observations -------------------------------------------------------
    def _all_observations(self) -> Dict[int, np.ndarray]:
        return {k: self._observe(k) for k in range(self.cfg.n_orgs)}

    def _observe(self, org: int) -> np.ndarray:
        c = self.cfg
        own_inv = np.array([self.inventory[org]], dtype=np.float64)
        if c.full_observability:
            demand_obs = self.demand.copy()
            neigh = np.delete(self.inventory, org)
            neigh_obs = neigh.copy()
        else:
            demand_obs = np.maximum(
                self.demand + self.rng.normal(0.0, c.obs_noise_std, c.n_districts), 0.0)
            neigh = np.delete(self.inventory, org)
            mask = self.rng.random(neigh.shape[0]) < c.neighbor_visibility
            neigh_obs = np.where(
                mask,
                np.maximum(neigh + self.rng.normal(0.0, c.obs_noise_std, neigh.shape[0]), 0.0),
                0.0)
        dep_obs = self.deprivation_time.copy()
        own_dist = self.org_dist[org]
        time_obs = np.array([self.t / c.horizon], dtype=np.float64)
        org_onehot = np.zeros(c.n_orgs, dtype=np.float64); org_onehot[org] = 1.0
        return np.concatenate(
            [own_inv, demand_obs, neigh_obs, dep_obs, own_dist, time_obs, org_onehot])

    def obs_dim(self) -> int:
        c = self.cfg
        return 1 + c.n_districts + (c.n_orgs - 1) + c.n_districts + c.n_districts + 1 + c.n_orgs

    def parse_observation(self, obs: np.ndarray) -> Dict[str, np.ndarray]:
        """Single source of truth for the observation layout. Baselines, the
        agent, and the explanation module must use THIS rather than hand-slicing
        with magic numbers (so a layout change can never silently break them).
        Layout: [own_inv(1) | demand(N) | neighbors(K-1) | deprivation(N)
                 | own_dist(N) | time(1) | org_onehot(K)]."""
        c = self.cfg
        i = 0
        own_inv = obs[i:i + 1]; i += 1
        demand = obs[i:i + c.n_districts]; i += c.n_districts
        neighbors = obs[i:i + (c.n_orgs - 1)]; i += (c.n_orgs - 1)
        deprivation = obs[i:i + c.n_districts]; i += c.n_districts
        own_dist = obs[i:i + c.n_districts]; i += c.n_districts
        time = obs[i:i + 1]; i += 1
        org_onehot = obs[i:i + c.n_orgs]; i += c.n_orgs
        return {"own_inv": own_inv, "demand": demand, "neighbors": neighbors,
                "deprivation": deprivation, "own_dist": own_dist, "time": time,
                "org_onehot": org_onehot}

    def action_spec(self) -> Dict[str, int]:
        c = self.cfg
        if c.action_mode == "structured":
            # heads: [deploy_level (deploy_levels), priority_scheme (n_priority_schemes),
            #         transfer heads (n_orgs-1, each transfer_levels)]
            return {"mode": "structured",
                    "deploy_levels": c.deploy_levels,
                    "n_priority_schemes": c.n_priority_schemes,
                    "n_transfer_heads": c.n_orgs - 1,
                    "transfer_levels": c.transfer_levels,
                    # action vector: [deploy_idx, priority_idx, transfer_0, ...]
                    "action_len": 2 + (c.n_orgs - 1)}
        else:  # perdistrict (legacy)
            return {"mode": "perdistrict",
                    "n_alloc_heads": c.n_districts, "alloc_levels": c.alloc_levels,
                    "n_transfer_heads": c.n_orgs - 1, "transfer_levels": c.transfer_levels,
                    "action_len": c.n_districts + (c.n_orgs - 1)}


# ============================================================================
# 3. POLICY INTERFACE  (so DRL agents and baselines are evaluated identically)
# ============================================================================
class Policy:
    """Minimal policy-agnostic interface. Any baseline or trained agent that
    implements act(observations, env) -> joint_action can be evaluated by the
    same deterministic evaluator. This guarantees apples-to-apples comparison."""
    name: str = "policy"
    def reset(self): pass
    def act(self, observations: Dict[int, np.ndarray],
            env: "DisasterAllocationEnv") -> Dict[int, np.ndarray]:
        raise NotImplementedError


# ============================================================================
# 4. HEURISTIC BASELINES  (sanity floors + ablation references)
# ============================================================================
class RandomPolicy(Policy):
    name = "random"
    def __init__(self, seed: int = 0): self.rng = np.random.default_rng(seed)
    def act(self, observations, env):
        spec = env.action_spec(); out = {}
        for k in range(env.cfg.n_orgs):
            a = np.zeros(spec["action_len"], dtype=np.int64)
            if spec["mode"] == "structured":
                a[0] = self.rng.integers(0, spec["deploy_levels"])
                a[1] = self.rng.integers(0, spec["n_priority_schemes"])
                a[2:] = self.rng.integers(0, spec["transfer_levels"], spec["n_transfer_heads"])
            else:
                a[:spec["n_alloc_heads"]] = self.rng.integers(0, spec["alloc_levels"],
                                                              spec["n_alloc_heads"])
                a[spec["n_alloc_heads"]:] = self.rng.integers(0, spec["transfer_levels"],
                                                              spec["n_transfer_heads"])
            out[k] = a
        return out


def _structured_action(env, deploy_idx: int, priority_idx: int,
                       transfer_levels_vec: Optional[np.ndarray] = None) -> np.ndarray:
    """Helper to build a structured action vector [deploy, priority, transfers...]."""
    spec = env.action_spec()
    a = np.zeros(spec["action_len"], dtype=np.int64)
    a[0] = int(np.clip(deploy_idx, 0, spec["deploy_levels"] - 1))
    a[1] = int(np.clip(priority_idx, 0, spec["n_priority_schemes"] - 1))
    if transfer_levels_vec is not None and spec["n_transfer_heads"] > 0:
        a[2:] = transfer_levels_vec[:spec["n_transfer_heads"]]
    return a


def _deploy_index_from_stock(env, own_inv: float) -> int:
    """Choose a deploy level proportional to how much stock the org holds relative
    to a healthy per-step target (ship generously when ample, conserve when low)."""
    spec = env.action_spec()
    target = env._max_alloc_per_step
    intensity = float(np.clip(own_inv / (target + 1e-9), 0.0, 1.0))
    return int(round(intensity * (spec["deploy_levels"] - 1)))


class GreedyProportionalPolicy(Policy):
    """Deploy proportional to stock, split by NEED (demand-proportional). The
    classic myopic 'serve where demand is highest' rule. No transfers. In
    structured mode this is priority scheme 0 (need-proportional)."""
    name = "greedy_proportional"
    def act(self, observations, env):
        c = env.cfg; spec = env.action_spec(); out = {}
        for k in range(c.n_orgs):
            p = env.parse_observation(observations[k])
            own_inv = float(p["own_inv"][0])
            if spec["mode"] == "structured":
                out[k] = _structured_action(env, _deploy_index_from_stock(env, own_inv),
                                            priority_idx=0)
            else:
                demand_obs = p["demand"]; dist_k = env.org_dist[k]
                priority = demand_obs / (1.0 + dist_k)
                if priority.sum() <= 1e-9:
                    out[k] = np.zeros(spec["action_len"], dtype=np.int64); continue
                intensity = float(np.clip(own_inv / (env._max_alloc_per_step + 1e-9), 0, 1))
                shares = priority / priority.sum()
                per_district_cap = env._max_alloc_per_step / c.n_districts
                desired_amt = intensity * shares * env._max_alloc_per_step
                frac = np.clip(desired_amt / (per_district_cap + 1e-9), 0.0, 1.0)
                a = np.zeros(spec["action_len"], dtype=np.int64)
                a[:spec["n_alloc_heads"]] = np.round(frac * (c.alloc_levels - 1)).astype(np.int64)
                out[k] = a
        return out


class DeprivationPriorityPolicy(Policy):
    """Deploy proportional to stock, split by DEPRIVATION (serve longest-waiting
    first). The humanitarian 'serve the worst-off' instinct. No transfers.
    In structured mode this is priority scheme 1 (deprivation-prioritized)."""
    name = "deprivation_priority"
    def act(self, observations, env):
        c = env.cfg; spec = env.action_spec(); out = {}
        for k in range(c.n_orgs):
            p = env.parse_observation(observations[k])
            own_inv = float(p["own_inv"][0])
            if spec["mode"] == "structured":
                out[k] = _structured_action(env, _deploy_index_from_stock(env, own_inv),
                                            priority_idx=1)
            else:
                demand_obs = p["demand"]; dep = p["deprivation"]; dist_k = env.org_dist[k]
                priority = ((1.0 + dep) * (0.5 + demand_obs)) / (1.0 + dist_k)
                if priority.sum() <= 1e-9:
                    out[k] = np.zeros(spec["action_len"], dtype=np.int64); continue
                intensity = float(np.clip(own_inv / (env._max_alloc_per_step + 1e-9), 0, 1))
                shares = priority / priority.sum()
                per_district_cap = env._max_alloc_per_step / c.n_districts
                desired_amt = intensity * shares * env._max_alloc_per_step
                frac = np.clip(desired_amt / (per_district_cap + 1e-9), 0.0, 1.0)
                a = np.zeros(spec["action_len"], dtype=np.int64)
                a[:spec["n_alloc_heads"]] = np.round(frac * (c.alloc_levels - 1)).astype(np.int64)
                out[k] = a
        return out


class BalancingTransferPolicy(Policy):
    """Like deprivation-priority for allocation, BUT also transfers stock from
    better-supplied orgs toward orgs that look stock-starved. This is the simplest
    policy that actually USES the coordination channel, so the coordination
    ablation (transfer on/off) becomes meaningful even before a learned agent
    exists. NOTE: this is a hand-crafted reference for the *mechanism*, not a claim
    that heuristic coordination is optimal — the learned agent (next file) tests
    whether coordination is exploited well."""
    name = "balancing_transfer"
    def __init__(self):
        self._alloc = DeprivationPriorityPolicy()
    def reset(self):
        self._alloc.reset()
    def act(self, observations, env):
        c = env.cfg; spec = env.action_spec()
        out = self._alloc.act(observations, env)   # stock-aware allocation part
        if not c.allow_transfer:
            return out
        # transfer head offset differs by action mode
        t_off = 2 if spec["mode"] == "structured" else spec["n_alloc_heads"]
        for k in range(c.n_orgs):
            p = env.parse_observation(observations[k])
            own_inv = float(p["own_inv"][0])
            neigh_obs = p["neighbors"]
            if own_inv > env._max_alloc_per_step and neigh_obs.size > 0:
                visible = neigh_obs.copy()
                if np.any(visible > 0):
                    tgt_idx = int(np.argmin(np.where(visible > 0, visible, np.inf)))
                    if visible[tgt_idx] < own_inv:
                        out[k][t_off + tgt_idx] = 1       # modest (mid-level) transfer
        return out


# ============================================================================
# 5. METRICS  (everything the paper reports, computed from rollouts)
# ============================================================================
def _gini(x: np.ndarray) -> float:
    """Gini coefficient of a non-negative vector (fairness DIAGNOSTIC, not an
    optimization objective). 0 = perfectly equal, ->1 = maximally unequal."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or np.all(x <= 1e-12):
        return 0.0
    x = np.sort(np.clip(x, 0, None))
    n = x.size
    cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


def cvar(costs: np.ndarray, alpha: float = 0.9) -> float:
    """CVaR_alpha of a COST sample = mean of the worst (1-alpha) fraction.
    alpha=0.9 -> average of the worst 10% of episode costs (upper tail).

    IMPORTANT — two distinct uses of CVaR in this project (keep them separate
    in the paper to avoid reviewer confusion):
      (1) EVALUATION CVaR (this function): computed ACROSS episodes, over the
          distribution of total social cost. It is a REPORTING metric that tells
          us how bad the worst scenarios are for a given (already fixed) policy.
      (2) RISK-SENSITIVE LEARNING (next file, in the critic): training uses a
          tail-quantile (CVaR-style) value as the critic baseline/bootstrap, which
          makes the learned value function — and the policy it shapes — tail-
          sensitive. This is a risk-SENSITIVE training heuristic, NOT a certified
          CVaR optimizer (CVaR is not time-consistent, so step-wise bootstrapping
          carries no optimality guarantee).
    Both use the same risk level alpha but answer different questions: (2) biases
    training toward the tail; (1) audits the result. The empirical, falsifiable
    claim (RQ1) is simply that the risk-sensitive variant improves (1) relative to
    a mean-value variant — measured, not assumed."""
    costs = np.asarray(costs, dtype=np.float64)
    if costs.size == 0:
        return float("nan")
    q = np.quantile(costs, alpha)
    tail = costs[costs >= q]
    return float(tail.mean()) if tail.size > 0 else float(q)


@dataclass
class EpisodeRecord:
    social_cost: float
    logistics_cost: float
    transfer_cost: float
    deprivation_cost: float
    leftover_cost: float
    total_unmet: float
    mean_served_ratio: float
    transfer_volume: float
    district_service_gini: float   # fairness diagnostic over per-district cumulative service


# ============================================================================
# 6. DETERMINISTIC EVALUATOR  (frozen scenario bank, policy-agnostic)
# ============================================================================
def make_scenario_bank(base_cfg: EnvConfig, n_scenarios: int,
                       bank_seed: int = 12345) -> List[int]:
    """Return a FIXED list of episode seeds. Every policy is evaluated on the
    SAME seeds -> identical demand realizations -> fair comparison. This directly
    answers the reviewer question 'were baselines tested on the same scenarios?'."""
    rng = np.random.default_rng(bank_seed)
    return [int(s) for s in rng.integers(0, 2**31 - 1, size=n_scenarios)]


def evaluate_policy(policy: Policy, cfg: EnvConfig, scenario_seeds: List[int]
                    ) -> Tuple[Dict[str, float], List[EpisodeRecord]]:
    """Run `policy` on each scenario seed deterministically; aggregate metrics.
    Returns (summary dict, per-episode records). No training happens here."""
    env = DisasterAllocationEnv(cfg)
    records: List[EpisodeRecord] = []

    for s in scenario_seeds:
        obs = env.reset(episode_seed=s)
        policy.reset()
        cum = dict(social=0.0, log=0.0, transfer=0.0, dep=0.0, leftover=0.0,
                   unmet=0.0, served=0.0, tvol=0.0)
        district_service = np.zeros(cfg.n_districts, dtype=np.float64)
        steps = 0
        done = False
        while not done:
            action = policy.act(obs, env)
            obs, reward, done, info = env.step(action)
            cum["social"] += info["social_cost"]
            cum["log"] += info["logistics_cost"]
            cum["transfer"] += info["transfer_cost"]
            cum["dep"] += info["deprivation_cost"]
            cum["leftover"] += info["leftover_cost"]
            cum["unmet"] += float(info["unmet"].sum())
            # served ratio is now computed correctly INSIDE step (this period's
            # demand, captured before demand advances). Just read it.
            cum["served"] += float(info["served_ratio"].mean())
            cum["tvol"] += float(info["transfer_matrix"].sum())
            district_service += info["district_received"]
            steps += 1
        records.append(EpisodeRecord(
            social_cost=cum["social"], logistics_cost=cum["log"],
            transfer_cost=cum["transfer"], deprivation_cost=cum["dep"],
            leftover_cost=cum["leftover"], total_unmet=cum["unmet"],
            mean_served_ratio=cum["served"] / max(1, steps),
            transfer_volume=cum["tvol"],
            district_service_gini=_gini(district_service),
        ))

    sc = np.array([r.social_cost for r in records])
    summary = {
        "policy": policy.name,
        "n_scenarios": len(records),
        "mean_social_cost": float(sc.mean()),
        "std_social_cost": float(sc.std()),
        "cvar90_social_cost": cvar(sc, 0.90),   # TAIL — the risk-relevant metric
        "cvar95_social_cost": cvar(sc, 0.95),
        "mean_deprivation_cost": float(np.mean([r.deprivation_cost for r in records])),
        "mean_logistics_cost": float(np.mean([r.logistics_cost for r in records])),
        "mean_transfer_cost": float(np.mean([r.transfer_cost for r in records])),
        "mean_total_unmet": float(np.mean([r.total_unmet for r in records])),
        "mean_served_ratio": float(np.mean([r.mean_served_ratio for r in records])),
        "mean_transfer_volume": float(np.mean([r.transfer_volume for r in records])),
        "mean_service_gini": float(np.mean([r.district_service_gini for r in records])),
    }
    return summary, records


# ============================================================================
# 6b. ROLLOUT COLLECTION  (the data interface the PPO trainer will consume)
# ============================================================================
@dataclass
class Trajectory:
    """One episode's data, stored per-agent where relevant. Arrays are stacked
    over time (length = horizon). This is exactly what an on-policy learner
    (PPO) needs, plus the ground-truth `marginal_deprivation` used later to
    MEASURE explanation faithfulness (never to train it in the core method)."""
    observations: Dict[int, np.ndarray]      # agent -> (T, obs_dim)
    actions: Dict[int, np.ndarray]           # agent -> (T, action_len)
    team_rewards: np.ndarray                 # (T,) shared team reward
    dones: np.ndarray                        # (T,) bool
    social_costs: np.ndarray                 # (T,) raw social cost per step
    marginal_deprivation: np.ndarray         # (T, n_districts) faithfulness GT
    episode_social_cost: float               # sum over the episode


def collect_rollouts(policy: Policy, cfg: EnvConfig, n_episodes: int,
                     episode_seeds: Optional[List[int]] = None
                     ) -> List[Trajectory]:
    """Collect on-policy trajectories for TRAINING (or for analysis).

    - If `episode_seeds` is given, episodes are reproducible (use for evaluation
      or debugging). If None, fresh stochastic episodes are drawn (use for
      training data collection).
    - Works with ANY object implementing the Policy interface — including the
      learned agent in the next file — so the trainer never needs bespoke env
      glue: it calls collect_rollouts, gets Trajectories, updates, repeats.
    - This is the 'batched rollouts' capability promised in the header: it
      gathers many episodes through the single, audited env API. (Episodes are
      collected sequentially here for clarity and reproducibility; a vectorized
      backend can be dropped in later without changing this interface.)
    """
    env = DisasterAllocationEnv(cfg)
    trajectories: List[Trajectory] = []
    spec = env.action_spec()

    for ep in range(n_episodes):
        seed = None if episode_seeds is None else episode_seeds[ep % len(episode_seeds)]
        obs = env.reset(episode_seed=seed)
        policy.reset()
        obs_buf = {k: [] for k in range(cfg.n_orgs)}
        act_buf = {k: [] for k in range(cfg.n_orgs)}
        rew_buf, done_buf, cost_buf, mdep_buf = [], [], [], []
        done = False
        while not done:
            action = policy.act(obs, env)
            for k in range(cfg.n_orgs):
                obs_buf[k].append(np.asarray(obs[k], dtype=np.float64))
                act_buf[k].append(np.asarray(action[k], dtype=np.int64))
            obs, reward, done, info = env.step(action)
            rew_buf.append(reward)
            done_buf.append(done)
            cost_buf.append(info["social_cost"])
            mdep_buf.append(info["marginal_deprivation"])
        trajectories.append(Trajectory(
            observations={k: np.stack(obs_buf[k]) for k in range(cfg.n_orgs)},
            actions={k: np.stack(act_buf[k]) for k in range(cfg.n_orgs)},
            team_rewards=np.asarray(rew_buf, dtype=np.float64),
            dones=np.asarray(done_buf, dtype=bool),
            social_costs=np.asarray(cost_buf, dtype=np.float64),
            marginal_deprivation=np.stack(mdep_buf),
            episode_social_cost=float(np.sum(cost_buf)),
        ))
    return trajectories


# ============================================================================
# 7. REGIME / CONFIG FACTORY  (ablation + generalization axes in one place)
# ============================================================================
class RegimeFactory:
    """Central factory for the experimental design. Produces self-consistent
    EnvConfigs for: scarcity ablation, coordination ablation, observability
    ablation, and train-vs-OOD generalization. Keeping this in ONE place is what
    makes the ablation/generalization study reproducible and auditable."""

    def __init__(self, base: Optional[EnvConfig] = None):
        self.base = base or EnvConfig()

    # -- training config for a given seed --
    def train_config(self, seed: int = 0) -> EnvConfig:
        return replace(self.base, seed=seed)

    # -- scarcity ablation axis --
    def scarcity_regimes(self) -> Dict[str, EnvConfig]:
        return {
            "scarce":   replace(self.base, scarcity_factor=0.6),
            "moderate": replace(self.base, scarcity_factor=1.0),
            "abundant": replace(self.base, scarcity_factor=1.4),
        }

    # -- coordination ablation axis --
    def coordination_regimes(self) -> Dict[str, EnvConfig]:
        return {
            "coordination_on":  replace(self.base, allow_transfer=True),
            "coordination_off": replace(self.base, allow_transfer=False),
        }

    # -- observability ablation axis --
    def observability_regimes(self) -> Dict[str, EnvConfig]:
        return {
            "partial_obs": replace(self.base, full_observability=False),
            "full_obs":    replace(self.base, full_observability=True),
        }

    # -- generalization: train distribution vs OOD test distributions --
    def generalization_regimes(self) -> Dict[str, EnvConfig]:
        """Test configs are genuine distribution shifts vs. the training base.
        A policy trained on `self.base` is evaluated on these WITHOUT retraining."""
        return {
            "in_distribution":   replace(self.base),
            "ood_higher_demand": replace(self.base, shift_demand_mean=+2.0),
            "ood_more_bursts":   replace(self.base, shift_burst_prob=+0.20),
            "ood_severe_bursts": replace(self.base, shift_burst_mult=+1.5),
        }


# ============================================================================
# 8. SELF-TEST  (NOT training — verifies the whole research pipeline flows)
# ============================================================================
if __name__ == "__main__":
    print("=" * 74)
    print("RESEARCH-READY ENVIRONMENT — SELF TEST (no learning, just verification)")
    print("=" * 74)

    base = EnvConfig(seed=0)
    env = DisasterAllocationEnv(base)
    print(f"[struct] obs_dim={env.obs_dim()} action_spec={env.action_spec()}")
    print(f"[struct] init stock/org={env._init_stock_each:.2f} "
          f"alloc cap/step={env._max_alloc_per_step:.2f}")

    factory = RegimeFactory(base)
    bank = make_scenario_bank(base, n_scenarios=30)
    print(f"[eval] frozen scenario bank size = {len(bank)} (same seeds for all policies)")

    print("\n--- (A) BASELINES on identical scenarios (deterministic eval) ---")
    for pol in [RandomPolicy(0), GreedyProportionalPolicy(),
                DeprivationPriorityPolicy(), BalancingTransferPolicy()]:
        summ, _ = evaluate_policy(pol, base, bank)
        print(f"  {pol.name:22s} mean={summ['mean_social_cost']:8.1f} "
              f"CVaR90={summ['cvar90_social_cost']:8.1f} "
              f"served={summ['mean_served_ratio']:.3f} "
              f"unmet={summ['mean_total_unmet']:7.1f} "
              f"gini={summ['mean_service_gini']:.3f} "
              f"tvol={summ['mean_transfer_volume']:6.1f}")

    print("\n--- (B) SCARCITY ABLATION (deprivation_priority; cost must fall as supply grows) ---")
    for name, cfg in factory.scarcity_regimes().items():
        summ, _ = evaluate_policy(DeprivationPriorityPolicy(), cfg, bank)
        print(f"  {name:10s} mean_social_cost={summ['mean_social_cost']:8.1f} "
              f"CVaR90={summ['cvar90_social_cost']:8.1f} "
              f"unmet={summ['mean_total_unmet']:7.1f} "
              f"served={summ['mean_served_ratio']:.3f}")

    print("\n--- (C) COORDINATION ABLATION (transfer-using policy; on vs off) ---")
    print("    NOTE: tested with BalancingTransferPolicy, the simplest policy that")
    print("    USES transfers. Random/no-transfer policies cannot reveal coordination")
    print("    value; the learned agent (next file) is the definitive test.")
    for name, cfg in factory.coordination_regimes().items():
        summ, _ = evaluate_policy(BalancingTransferPolicy(), cfg, bank)
        print(f"  {name:18s} mean_social_cost={summ['mean_social_cost']:8.1f} "
              f"CVaR90={summ['cvar90_social_cost']:8.1f} "
              f"tvol={summ['mean_transfer_volume']:6.1f}")

    print("\n--- (D) GENERALIZATION REGIMES (same policy, shifted test distributions) ---")
    for name, cfg in factory.generalization_regimes().items():
        rc = cfg.resolved()
        summ, _ = evaluate_policy(GreedyProportionalPolicy(), cfg, bank)
        print(f"  {name:20s} demand_mean={rc.demand_base_mean:.1f} "
              f"burst_p={rc.burst_prob:.2f} burst_x={rc.burst_mult:.1f} "
              f"-> mean_social_cost={summ['mean_social_cost']:8.1f}")

    print("\n[OK] Environment is research-ready: deterministic eval, baselines,")
    print("[OK] scarcity/coordination/observability ablations, and generalization")
    print("[OK] regimes all run on one consistent, auditable interface.")

    print("\n--- (E) ROLLOUT COLLECTION (the training data interface) ---")
    trajs = collect_rollouts(DeprivationPriorityPolicy(), base, n_episodes=4,
                             episode_seeds=bank[:4])
    tj = trajs[0]
    print(f"  collected {len(trajs)} trajectories; first traj shapes:")
    print(f"    obs[0]={tj.observations[0].shape} act[0]={tj.actions[0].shape} "
          f"rewards={tj.team_rewards.shape} mdep={tj.marginal_deprivation.shape}")
    print(f"    episode_social_cost={tj.episode_social_cost:.1f}")
    # reproducibility of rollout collection with fixed seeds
    trajs2 = collect_rollouts(DeprivationPriorityPolicy(), base, n_episodes=4,
                              episode_seeds=bank[:4])
    same = np.allclose(trajs[0].team_rewards, trajs2[0].team_rewards)
    print(f"    rollout reproducibility (same seeds -> same rewards): {same}")

    print("\n--- (F) OBSERVATION PARSER (single source of truth) ---")
    test_env = DisasterAllocationEnv(base); o = test_env.reset(episode_seed=1)
    parsed = test_env.parse_observation(o[0])
    reconstructed_dim = sum(v.size for v in parsed.values())
    print(f"  parsed keys={list(parsed.keys())}")
    print(f"  reconstructed dim={reconstructed_dim} matches obs_dim={test_env.obs_dim()}: "
          f"{reconstructed_dim == test_env.obs_dim()}")
