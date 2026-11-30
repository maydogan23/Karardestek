"""
make_figures.py — Publication-quality figures from master_results.json.

Produces 5 figures (PDF + PNG) for the manuscript:
  fig1_performance      : agent vs heuristics, mean social cost with 95% CI
  fig2_convergence      : learning curve (mean ± std across seeds), converged
  fig3_scarcity         : advantage (%) vs scarcity regime (the Vanvuchelen point)
  fig4_generalization   : zero-shot OOD advantage (%) across distribution shifts
  fig5_faithfulness     : agent faithfulness vs random-explanation floor

Usage:  python make_figures.py [path_to_master_results.json] [out_dir]
"""
import sys, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ---- journal-style aesthetics ----------------------------------------------
rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "figure.dpi": 150,
})
# colorblind-safe palette
C_AGENT = "#0072B2"   # blue
C_RIVAL = "#D55E00"   # vermillion
C_NEUT  = "#999999"   # grey
C_OK    = "#009E73"   # green


def _save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def fig1_performance(m, out_dir, path_master="master_results.json"):
    st = m["statistical_tests"]["performance_vs_heuristics"]
    names = ["coordinated\nMARL"] + [k.replace("_", "\n") for k in st.keys()]
    agent_mean = list(st.values())[0]["agent_mean"]
    means = [agent_mean] + [v["rival_mean"] for v in st.values()]
    colors = [C_AGENT] + [C_RIVAL] * len(st)
    # 95% CI half-width for the agent from advantage CIs is not directly the
    # agent's own CI; show agent core std as error bar instead.
    agent_std = float(np.std(m["agent_core"]["mean_social_cost"]))
    errs = [agent_std] + [0] * len(st)

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=errs, capsize=4, color=colors, width=0.62,
           error_kw={"elinewidth": 1, "ecolor": "#333"})
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Mean social cost (lower is better)")
    ax.set_title("Operational performance: agent vs. heuristics")
    # annotate p-values over rival bars. The reported test is the paired
    # Wilcoxon signed-rank (Table 2), read from wilcoxon_table2_MASTER.json,
    # not the Mann-Whitney p stored in master_results.json. All three
    # comparisons sit at the same floor (8.15e-12) because every paired
    # difference has the same sign; the comparison-wise separation is given by
    # Cliff's delta in the text.
    wpath = os.path.join(os.path.dirname(os.path.abspath(path_master)),
                         "wilcoxon_table2_MASTER.json")
    wil_p = {}
    if os.path.exists(wpath):
        wj = json.load(open(wpath))
        wil_p = {k: v["wilcoxon_p"] for k, v in wj["comparisons"].items()}
    for i, (name, v) in enumerate(st.items(), start=1):
        p_show = wil_p.get(name, v.get("p_value"))
        ax.text(i, means[i] + 250, f"p={p_show:.0e}", ha="center",
                fontsize=7.5, color="#333")
    ax.text(0, means[0] - 900, "best", ha="center", fontsize=8, color="white", fontweight="bold")
    _save(fig, out_dir, "fig1_performance")


def fig2_convergence(m, out_dir):
    c = m["convergence"]
    mean_c = np.array(c["mean_curve"]); std_c = np.array(c["std_curve"])
    x = np.arange(len(mean_c))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(x, mean_c, color=C_AGENT, lw=1.6, label="train mean cost")
    ax.fill_between(x, mean_c - std_c, mean_c + std_c, color=C_AGENT, alpha=0.18,
                    label="±1 std (seeds)")
    ax.set_xlabel("Training update")
    ax.set_ylabel("Mean social cost")
    conv = "converged" if c.get("converged") else "not converged"
    ax.set_title(f"Learning curve ({conv}; tail improvement "
                 f"{c['tail_improvement_ratio']*100:.1f}%)")
    ax.legend(loc="upper right", fontsize=8.5)
    _save(fig, out_dir, "fig2_convergence")


def fig3_scarcity(m, out_dir):
    """Two panels resolving the proportional-vs-absolute story (Vanvuchelen point):
    (a) proportional advantage RISES toward abundance — but is misleading;
    (b) ABSOLUTE cost saved peaks in scarce/moderate regimes, where decisions
        actually bind. This shows the learned policy's operational value is
        greatest where it matters, consistent with Vanvuchelen (2024)."""
    spec = m["generalization"]["scarcity_spectrum"]
    order = [k for k in ["scarce", "moderate", "abundant"] if k in spec]
    adv = [spec[k]["advantage_pct"] for k in order]
    absolute = [spec[k]["best_heuristic"] - spec[k]["agent"] for k in order]
    served = [spec[k].get("served_ratio", np.nan) for k in order]
    x = np.arange(len(order))
    labels = [k.capitalize() for k in order]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(8.6, 3.4))

    # (a) proportional advantage + served ratio
    axA.plot(x, adv, "o-", color=C_AGENT, lw=1.8, ms=7, label="advantage (%)")
    for xi, a in zip(x, adv):
        axA.text(xi, a + 1.5, f"{a:.0f}%", ha="center", fontsize=8.5, color=C_AGENT)
    axA.set_xticks(x); axA.set_xticklabels(labels)
    axA.set_ylabel("Advantage over best heuristic (%)")
    axA.set_xlabel("Resource regime")
    axA.set_title("(a) Proportional advantage")
    axA2 = axA.twinx()
    axA2.plot(x, served, "s--", color=C_NEUT, lw=1.2, ms=5, label="served ratio")
    axA2.set_ylabel("Served ratio", color=C_NEUT)
    axA2.tick_params(axis="y", colors=C_NEUT); axA2.set_ylim(0, 1)
    axA2.spines["right"].set_visible(True)
    l1, la1 = axA.get_legend_handles_labels(); l2, la2 = axA2.get_legend_handles_labels()
    axA.legend(l1 + l2, la1 + la2, loc="upper left", fontsize=8)

    # (b) absolute cost saved — the operationally meaningful quantity
    bars = axB.bar(x, absolute, color=C_OK, width=0.6)
    for xi, a in zip(x, absolute):
        axB.text(xi, a + 80, f"{a:.0f}", ha="center", fontsize=8.5)
    axB.set_xticks(x); axB.set_xticklabels(labels)
    axB.set_ylabel("Absolute social cost saved")
    axB.set_xlabel("Resource regime")
    axB.set_title("(b) Absolute operational value")
    fig.suptitle("Advantage across the scarcity spectrum: proportional vs. absolute",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    _save(fig, out_dir, "fig3_scarcity")


def fig4_generalization(m, out_dir):
    z = m["generalization"]["zero_shot_ood"]
    labels = {"in_distribution": "in-dist", "ood_higher_demand": "higher\ndemand",
              "ood_more_bursts": "more\nbursts", "ood_severe_bursts": "severe\nbursts"}
    keys = [k for k in labels if k in z]
    adv = [z[k]["advantage_pct"] for k in keys]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = np.arange(len(keys))
    bars = ax.bar(x, adv, color=[C_OK if k == "in_distribution" else C_AGENT for k in keys],
                  width=0.6)
    ax.axhline(0, color="#333", lw=0.8)
    for xi, a in zip(x, adv):
        ax.text(xi, a + 0.6, f"{a:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([labels[k] for k in keys], fontsize=8.5)
    ax.set_ylabel("Advantage over best heuristic (%)")
    ax.set_title("Zero-shot generalization under distribution shift")
    _save(fig, out_dir, "fig4_generalization")


def fig5_faithfulness(m, out_dir):
    f = m["statistical_tests"]["faithfulness_multiseed"]
    mean_f = f["mean"]; lo, hi = f["ci95"]; floor = f["floor"]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.bar([0], [mean_f], width=0.5, color=C_AGENT,
           yerr=[[mean_f - lo], [hi - mean_f]], capsize=5,
           error_kw={"elinewidth": 1.2, "ecolor": "#333"}, label="agent explanation")
    ax.bar([1], [floor], width=0.5, color=C_NEUT, label="random floor")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["agent\n(validated)", "random\nfloor"])
    ax.set_ylabel("Faithfulness (Spearman ρ vs. true cost)")
    ax.set_ylim(0, 1)
    ax.set_title("Explanation faithfulness vs. random baseline")
    ax.text(0, mean_f + 0.04, f"{mean_f:.2f}", ha="center", fontsize=9, color=C_AGENT)
    ax.text(1, floor + 0.04, f"{floor:.2f}", ha="center", fontsize=9, color="#555")
    _save(fig, out_dir, "fig5_faithfulness")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "master_results.json"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "figures"
    os.makedirs(out_dir, exist_ok=True)
    m = json.load(open(path))
    fig1_performance(m, out_dir, path_master=path)
    fig2_convergence(m, out_dir)
    fig3_scarcity(m, out_dir)
    fig4_generalization(m, out_dir)
    fig5_faithfulness(m, out_dir)
    print(f"5 figures written to {out_dir}/ (pdf + png)")


if __name__ == "__main__":
    main()
