"""
make_tables.py — Publication-ready LaTeX tables from master_results.json.

Produces 4 booktabs-style tables (also plain-text preview) for the manuscript:
  tab1_main          : agent vs heuristics — full metric comparison
  tab2_statistics    : significance (Mann-Whitney p, Cliff's delta, 95% CI)
  tab3_generalization: zero-shot OOD + scarcity spectrum (prop. & absolute)
  tab4_ablation      : coordination ablation (transfer on vs off)

Usage:  python make_tables.py [master_results.json] [out_dir]
Outputs <name>.tex (LaTeX, needs \\usepackage{booktabs}) and prints a preview.
"""
import sys, json, os
import numpy as np


def _ms(vals):
    """mean ± std string."""
    return f"{np.mean(vals):.0f} $\\pm$ {np.std(vals):.0f}"


def _w(out_dir, name, latex, preview):
    with open(os.path.join(out_dir, f"{name}.tex"), "w") as f:
        f.write(latex)
    print(f"\n{'='*64}\n{name}\n{'='*64}\n{preview}")


def _fmt_faith(x):
    """Faithfulness cell: NaN -> n/a with dagger (deprivation-agnostic policy)."""
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "n/a$^{\\dagger}$"
        return f"{x:.2f}"
    except Exception:
        return "n/a$^{\\dagger}$"


def tab1_main(m, out_dir):
    core = m["agent_core"]
    ft = m["statistical_tests"].get("full_metric_table", {})
    reg = m.get("regime", {})
    sc = reg.get("scarcity", "?"); bu = reg.get("burst", "?")
    # agent row (mean±std over core seeds where arrays exist)
    agent = {
        "mean": _ms(core["mean_social_cost"]),
        "cvar": _ms(core["cvar90_social_cost"]),
        "gini": f"{np.mean(core['service_gini']):.3f}",
        "served": f"{np.mean(core['served_ratio']):.2f}",
        "faith": f"{np.mean(core['faithfulness']):.2f}",
    }
    order = ["deprivation_priority", "balancing_transfer", "greedy_proportional"]
    latex = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Performance and explanation faithfulness in the base regime "
        f"(scarcity~$={sc}$, asymmetry~$=0.9$, burst~$={bu}$). Agent values are "
        "mean~$\\pm$~std over seeds; heuristics are deterministic. Lower social "
        "cost is better; higher served ratio and faithfulness are better.}\n"
        "\\label{tab:main}\n\\begin{tabular}{lccccc}\n\\toprule\n"
        "Method & Mean cost & CVaR$_{90}$ & Gini & Served & Faithfulness \\\\\n"
        "\\midrule\n"
        f"Coordinated MARL (ours) & {agent['mean']} & {agent['cvar']} & "
        f"{agent['gini']} & {agent['served']} & {agent['faith']} \\\\\n"
        "\\midrule\n"
    )
    preview = (f"  Coordinated MARL: mean={agent['mean']}, CVaR90={agent['cvar']}, "
               f"Gini={agent['gini']}, Served={agent['served']}, Faith={agent['faith']}\n")
    for name in order:
        v = ft.get(name)
        if not v:
            continue
        nm = name.replace("_", " ")
        latex += (f"{nm} & {v['mean']:.0f} & {v['cvar90']:.0f} & {v['gini']:.3f} & "
                  f"{v['served']:.2f} & {_fmt_faith(v.get('faithfulness'))} \\\\\n")
        preview += (f"  {name}: mean={v['mean']:.0f} cvar90={v['cvar90']:.0f} "
                    f"gini={v['gini']:.3f} served={v['served']:.2f} "
                    f"faith={v.get('faithfulness')}\n")
    latex += (
        "\\bottomrule\n\\end{tabular}\n"
        "\\\\[2pt]\n\\footnotesize $^{\\dagger}$Faithfulness is undefined for the "
        "greedy proportional rule: it allocates by demand alone and never reads "
        "the deprivation signal, so the deprivation-grounded counterfactual "
        "attribution has zero variance. Gini values are emergent (service equity "
        "is not an optimization target) and similar across methods in this regime.\n"
        "\\end{table}\n"
    )
    _w(out_dir, "tab1_main", latex, preview)


def tab2_statistics(m, out_dir, path_master="master_results.json"):
    st = m["statistical_tests"]["performance_vs_heuristics"]
    n_seeds = m["statistical_tests"]["n_seeds"]
    n_scen = m["statistical_tests"]["n_eval_scenarios"]
    # The reported test is the paired Wilcoxon signed-rank (the evaluation is
    # paired: identical scenarios across policies). p-values are read from
    # wilcoxon_table2_MASTER.json; master_results.json stores a Mann-Whitney
    # p that is not the reported statistic.
    wpath = os.path.join(os.path.dirname(os.path.abspath(path_master)),
                         "wilcoxon_table2_MASTER.json")
    wil = json.load(open(wpath))["comparisons"] if os.path.exists(wpath) else {}
    latex = (
        "\\begin{table}[t]\n\\centering\n"
        f"\\caption{{Statistical significance of the agent's cost reduction vs.\\ each "
        f"heuristic ({n_seeds} seeds, {n_scen} scenarios). Paired Wilcoxon "
        f"signed-rank test (one-sided), Cliff's $\\delta$ (effect size), and "
        f"95\\% bootstrap CI of the per-scenario advantage. Effect-size "
        f"thresholds (Romano et al.): $|\\delta|\\geq0.33$ medium, "
        f"$\\geq0.47$ large.}}\n"
        "\\label{tab:stats}\n\\begin{tabular}{lcccc}\n\\toprule\n"
        "Comparison & Agent & Rival & $p$ (Wilcoxon) & Cliff's $\\delta$ "
        "\\quad 95\\% CI \\\\\n\\midrule\n"
    )
    preview = ""
    for name, v in st.items():
        nm = name.replace("_", " ")
        wv = wil.get(name, {})
        p_show = wv.get("wilcoxon_p", v.get("p_value"))
        lo, hi = wv.get("ci95_advantage", v["ci95_advantage"])
        delta = wv.get("cliffs_delta", v["cliffs_delta"])
        latex += (f"vs.\\ {nm} & {v['agent_mean']:.0f} & {v['rival_mean']:.0f} & "
                  f"${p_show:.0e}$ & ${delta:+.2f}$ "
                  f"\\quad [{lo:.0f}, {hi:.0f}] \\\\\n")
        preview += (f"  vs {name}: agent={v['agent_mean']:.0f} rival={v['rival_mean']:.0f} "
                    f"p={p_show:.0e} delta={delta:+.2f} CI=[{lo:.0f},{hi:.0f}]\n")
    latex += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    _w(out_dir, "tab2_statistics", latex, preview)


def tab3_generalization(m, out_dir):
    z = m["generalization"]["zero_shot_ood"]
    spec = m["generalization"]["scarcity_spectrum"]
    latex = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Generalization. Top: zero-shot performance under distribution "
        "shift (agent trained on the base regime only). Bottom: scarcity spectrum, "
        "reporting both proportional advantage and absolute social cost saved.}\n"
        "\\label{tab:gen}\n\\begin{tabular}{lccc}\n\\toprule\n"
        "Regime & Agent & Best heuristic & Advantage \\\\\n\\midrule\n"
        "\\multicolumn{4}{l}{\\emph{Zero-shot distribution shift}} \\\\\n"
    )
    preview = "Zero-shot OOD:\n"
    for k, v in z.items():
        nm = k.replace("_", " ")
        latex += f"\\quad {nm} & {v['agent']:.0f} & {v['best_heuristic']:.0f} & {v['advantage_pct']:.1f}\\% \\\\\n"
        preview += f"  {k}: agent={v['agent']:.0f} heur={v['best_heuristic']:.0f} adv={v['advantage_pct']:.1f}%\n"
    latex += "\\midrule\n\\multicolumn{4}{l}{\\emph{Scarcity spectrum (advantage \\% / absolute saved)}} \\\\\n"
    preview += "Scarcity spectrum:\n"
    for k, v in spec.items():
        absolute = v["best_heuristic"] - v["agent"]
        latex += (f"\\quad {k} & {v['agent']:.0f} & {v['best_heuristic']:.0f} & "
                  f"{v['advantage_pct']:.1f}\\% / {absolute:.0f} \\\\\n")
        preview += f"  {k}: adv={v['advantage_pct']:.1f}% absolute_saved={absolute:.0f}\n"
    latex += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    _w(out_dir, "tab3_generalization", latex, preview)


def tab4_ablation(m, out_dir):
    ab = m["coordination_ablation"]
    gain = ab["coordination_value_pct"]
    ci = ab.get("coordination_value_ci95")
    ci_str = f" \\,[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
    on = ab["transfer_on_cost"][0] if ab["transfer_on_cost"] else float("nan")
    off = ab["transfer_off_cost"][0] if ab["transfer_off_cost"] else float("nan")

    learned = m.get("coordination_ablation_learned")
    learned_rows = ""
    learned_prev = ""
    if learned and "coordination_value_pct" in learned:
        lon = np.mean(learned["transfer_on_cost"])
        loff = np.mean(learned["transfer_off_cost"])
        lg = learned["coordination_value_pct"]
        lci = learned.get("coordination_value_ci95_overseeds")
        lci_str = f" \\,[{lci[0]:.2f}, {lci[1]:.2f}]" if lci else ""
        learned_rows = (
            "\\midrule\n\\multicolumn{2}{l}{\\emph{Learned-policy ablation "
            "(transfer-OFF agents trained, matched budget)}} \\\\\n"
            f"Transfer enabled (learned) & {lon:.0f} \\\\\n"
            f"Transfer disabled (learned) & {loff:.0f} \\\\\n"
            f"\\textbf{{Learned coordination value}} & \\textbf{{{lg:.1f}\\%}}{lci_str} \\\\\n"
        )
        learned_prev = (f"\n  [learned] ON={lon:.0f} OFF={loff:.0f} "
                        f"value={lg:.1f}% CI={lci}")

    latex = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Coordination ablation: value of inter-organizational transfer. "
        "Top: deterministic mechanism value (best transfer-using heuristic, "
        "transfer on vs.\\ off) with paired scenario-bootstrap 95\\% CI. "
        "Bottom: value to the \\emph{learned} policy (transfer-OFF agents trained "
        "with identical budget and seeds; only \\texttt{allow\\_transfer} differs).}\n"
        "\\label{tab:ablation}\n\\begin{tabular}{lc}\n\\toprule\n"
        "Configuration & Mean social cost \\\\\n\\midrule\n"
        "\\multicolumn{2}{l}{\\emph{Mechanism value (heuristic)}} \\\\\n"
        f"Transfer enabled & {on:.0f} \\\\\n"
        f"Transfer disabled & {off:.0f} \\\\\n"
        f"\\textbf{{Value of coordination}} & \\textbf{{{gain:.1f}\\%}}{ci_str} \\\\\n"
        f"{learned_rows}"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    preview = (f"  [mechanism] ON={on:.0f} OFF={off:.0f} value={gain:.1f}% CI={ci}"
               f"{learned_prev}")
    _w(out_dir, "tab4_ablation", latex, preview)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "master_results.json"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "tables"
    os.makedirs(out_dir, exist_ok=True)
    m = json.load(open(path))
    tab1_main(m, out_dir)
    tab2_statistics(m, out_dir, path_master=path)
    tab3_generalization(m, out_dir)
    tab4_ablation(m, out_dir)
    print(f"\n4 LaTeX tables written to {out_dir}/ (.tex)")


if __name__ == "__main__":
    main()
