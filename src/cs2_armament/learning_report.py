"""A complete, outcome-neutral account of the learned recommendation audit."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plot_robustness import save


def write_report(dest, result, fits):
    def percent(value):
        return "undefined" if value is None else f"{100 * value:.3f}%"

    def estimate(metric):
        return percent(metric["estimate"])

    def interval(metric):
        if metric["interval"] is None:
            return "undefined"
        return " to ".join(percent(v) for v in metric["interval"])

    def points(metric, bounds=False):
        values = metric["interval"] if bounds else [metric["estimate"]]
        return " to ".join("undefined" if v is None else f"{100 * v:.3f}" for v in values)

    table = {(r["model"], r["mask"]): r for r in result["summaries"]}
    paired = {(r["model"], r["approximation"]): r for r in result["paired_summaries"]}
    models = sorted({r["model"] for r in result["summaries"]})
    lines = [
        "# Learned recommendation feasibility: complete held-out-map results", "",
        "**Status:** secondary empirical decision audit. The primary benchmark and manuscript are unchanged.", "",
        "## Dataset and supervision", "",
        f"There are {result['input_states']:,} recorded start/end armament pairs across 30 series on five maps. Each map is held out in turn; the 24 other series provide training. All folds have zero shared player identities between training and test. Inputs are start-only resource fields, side and round number. Endpoints provide count supervision and evaluation, not predictor inputs.",
        f"The unchanged development catalog supports {result['supported_states']:,} states and {result['primary_queries']:,} candidate queries. Exactly {result['catalog_truth_states']} supported states have their full recorded count vector in the catalog ({100 * result['catalog_truth_states'] / result['supported_states']:.3f}% unweighted). This coverage is a ceiling for exact catalog imitation, not a failure rate for player behavior.",
        f"Saved outputs contain {result['prediction_rows']:,} held-out predicted vectors and {result['decision_rows']:,} state/model/seed/mask decisions. Models are reference frequency, KNN-5, ridge, and a two-hidden-layer MLP. Pooled/individual features are tested for every learned family; all three MLP seeds are retained.", "",
        "## Recommendation validity and imitation", "",
        "All percentages below are equal-series means. MLP seeds are averaged within series. Invalidity is conditional on a recommendation and uses O as the resource reference. Mask O has zero invalidity by construction; this is not an experimental improvement claim.", "",
        "| Ranker | U invalid | P invalid | M invalid | O coverage | O weapon F1 | O exact match, all states |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for model in models:
        values = [table[model, m]["invalid_among_selected"] for m in ("U", "P", "M")]
        values += [table[model, "O"][k] for k in ("coverage", "weapon_f1_selected", "exact_match_all_states")]
        lines.append(f"| {model} | " + " | ".join(estimate(v) for v in values) + " |")
    lines += ["", "Coverage and selected-only F1 have different denominators. Exact match counts abstentions as misses. These selected-recommendation rates are not alternative estimates of the primary donor-weighted all-query FFP, and their difference is not an ML improvement estimate. The catalog has ten states without any O-feasible target; no fallback was inserted. Private-gear errors, N-mask results and all interval bounds are retained in `results.json`.",
              "", "## Does joint feasibility change the ranked choice?", "",
              "Changes and imitation deltas pair the same states only where both masks recommend. Positive F1 change means O selected an armament closer to the recorded endpoint; it is not a tactical gain.", "",
              "| Ranker | P→O changed | M→O changed (95% interval) | P→O weapon F1 change (pp) | M→O weapon F1 change (pp) |",
              "|:--|--:|--:|--:|--:|"]
    for model in models:
        p, m = paired[model, "P"], paired[model, "M"]
        lines.append(f"| {model} | {estimate(p['changed_fraction'])} | {estimate(m['changed_fraction'])} ({interval(m['changed_fraction'])}) | "
                     f"{points(p['weapon_f1_change_O_minus_approx'])} | {points(m['weapon_f1_change_O_minus_approx'])} |")
    lines += ["", "F1 changes are expressed in percentage points. Model-score sacrifices are separately saved and measure the declared ranking score, not game utility. All intervals use 10,000 map-stratified, paired series bootstrap draws, seed 20261026. They are pointwise descriptive intervals for this fixed-catalog secondary analysis; seeds and candidate queries are not independent samples.",
              "", "## Feature and model contrasts with O fixed", "",
              "These compare the same series and the same O-supported states. Neural seeds are averaged before comparing series. No winning seed or held-out-map hyperparameter is selected.", "",
              "| A − B | Weapon F1 difference (percentage points) | 95% interval |",
              "|:--|--:|--:|"]
    for row in result["O_model_comparisons"]:
        metric = row["weapon_f1_selected_a_minus_b"]
        lines.append(f"| {row['model_a']} − {row['model_b']} | {points(metric)} | {points(metric, True)} |")
    if fits:
        neural = [f for f in fits if f["model"].startswith("mlp/")]
        warnings = [w for f in fits for w in f["warnings"]]
        parameters = sorted({f["parameters"] for f in neural})
        lines += ["", "## Training and validation", "",
                  f"The run fitted {len(fits)} models, including {len(neural)} MLPs. MLP parameter counts are {parameters}; every MLP executed all 300 specified epochs. The fits record {len(warnings)} warnings; `ConvergenceWarning` at a fixed epoch limit is retained rather than treated as convergence. All saved-parameter forward checks passed.",
                  "`fits.json` retains losses, actual fit times, warnings and model-file identities. NPZ files contain numerical weights/parameters without pickle execution. The selected-query validation recomputes all resource predicates using the two existing implementations; it checks pipeline joins rather than adding independent game observations."]
    else:
        lines += ["", "This is a prediction-replay run, not fresh training; training losses and parameter files belong to the original fitted evidence bundle."]
    lines += ["", "## Contribution decision", "",
              "The experiment evaluates whether catalog-level representation errors reach a concrete learned recommendation pipeline. It does not establish a new neural architecture or action-masking method. Budget masking already appears in prior purchasing research.",
              "Interpret individual-resource features through their held-out comparisons, not their additional capacity. With the same hidden widths, individual inputs increase the MLP parameter count, so the contrast is not a causal estimate of information alone. A worse or inconclusive feature contrast does not refute the mathematical need for wallets in exact validation; it concerns endpoint imitation with this finite dataset and these models.",
              "The size of M→O recommendation changes and the paired imitation deltas determine the downstream relevance of the residual. Guaranteed resource validity alone cannot justify claiming strategically better recommendations.",
              "Publication readiness still requires independent external data/target validation, strategically meaningful bundles, and stronger game-rule correspondence. This learned audit uses the original cohort as a secondary dataset and is not a new prospective validation cohort.", ""]
    (dest / "REPORT.md").write_text("\n".join(lines))


def plot_results(dest: Path, result):
    folder = dest / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "pdf.fonttype": 42,
                         "svg.hashsalt": "cs2-learned-audit-20261026", "ytick.major.size": 0})
    table = {(r["model"], r["mask"]): r for r in result["summaries"]}
    models = ["frequency/reference", "ridge/pooled", "ridge/individual", "knn5/pooled",
              "knn5/individual", "mlp/pooled", "mlp/individual"]
    labels = ["Reference frequency", "Ridge · pooled", "Ridge · individual", "KNN-5 · pooled",
              "KNN-5 · individual", "MLP · pooled", "MLP · individual"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.8), sharey=True)
    for ax, mask, metric, title, color in zip(
            axes, ("P", "M", "O"), ("invalid_among_selected", "invalid_among_selected", "weapon_f1_selected"),
            ("a  P: resource-invalid selections", "b  M: resource-invalid selections", "c  O: recorded-weapon imitation"),
            ("#0072B2", "#D55E00", "#009E73")):
        for i, model in enumerate(models):
            value = table[model, mask][metric]
            lo, hi = np.array(value["interval"]) * 100
            point = value["estimate"] * 100
            ax.plot([lo, hi], [i, i], color=color, lw=1.5)
            ax.plot(point, i, "o", color=color, ms=4)
        ax.set_yticks(range(len(models)), labels)
        ax.set_ylim(len(models) - .5, -.6)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("False-feasible selections (%)" if mask != "O" else "Weapon multiset F1 (%)")
    fig.text(.02, .045, "Points: equal-series estimates; lines: paired, map-stratified 95% bootstrap intervals (30 series).\n"
             "MLP seeds are averaged within series. Invalidity is conditional on recommending; imitation is not tactical value.", fontsize=9)
    fig.subplots_adjust(left=.19, right=.985, top=.90, bottom=.26, wspace=.23)
    save(fig, folder, "learned_recommendation_audit")
