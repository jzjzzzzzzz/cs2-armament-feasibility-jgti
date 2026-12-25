"""Deterministic vector figures drawn only from supplemental results.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"P": "#0072B2", "M": "#D55E00"}


def save(fig, folder, stem):
    for suffix in ("pdf", "svg", "png"):
        metadata = ({"CreationDate": None, "ModDate": None} if suffix == "pdf"
                    else {"Date": None} if suffix == "svg" else None)
        fig.savefig(folder / f"{stem}.{suffix}", dpi=180, metadata=metadata)
        if suffix == "svg":
            path = folder / f"{stem}.{suffix}"
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def plot(dest: Path):
    result = json.loads((dest / "results.json").read_text())
    folder = dest / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "STIXGeneral", "font.size": 10, "axes.titlesize": 11,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "cs2-reference-20261025",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.linewidth": .65,
        "xtick.major.size": 3, "ytick.major.size": 0,
        "savefig.facecolor": "white",
    })
    # Every individual deletion is displayed; the dotted line is the frozen estimate.
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.55), sharey=True)
    map_entries = result["evaluation_influence"]["evaluation_map"]
    names = ["Any one series"] + ["Without " + r["omitted"].removeprefix("de_").title()
                                     for r in map_entries]
    for j, (name, ax) in enumerate(zip(("P", "M"), axes)):
        ax.axvline(result["primary_macro"][j] * 100, color=".45", lw=.9, ls=(0, (3, 3)))
        for i, entry in enumerate(result["evaluation_influence"]["evaluation_series"]):
            ax.plot(entry["macro"][j] * 100, (i % 5 - 2) * .045,
                    "o", ms=3.4, color=COLORS[name], alpha=.7, markeredgewidth=0)
        for i, entry in enumerate(map_entries, start=1):
            ax.plot(entry["macro"][j] * 100, i, "s", color=COLORS[name], ms=5)
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - .5, -.6)
        ax.set_xlabel("False-feasible proportion (%)")
        ax.set_title(f"{'a' if j == 0 else 'b'}  {name}: fixed-reference deletion sensitivity", loc="left")
        ax.tick_params(axis="y", pad=7)
    axes[0].text(0, -.25, "Dots: all 30 series deletions; squares: all five map deletions.\n"
                 "Dashed lines: original 30-series estimates. Each value retains equal-series weighting.",
                 transform=axes[0].transAxes, fontsize=9, va="top")
    fig.subplots_adjust(left=.20, right=.98, bottom=.28, top=.88, wspace=.24)
    save(fig, folder, "evaluation_influence")

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    labels = ["Original support: fixed", "Reference resampling", "Reference + evaluation",
              "Stable contexts: fixed", "Reference resampling", "Reference + evaluation"]
    for j, (name, ax) in enumerate(zip(("P", "M"), axes[:2])):
        for base, support in ((0, "full"), (3, "stable")):
            data = result["supports"][support]
            ax.plot(data["baseline"]["full_support_macro"][j] * 100, base,
                    "D", ms=5, color=COLORS[name])
            for offset, key in ((1, "reference_only_exact"),
                                (2, "crossed_reference_and_evaluation_resampling")):
                lo, mid, hi = np.array(data[key][name]["q025_q50_q975"]) * 100
                ax.plot([lo, hi], [base + offset] * 2, color=COLORS[name], lw=1.7)
                ax.plot(mid, base + offset, "o", ms=4, color=COLORS[name])
        ax.axhline(2.5, color=".82", lw=.65)
        ax.set_yticks(range(6), labels if j == 0 else [""] * 6)
        ax.set_ylim(5.7, -.7)
        ax.set_xlabel("False-feasible proportion (%)")
        ax.set_title(f"{'a' if j == 0 else 'b'}  {name}: reference sensitivity", loc="left")
        ax.tick_params(axis="y", pad=7)
    matrix = np.array([row["donor_counts"] for row in result["context_table"]])
    ax = axes[2]
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max(), aspect="auto")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", fontsize=9,
                    color="white" if matrix[row, col] > .55 * matrix.max() else "black")
    context_labels = [r["context"].replace("counter-terrorist/", "CT · ")
                      .replace("terrorist/", "T · ")
                      .replace("pistol_or_very_low", "very low") for r in result["context_table"]]
    ax.set_yticks(range(len(context_labels)), context_labels)
    ax.set_xticks(range(5), [x.replace("pilot", "") for x in result["reference_series"]])
    ax.set_xlabel("Reference series")
    ax.set_title("c  Reference endpoints by context", loc="left")
    ax.tick_params(axis="y", pad=5)
    note = (f"Lines: central 95% resampling ranges; dots: medians; diamonds: frozen-reference estimates.\n"
            f"Original-support ranges condition on retaining all contexts (probability "
            f"{result['full_context_support_probability']:.5f}). Stable contexts exclude T low.\n"
            "Reference resampling ranges are sensitivity diagnostics, not population confidence intervals.")
    fig.text(.02, .035, note, fontsize=9, va="bottom")
    fig.subplots_adjust(left=.20, right=.985, top=.88, bottom=.30, wspace=.73)
    save(fig, folder, "reference_sensitivity")
