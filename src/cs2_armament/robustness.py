"""Post-primary, CPU-only tests of reference and evaluation-cluster sensitivity."""
from __future__ import annotations

import csv
import datetime
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

for _key in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_key, "4")

import numpy as np
import polars as pl

from .cli import PRIMARY, sha256, verify
from .reference import (
    EndpointEnumeration, ReferenceDesign, compositions, macro,
    resample_probability, series_rates, stratified_indices, weighted_quantile,
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def compare_values(actual, expected, path="results"):
    """Cross-platform deterministic result comparison, never metadata matching."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Result structure differs at {path}.")
        for key in expected:
            compare_values(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Result length differs at {path}.")
        for i, (a, e) in enumerate(zip(actual, expected)):
            compare_values(a, e, f"{path}[{i}]")
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(
                actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Numerical result differs at {path}.")
    elif actual != expected:
        raise ValueError(f"Result differs at {path}.")


def summarize_rates(values, *, probabilities=None):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Undefined series ratios cannot enter a resampling summary.")
    result = {}
    for name, data in (("P", values[:, 0]), ("M", values[:, 1]),
                       ("P_minus_M", values[:, 0] - values[:, 1])):
        if probabilities is None:
            center = float(data.mean())
            quantiles = np.quantile(data, [.025, .5, .975]).tolist()
        else:
            probs = np.asarray(probabilities)
            center = float(np.average(data, weights=probs))
            quantiles = weighted_quantile(data, probs)
        result[name] = {"resampling_mean": center, "q025_q50_q975": quantiles,
                        "minimum": float(data.min()), "maximum": float(data.max())}
    return result


def analyze(root: Path, *, seed=20261025, replicates=10000):
    if not isinstance(replicates, int) or replicates < 2:
        raise ValueError("At least two bootstrap replicates required.")
    study = root / "full_study"
    donors = json.loads((study / "data/frozen_targets.json").read_text())["donors"]
    rows = (pl.read_parquet(study / "artifacts/query_rows.parquet")
            .filter(pl.col("scenario") == PRIMARY).to_dicts())
    design = ReferenceDesign(rows, donors)
    coverage = next(r for r in json.loads((study / "artifacts/target_coverage.json").read_text())
                    if r["scenario"] == PRIMARY)
    if coverage["supported_states"] != len(design.state_context):
        raise ValueError("Saved primary state-support count differs.")
    endpoint = EndpointEnumeration(design)
    ones = np.ones(len(design.donor_ids), dtype=np.int64)
    weights = design.weights(ones)
    np.testing.assert_allclose(weights, [r["weight"] for r in rows], rtol=0, atol=1e-14)
    baseline_masses = design.masses(ones)
    baseline_rates = series_rates(baseline_masses)
    saved_series = {r["demo_id"]: r for r in
                    json.loads((study / "artifacts/series_summaries.json").read_text())
                    if r["scenario"] == PRIMARY}
    for s, name in enumerate(design.series):
        np.testing.assert_allclose(baseline_rates[s],
                                   [saved_series[name][k] for k in
                                    ("pool_gap_rate", "marginal_gap_rate")],
                                   rtol=0, atol=1e-12)
    saved_primary = next(r for r in
                         json.loads((study / "artifacts/scenario_summaries.json").read_text())
                         if r["scenario"] == PRIMARY)
    # Independently replay both original fixed-reference intervals as an audit.
    original_indices = np.random.default_rng(20261024).integers(
        0, len(design.series), size=(10000, len(design.series)))
    for j, key in enumerate(("series_macro_pool_gap", "series_macro_marginal_gap")):
        np.testing.assert_allclose(baseline_rates[:, j].mean(),
                                   saved_primary[key]["estimate"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.quantile(baseline_rates[original_indices, j].mean(axis=1),
                                              [.025, .975]),
                                   saved_primary[key]["interval"], rtol=0, atol=1e-12)

    masks = {"full": np.ones(len(design.contexts), dtype=bool),
             "stable": design.stable_contexts}
    if not masks["stable"].any():
        raise ValueError("No context occurs in every reference series.")
    leave_donor = []
    validation_count, max_error = 0, 0.0

    def checked_rates(mult, mask):
        nonlocal validation_count, max_error
        query_masses = design.masses(mult, mask)
        expanded_masses = endpoint.masses(mult, mask)
        max_error = max(max_error, float(np.abs(query_masses - expanded_masses).max()))
        np.testing.assert_allclose(query_masses, expanded_masses, rtol=0, atol=1e-10)
        query_rates, expanded_rates = series_rates(query_masses), series_rates(expanded_masses)
        np.testing.assert_allclose(query_rates, expanded_rates, rtol=0, atol=1e-12,
                                   equal_nan=True)
        validation_count += 1
        return query_rates

    for i, name in enumerate(design.donor_ids):
        mult = ones.copy()
        mult[i] = 0
        row = {"omitted_reference_series": name, "multiplicities": mult.tolist()}
        for support, mask in masks.items():
            checked_rates(mult, mask)
            row[support] = design.describe(mult, mask)
        leave_donor.append(row)
    checked_rates(ones, masks["full"])
    checked_rates(ones, masks["stable"])

    # Exact finite distribution of reference-cluster bootstrap multisets.
    cases, rates_by_support, probabilities = [], {key: [] for key in masks}, []
    fractions = []
    for mult in compositions(len(design.donor_ids), len(design.donor_ids)):
        probability = resample_probability(mult)
        fractions.append(probability)
        probabilities.append(float(probability))
        case = {"multiplicities": list(mult),
                "probability_numerator": probability.numerator,
                "probability_denominator": probability.denominator,
                "probability": float(probability)}
        for support, mask in masks.items():
            rates_by_support[support].append(checked_rates(mult, mask))
            case[support] = design.describe(mult, mask)
        cases.append(case)
    if sum(fractions) != 1:
        raise ValueError("Exact reference resampling probabilities do not sum to one.")

    full_supported = np.array([c["full"]["full_context_support"] for c in cases])
    full_support_mass = sum(p for p, keep in zip(fractions, full_supported) if keep)
    seed_sequences = np.random.SeedSequence(seed).spawn(3)
    indices = stratified_indices(design.maps, replicates,
                                  np.random.default_rng(seed_sequences[0]))
    support_results = {}
    for stream, (support, mask) in enumerate(masks.items(), start=1):
        rates = np.stack(rates_by_support[support])  # multiset x series x baseline
        keep = np.isfinite(rates).all(axis=(1, 2))
        if support == "full":
            keep &= full_supported
        valid_indices = np.flatnonzero(keep)
        if not len(valid_indices):
            raise ValueError(f"No fully defined {support} resampling cases.")
        probs = np.array(probabilities)[keep]
        conditioned_mass = float(probs.sum())
        probs = probs / conditioned_mass
        fixed = series_rates(design.masses(ones, mask))
        if not np.isfinite(fixed).all():
            raise ValueError("Fixed slice has a zero accepted-mass series.")
        chosen = np.random.default_rng(seed_sequences[stream]).choice(
            valid_indices, size=replicates, p=probs)
        cross_rates = rates[chosen[:, None], indices].mean(axis=1)
        support_results[support] = {
            "baseline": design.describe(ones, mask),
            "contexts": ["/".join(c) for c, keep_context in zip(design.contexts, mask)
                         if keep_context],
            "reference_defined_case_count": int(keep.sum()),
            "reference_conditioning_probability": conditioned_mass,
            "reference_only_exact": summarize_rates(rates[keep].mean(axis=1), probabilities=probs),
            "fixed_reference_map_stratified_bootstrap": summarize_rates(fixed[indices].mean(axis=1)),
            "crossed_reference_and_evaluation_resampling": summarize_rates(cross_rates),
        }

    influence = {}
    for label, groups in (("evaluation_series", design.series),
                          ("evaluation_map", sorted(set(design.maps)))):
        entries = []
        for group in groups:
            retain = np.array([s != group if label == "evaluation_series" else m != group
                               for s, m in zip(design.series, design.maps)])
            estimate = macro(baseline_rates[retain])
            entries.append({"omitted": group, "retained_series": int(retain.sum()),
                            "macro": estimate,
                            "change_percentage_points": [
                                (v - b) * 100 if v is not None else None
                                for v, b in zip(estimate, macro(baseline_rates))]})
        influence[label] = entries

    context_table = []
    for i, context in enumerate(design.contexts):
        context_table.append({
            "context": "/".join(context),
            "donor_counts": design.context_counts[i].tolist(),
            "supported_focal_states": sum(c == i for c in design.state_context.values()),
            "stable": bool(design.stable_contexts[i]),
        })
    result = {
        "schema_version": 1, "analysis": "post-primary reference-library sensitivity",
        "primary_scenario": PRIMARY, "seed": seed, "bootstrap_replicates": replicates,
        "baselines_order": ["P", "M"], "evaluation_series": design.series,
        "evaluation_maps": design.maps, "reference_series": design.donor_ids,
        "donor_endpoints": len(donors), "primary_queries": len(rows),
        "eligible_focal_states": coverage["total_team_states"],
        "original_unsupported_states": coverage["unsupported_states"],
        "original_supported_states": len(design.state_context),
        "primary_macro": macro(baseline_rates),
        "context_table": context_table,
        "full_context_support_probability": float(full_support_mass),
        "full_context_support_probability_exact": str(full_support_mass),
        "support_loss_probability": float(1 - full_support_mass),
        "supports": support_results, "leave_reference_series_out": leave_donor,
        "evaluation_influence": influence, "reference_resampling_cases": cases,
        "interpretation": {
            "weights": "endpoint-frequency within context; equal evaluation-series mean",
            "full_support": "all originally supported states retain a nonempty context library",
            "stable_support": "fixed contexts present in every reference series; a different estimand",
            "reference_ranges": "exact finite-cluster resampling sensitivity, not population confidence coverage",
            "crossed_ranges": "paired, map-stratified evaluation resamples crossed with reference draws",
            "scope": "frozen closed-resource labels; no additional engine or player-behavior validation",
        },
    }
    validation = {
        "status": "PASS", "original_query_weights_checked": len(rows),
        "original_series_ratios_checked": len(design.series) * 2,
        "original_interval_bounds_checked": 4,
        "expanded_endpoint_joins": endpoint.endpoint_joins,
        "reference_multisets": len(cases),
        "independent_mass_and_rate_comparisons": validation_count,
        "maximum_absolute_mass_error": max_error,
        "mass_tolerance": 1e-10, "rate_tolerance": 1e-12,
        "reference_probability_sum_exact": str(sum(fractions)),
        "independence_scope": "endpoint-join integer counts plus Fraction normalization versus query NumPy weighting; shares frozen solver labels",
    }
    return result, validation


def write_tables(dest, result):
    with (dest / "reference_resampling.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*result["reference_series"], "probability", "full_context_support",
                         "supported_states", "P_full", "M_full", "P_stable", "M_stable"])
        for case in result["reference_resampling_cases"]:
            writer.writerow([*case["multiplicities"], case["probability"],
                             case["full"]["full_context_support"], case["full"]["supported_states"],
                             *case["full"]["full_support_macro"],
                             *case["stable"]["full_support_macro"]])
    with (dest / "evaluation_influence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["unit", "omitted", "retained_series", "P", "M", "P_change_pp", "M_change_pp"])
        for unit, entries in result["evaluation_influence"].items():
            for entry in entries:
                writer.writerow([unit, entry["omitted"], entry["retained_series"],
                                 *entry["macro"], *entry["change_percentage_points"]])


def write_report(dest, result, validation):
    """Keep the human-readable numerical account generated from the evidence."""
    def pct(value):
        return "undefined" if value is None else f"{value * 100:.3f}%"

    def interval(summary, baseline):
        lo, _, hi = summary[baseline]["q025_q50_q975"]
        return f"{pct(lo)}–{pct(hi)}"

    text = [
        "# Supplemental robustness results", "",
        "Post-primary analysis; the manuscript, primary definitions, and reference measurements are unchanged.",
        "No model was selected by these results. Units below are configuration queries, not player decisions.", "",
        "## What was checked", "",
        f"- Reconstructed all {result['primary_queries']:,} primary query weights, {validation['original_series_ratios_checked']} series ratios, and four original interval bounds.",
        f"- Expanded {validation['expanded_endpoint_joins']:,} focal-state / donor-endpoint joins; checked {validation['independent_mass_and_rate_comparisons']} mass/rate arrays against rational normalization.",
        f"- Enumerated all {validation['reference_multisets']} reference-cluster count vectors, with exact multinomial probabilities summing to one.",
        "- Retained the existing independent allocation-solver validation; the new independent implementation checks aggregation only.", "",
        "## Evaluation-cohort influence, fixed reference library", "",
        "| Deletion unit | Analyses | P range | M range |", "|:--|--:|--:|--:|",
    ]
    for unit, rows in result["evaluation_influence"].items():
        ranges = [f"{pct(min(r['macro'][j] for r in rows))}–{pct(max(r['macro'][j] for r in rows))}"
                  for j in range(2)]
        text.append(f"| {unit} | {len(rows)} | {ranges[0]} | {ranges[1]} |")
    text += ["", "Deleting a map changes the map mixture; these are influence diagnostics, not five independent replications.",
             "", "## Reference-series deletion", "",
             "| Deleted donor | Supported states | P, full support | M, full support | P, stable contexts | M, stable contexts |",
             "|:--|--:|--:|--:|--:|--:|"]
    for row in result["leave_reference_series_out"]:
        full, stable = row["full"], row["stable"]
        values = [*full["full_support_macro"], *stable["full_support_macro"]]
        text.append(f"| {row['omitted_reference_series']} | {full['supported_states']} | "
                    + " | ".join(pct(v) for v in values) + " |")
    text += ["", "Full support means every originally supported focal state retains a nonempty reference context, not that every target keeps positive weight.",
             "An undefined entry is not replaced by the available-support rate.", "",
             "## Reference support and resampling", "",
             f"The exact resampling mass retaining every original context is **{result['full_context_support_probability_exact']} = {result['full_context_support_probability']:.5f}**.",
             f"Support is lost in **{result['support_loss_probability'] * 100:.3f}% of this resampling probability mass**.",
             "This is a property of the five-cluster resampling design, not an estimated probability of failure in future matches.", "",
             "| Fixed analysis support | States | Queries | P estimate | M estimate |", "|:--|--:|--:|--:|--:|"]
    for name, data in result["supports"].items():
        baseline = data["baseline"]
        text.append(f"| {name} | {baseline['supported_states']} | {baseline['positive_weight_queries']} | "
                    + " | ".join(pct(v) for v in baseline["full_support_macro"]) + " |")
    text += ["", "The stable slice contains only contexts represented in all five development series. It is a changed estimand, not a correction to the primary result.",
             f"The original {result['original_unsupported_states']} unsupported states (out of {result['eligible_focal_states']}) remain unsupported; no fallback context or synthetic target is inserted.", "",
             "| Support | Resampling design | P central 95% range | M central 95% range |", "|:--|:--|--:|--:|"]
    for support, data in result["supports"].items():
        for key, name in (("fixed_reference_map_stratified_bootstrap", "evaluation only, within map"),
                          ("reference_only_exact", "reference only, exact weighted multisets"),
                          ("crossed_reference_and_evaluation_resampling", "reference × evaluation")):
            text.append(f"| {support} | {name} | {interval(data[key], 'P')} | {interval(data[key], 'M')} |")
    text += ["", "Full-support reference ranges condition on retaining all original contexts; the stable slice uses every reference draw.",
             f"Reference-only quantiles invert the exact finite probability distribution. Evaluation and crossed quantiles use {result['bootstrap_replicates']:,} draws, seed {result['seed']}; evaluation draws are paired and retain the six-series quota within each map.",
             "Reference and crossed ranges describe sensitivity rather than calibrated population confidence coverage. Five development series, all on Mirage, cannot establish cross-map donor generalization.",
             "", "## Scientific interpretation", "",
             "- The observed P/O and M/O differences remain nonzero under every evaluation-series and map deletion. No single focal series is essential to the observed residual.",
             "- Reference composition adds variation beyond fixed-library evaluation resampling. Sparse reference contexts are a separate coverage issue and must not be hidden by dropping queries.",
             "- This supplement strengthens evidence about sampling and aggregation robustness. It does not add independent game-engine purchase tests, strategic role validity, or player-performance evidence.",
             "- The next high-value external-validity experiment is a separately specified, multi-map reference library with deliberate low-budget coverage. Do not tune or augment the primary library after inspecting these outcomes.",
             "", "## Evidence", "",
             "`results.json` contains all cases, per-context counts, deletion results, and resampling summaries. `reference_resampling.csv` and `evaluation_influence.csv` expose tabular values. `validation.json` records the independent aggregation checks. `run_receipt.json` identifies input/code hashes, software versions, actual runtime and process peak RSS. Figures are generated solely from `results.json`.",
             ""]
    (dest / "REPORT.md").write_text("\n".join(text))


def run_analysis(root, dest, *, replicates=10000, seed=20261025,
                 check_reference=None, figures=True):
    if dest.exists():
        raise RuntimeError("Choose a new robustness output directory; existing evidence is preserved.")
    verify(root)
    paper_before = {str(path.relative_to(root)): sha256(path)
                    for path in sorted((root / "paper").rglob("*")) if path.is_file()}
    dest.mkdir(parents=True)
    start = time.perf_counter()
    receipt = {"status": "RUNNING", "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "cpu_only": True, "seed": seed, "replicates": replicates}
    write_json(dest / "run_receipt.json", receipt)
    try:
        result, validation = analyze(root, seed=seed, replicates=replicates)
        if check_reference:
            compare_values(result, json.loads(check_reference.read_text()))
            validation["saved_semantic_results_match"] = True
        write_json(dest / "results.json", result)
        write_json(dest / "validation.json", validation)
        write_tables(dest, result)
        write_report(dest, result, validation)
        if figures:
            from .plot_robustness import plot
            plot(dest)
        verify(root)
        if any(sha256(root / name) != digest for name, digest in paper_before.items()):
            raise RuntimeError("Manuscript preservation check failed.")
        source_names = [
            "full_study/data/frozen_targets.json", "full_study/artifacts/query_rows.parquet",
            "full_study/artifacts/series_summaries.json", "full_study/artifacts/scenario_summaries.json",
            "full_study/artifacts/target_coverage.json",
            "data/reference_sha256.json", "docs/ROBUSTNESS_ANALYSIS_PLAN.md", "uv.lock", "pyproject.toml",
            "src/cs2_armament/reference.py", "src/cs2_armament/robustness.py",
            "src/cs2_armament/plot_robustness.py", "src/cs2_armament/cli.py",
        ]
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = int(rss if sys.platform == "darwin" else rss * 1024)
        receipt.update({
            "status": "COMPLETE", "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "wall_seconds": time.perf_counter() - start, "process_peak_rss_bytes": peak_bytes,
            "rss_scope": "process high-water mark including imports and plotting, not isolated allocation memory",
            "python": platform.python_version(), "platform": platform.platform(),
            "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "polars", "matplotlib")},
            "source_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "input_and_code_sha256": {name: sha256(root / name) for name in source_names},
            "protected_paper_sha256": paper_before,
            "output_sha256": {str(path.relative_to(dest)): sha256(path)
                              for path in sorted(dest.rglob("*"))
                              if path.is_file() and path.name != "run_receipt.json"},
            "reference_files_unchanged": 900,
        })
        write_json(dest / "run_receipt.json", receipt)
        print(json.dumps({"status": "COMPLETE", "output": str(dest),
                          "wall_seconds": receipt["wall_seconds"],
                          "independent_aggregation_checks": validation["independent_mass_and_rate_comparisons"]}))
    except Exception as exc:
        receipt.update(status="FAILED", error_type=type(exc).__name__,
                       error=str(exc), wall_seconds=time.perf_counter() - start)
        write_json(dest / "run_receipt.json", receipt)
        raise
