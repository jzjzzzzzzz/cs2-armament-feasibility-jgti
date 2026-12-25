"""Joint allocation, cumulative capacities and private-price fidelity audit."""
from __future__ import annotations

import collections
import datetime
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

for _key in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "4")

import numpy as np
import polars as pl

from .cli import PRIMARY, sha256, verify
from .private_prices import (LABELS, direct_private_cost, purchase_graph_minimum,
    private_signature, option_sets, independent_options, verdict)
from .robustness import write_json

FIELDS = ["demo_id", "round_num", "side", "map_name", "scenario", "vocabulary", "private_kind",
          "weapons", "private_spec", "weight", "query_id", "pooled", "per_type", "joint", "no_gifts"]


def state_key(row):
    return row["demo_id"], row["round_num"], row["side"]


def raw_reference(row):
    return tuple(row[k] for k in ("pooled", "per_type", "joint", "no_gifts"))


def macro_interval(series_values, *, external=False):
    if any(v is None for v in series_values):
        return {"estimate": None, "interval": None, "defined_series": sum(v is not None for v in series_values)}
    a = np.asarray(series_values, dtype=float)
    result = {"estimate": float(a.mean()), "interval": None, "defined_series": len(a)}
    if not external:
        draws = np.random.default_rng(20261024).integers(0, len(a), size=(10000, len(a)))
        result["interval"] = np.quantile(a[draws].mean(axis=1), [.025, .975]).tolist()
    return result


def summarize(rows):
    summary, series_output = [], []
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["cohort"], row["scenario"]].append(row)
    for (cohort, scenario), values in sorted(groups.items()):
        series = collections.defaultdict(list)
        for row in values:
            series[row["demo_id"]].append(row)
        by_series = []
        for name, queries in sorted(series.items()):
            row = {"cohort": cohort, "scenario": scenario, "demo_id": name, "queries": len(queries)}
            for schedule in ("L", "D"):
                for baseline in ("P", "M", "T"):
                    denominator = sum(q["weight"] for q in queries if q[f"{schedule}_{baseline}"])
                    failed = sum(q["weight"] for q in queries if q[f"{schedule}_{baseline}"] and not q[f"{schedule}_O"])
                    row[f"{schedule}_{baseline}_FFP"] = failed / denominator if denominator else None
            old_joint = sum(q["weight"] for q in queries if q["L_O"])
            lost = sum(q["weight"] for q in queries if q["L_O"] and not q["D_O"])
            row["price_loss_among_L_O"] = lost / old_joint if old_joint else None
            # Common-denominator nested-set accounting, not causal attribution.
            pool = sum(q["weight"] for q in queries if q["L_P"])
            for key, high, low in (("P_to_M", "L_P", "L_M"), ("M_to_T", "L_M", "L_T"),
                                   ("T_to_O", "L_T", "L_O"), ("O_L_to_O_D", "L_O", "D_O")):
                mass = sum(q["weight"] for q in queries if q[high] and not q[low])
                row["loss_" + key + "_among_L_P"] = mass / pool if pool else None
            by_series.append(row)
        result = {"cohort": cohort, "scenario": scenario, "queries": len(values),
                  "states": len({state_key(v) for v in values}), "series": len(by_series),
                  "accepted": {f"{s}_{b}": sum(r[f"{s}_{b}"] for r in values)
                               for s in ("L", "D") for b in LABELS},
                  "false_feasible_counts": {f"{s}_{b}": sum(r[f"{s}_{b}"] and not r[f"{s}_O"] for r in values)
                                            for s in ("L", "D") for b in ("P", "M", "T")}}
        lost = [r for r in values if r["L_O"] and not r["D_O"]]
        result["price_losses"] = {"queries": len(lost), "states": len({state_key(v) for v in lost}),
                                  "series": len({v["demo_id"] for v in lost})}
        for key in by_series[0]:
            if key.endswith("FFP") or key.startswith("loss_") or key == "price_loss_among_L_O":
                result[key] = macro_interval([s[key] for s in by_series], external=cohort == "iem_rio")
        summary.append(result)
        series_output.extend(by_series)
    return summary, series_output


def graph_checks():
    checks = 0
    for armor, helmet, kit in itertools.product((0, 1, 25, 99, 100), (0, 1), (0, 1)):
        for target in itertools.product((0, 1), repeat=3):
            current = armor, helmet, kit
            direct = direct_private_cost(current, target)
            if direct != purchase_graph_minimum(current, target):
                raise ValueError("Private formula and action graph disagree.")
            lower = direct_private_cost(current, target, durability_aware=False)
            expected_difference = 650 * bool(0 < armor < 100 and not helmet and target[1])
            if direct - lower != expected_difference:
                raise ValueError("Private-price difference identity failed.")
            checks += 1
    return checks


def run_price_study(root: Path, dest: Path, *, check_reference=None):
    if dest.exists():
        raise RuntimeError("Choose a new price-study output directory.")
    verify(root)
    paper_before = {str(p.relative_to(root)): sha256(p) for p in (root / "paper").rglob("*") if p.is_file()}
    dest.mkdir(parents=True)
    begin = time.perf_counter()
    status = {"status": "RUNNING", "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    write_json(dest / "run_receipt.json", status)
    try:
        os.environ["CS2_STUDY_ROOT"] = str(root / "full_study")
        sys.path.insert(0, str(root / "full_study/scripts"))
        from allocation_model import evaluate, private_allocations, stats, bag
        from freeze_targets import band
        library = json.loads((root / "full_study/data/frozen_targets.json").read_text())
        libmap = {(l["side"], l["context"], l["vocabulary"]): l for l in library["libraries"]
                  if l["private"] == "private_bundles"}
        original = root / "full_study/data/analysis_states"
        external = root / "research/external_validation_20261026/results"
        states_by_cohort = {
            "original": json.loads((original / "start_states.json").read_text()),
            "iem_rio": json.loads((external / "start_states.json").read_text()),
        }
        ends_by_cohort = {
            "original": {state_key(s): s for s in json.loads((original / "end_states.json").read_text())},
            "iem_rio": {state_key(s): s for s in json.loads((external / "end_states.json").read_text())},
        }
        lookups = {cohort: {state_key(s): s for s in states} for cohort, states in states_by_cohort.items()}
        queries = pl.read_parquet(root / "full_study/artifacts/query_rows.parquet")
        records, factual, coverage, examples = [], [], [], []
        checked_profiles, pricing_vectors = set(), 0
        source_reference_matches, primary_regressions, independent_queries = 0, 0, 0
        boundary_checks = graph_checks()

        def evaluate_row(cohort, row, *, primary=False):
            nonlocal pricing_vectors, source_reference_matches, primary_regressions, independent_queries
            state = lookups[cohort][state_key(row)]
            players = state["players"]
            spec = json.loads(row["private_spec"])
            weapons = json.loads(row["weapons"])
            if row["private_kind"] != "private_bundles":
                lower = private_allocations(stats(players), row["private_kind"], tuple(spec))
                aware, independent = lower, lower  # no new required helmets in this target kind
            else:
                key = private_signature(players), tuple(tuple(v) for v in spec)
                lower, aware = option_sets(*key)
                independent = independent_options(*key)
                if key not in checked_profiles:
                    if aware != independent:
                        raise ValueError("Independent private-cost enumerations disagree.")
                    if lower != private_allocations(stats(players), "private_bundles", key[1]):
                        raise ValueError("Existing optimistic private-cost implementation differs.")
                    checked_profiles.add(key)
                    pricing_vectors += len(aware)
            low = verdict(players, row["side"], weapons, row["vocabulary"], lower)
            high = verdict(players, row["side"], weapons, row["vocabulary"], aware)
            other = verdict(players, row["side"], weapons, row["vocabulary"], independent, independent=True)
            if high != other:
                raise ValueError(f"Independent P/M/T/O/N discrepancy: {cohort}/{row['query_id']}")
            if any(d and not l for l, d in zip(low, high)):
                raise ValueError("Private-price monotonicity violation.")
            existing = low[0], low[1], low[3], low[4]
            if existing != raw_reference(row):
                raise ValueError(f"Optimistic reference-label regression: {cohort}/{row['query_id']}")
            source_reference_matches += 1
            independent_queries += 1
            primary_regressions += int(primary and low == high)
            record = {"cohort": cohort, "scenario": row["scenario"], "demo_id": row["demo_id"],
                      "round_num": row["round_num"], "side": row["side"], "map_name": row["map_name"],
                      "query_id": row["query_id"], "weight": row["weight"], "weapons": row["weapons"],
                      "private_spec": row["private_spec"], "primary_control": primary,
                      **{f"L_{b}": v for b, v in zip(LABELS, low)},
                      **{f"D_{b}": v for b, v in zip(LABELS, high)}}
            records.append(record)
            if low[3] and not high[3] and len(examples) < 12:
                examples.append({**record, "initial_players": players, "optimistic_private_options": lower,
                                 "state_aware_private_options": aware})

        for cohort, primary_rows in (
            ("original", queries.filter(pl.col("primary")).select(FIELDS).to_dicts()),
            ("iem_rio", pl.read_parquet(external / "query_rows.parquet")
             .with_columns(pl.lit(PRIMARY).alias("scenario")).select(FIELDS).to_dicts()),
        ):
            for row in primary_rows:
                evaluate_row(cohort, row, primary=True)
            print(cohort, "primary regression and threshold checks", len(primary_rows), flush=True)
        original_profiles = queries.filter(pl.col("private_kind") == "private_bundles").select(FIELDS).to_dicts()
        for index, row in enumerate(original_profiles, 1):
            evaluate_row("original", row)
            if index % 50000 == 0:
                print("original private-profile queries", index, flush=True)
        del original_profiles
        remaining = queries.filter(~pl.col("primary") & (pl.col("private_kind") != "private_bundles")).select(FIELDS).to_dicts()
        for index, row in enumerate(remaining, 1):
            evaluate_row("original", row)
            if index % 100000 == 0:
                print("original remaining factorial queries", index, flush=True)
        del remaining
        next_id = 30000000
        for vocab, context_kind in itertools.product(("categories", "exact_weapons", "merged_assault"),
                                                     ("matched_context", "ALL")):
            scenario = f"{vocab}/private_bundles/{context_kind}"
            count = 0
            for state in states_by_cohort["iem_rio"]:
                context = band([p["cash"] for p in state["players"]]) if context_kind == "matched_context" else "ALL"
                lib = libmap[state["side"], context, vocab]
                coverage.append({"cohort": "iem_rio", "scenario": scenario, "state": state_key(state),
                                 "reference_targets": len(lib["targets"])})
                for target in lib["targets"]:
                    original_answer = evaluate(state["players"], state["side"], target, vocab, "private_bundles")
                    next_id += 1
                    row = {"scenario": scenario, "query_id": next_id, "demo_id": state["demo_id"],
                           "round_num": state["round_num"], "side": state["side"], "map_name": state["map_name"],
                           "vocabulary": vocab, "private_kind": "private_bundles", "weight": target["weight"],
                           "weapons": json.dumps(target["weapons"]), "private_spec": json.dumps(target["private_spec"]),
                           **{k: original_answer[k] for k in ("pooled", "per_type", "joint", "no_gifts")}}
                    evaluate_row("iem_rio", row)
                    count += 1
            print("iem_rio", scenario, count, flush=True)
        # Actual endpoint profiles are a falsification control, not a selected
        # configuration recommendation or a proof of all engine execution paths.
        for cohort, states in states_by_cohort.items():
            for state in states:
                end = ends_by_cohort[cohort][state_key(state)]
                spec = tuple(sorted(stats(end["players"])))
                key = private_signature(state["players"]), spec
                _, aware = option_sets(*key)
                other_options = independent_options(*key)
                if aware != other_options:
                    raise ValueError("Factual profile price options disagree.")
                for vocab in ("categories", "exact_weapons", "merged_assault"):
                    weapons = sorted(bag(end["players"], vocab).elements())
                    a = verdict(state["players"], state["side"], weapons, vocab, aware)
                    b = verdict(state["players"], state["side"], weapons, vocab, other_options, independent=True)
                    if a != b:
                        raise ValueError("Factual endpoint solvers disagree.")
                    factual.append({"cohort": cohort, "state": state_key(state), "vocabulary": vocab,
                                    "joint_state_aware": a[3]})
        write_json(dest / "factual_controls.json", factual)
        if any(not r["joint_state_aware"] for r in factual):
            raise ValueError("A factual endpoint fails the state-aware price model; preserve and investigate.")
        summaries, series = summarize(records)
        if check_reference:
            from .robustness import compare_values
            compare_values(summaries, json.loads(check_reference.read_text()))
        pl.DataFrame(records).write_parquet(dest / "query_rows.parquet", compression="zstd")
        write_json(dest / "summaries.json", summaries)
        write_json(dest / "series.json", series)
        write_json(dest / "coverage.json", coverage)
        write_json(dest / "price_loss_examples.json", examples)
        write_json(dest / "validation.json", {"status": "PASS", "direct_vs_action_graph_boundary_checks": boundary_checks,
                   "unique_private_profile_option_checks": len(checked_profiles), "checked_cost_vectors": pricing_vectors,
                   "source_reference_queries_matched": source_reference_matches,
                   "primary_count_queries_unchanged": primary_regressions,
                   "all_query_independent_P_M_T_O_N_checks": independent_queries,
                   "factual_state_profile_controls": len(factual), "factual_failures": 0,
                   "monotonicity_violations": 0, "hierarchy_violations": 0,
                   "saved_summary_matches": bool(check_reference),
                   "scope": "distinct private-price graph/formula and allocation recurrences; shared measured inputs and declared rules"})
        verify(root)
        if any(sha256(root / p) != digest for p, digest in paper_before.items()):
            raise RuntimeError("Original manuscript changed during price study.")
        sources = ["src/cs2_armament/private_prices.py", "src/cs2_armament/price_study.py", "uv.lock",
                   "research/private_price_fidelity_20261026/PLAN.md", "research/threshold_capacity_20261026/PLAN.md",
                   "full_study/data/analysis_states/start_states.json", "full_study/data/analysis_states/end_states.json",
                   "full_study/data/frozen_targets.json", "full_study/artifacts/query_rows.parquet",
                   "research/external_validation_20261026/results/start_states.json",
                   "research/external_validation_20261026/results/end_states.json",
                   "research/external_validation_20261026/results/query_rows.parquet"]
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        status.update(status="COMPLETE", completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      seconds=time.perf_counter() - begin, queries=len(records), cpu_only=True,
                      peak_process_rss_bytes=int(rss if sys.platform == "darwin" else rss * 1024),
                      python=platform.python_version(), platform=platform.platform(),
                      source_sha256={p: sha256(root / p) for p in sources},
                      protected_paper_sha256=paper_before,
                      output_sha256={str(p.relative_to(dest)): sha256(p) for p in dest.iterdir()
                                     if p.is_file() and p.name != "run_receipt.json"})
        write_json(dest / "run_receipt.json", status)
        print(json.dumps({"status": "COMPLETE", "queries": len(records), "seconds": status["seconds"]}))
    except Exception as exc:
        status.update(status="FAILED", error_type=type(exc).__name__, error=str(exc), seconds=time.perf_counter() - begin)
        write_json(dest / "run_receipt.json", status)
        raise
