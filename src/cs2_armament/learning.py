"""CPU supervised equipment preferences, audited against fixed resource masks.

This is imitation of recorded armament counts, not tactical reward learning.
The independent reference catalog and every P/M/O/N label remain unchanged.
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import sys
import time
import warnings

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_key, "4")

import numpy as np
import polars as pl

from .cli import PRIMARY, sha256, verify
from .reference import stratified_indices
from .robustness import write_json

SEEDS = (20261026, 20261027, 20261028)
MASKS = {"U": None, "P": "pooled", "M": "per_type", "O": "joint", "N": "no_gifts"}


def state_id(row):
    return f"{row['demo_id']}/{row['round_num']}/{row['side']}"


def counts(players, categories):
    reverse = {w: i for i, names in enumerate(categories.values()) for w in names}
    result = np.zeros(len(categories) + 2)
    for p in players:
        if p["primary"] is not None:
            result[reverse[p["primary"]]] += 1
        result[-2] += p["armor"] > 0
        result[-1] += p["kit"]
    return result / 5


def features(state, categories, individual=False):
    """Explicit start-only whitelist; identities and endpoint fields are ignored."""
    reverse = {w: i for i, names in enumerate(categories.values()) for w in names}
    players = state["players"]
    if len(players) != 5:
        raise ValueError("Exactly five starting players required.")
    held = np.zeros(len(categories))
    tuples = []
    for p in players:
        primary = np.zeros(len(categories))
        if p["primary"] is not None:
            primary[reverse[p["primary"]]] = 1
            held += primary
        tuples.append((p["cash"] / 16000, float(p["armor"] > 0),
                       float(p["helmet"]), float(p["kit"]), *primary))
    result = [float(state["side"] == "counter-terrorist"), state["round_num"] / 60,
              sum(p["cash"] for p in players) / 80000,
              sum(p["armor"] > 0 for p in players) / 5,
              sum(p["helmet"] for p in players) / 5,
              sum(p["kit"] for p in players) / 5, *(held / 5)]
    if individual:
        result += [v for row in sorted(tuples) for v in row]
    return np.array(result, dtype=float)


def candidate_counts(row, categories):
    weapon = collections.Counter(json.loads(row["weapons"]))
    private = json.loads(row["private_spec"])
    return np.array([*(weapon[k] for k in categories), *private], dtype=float) / 5


def choose(scores, rows, mask, *, masks=None):
    """Equal mathematical scores use a 1e-12 numerical tie contract."""
    definitions = MASKS if masks is None else masks
    eligible = [i for i, row in enumerate(rows) if definitions[mask] is None or row[definitions[mask]]]
    if not eligible:
        return None
    return min(eligible, key=lambda i: (-round(float(scores[i]), 12), rows[i]["target_index"]))


def quality(target, truth):
    a, b = np.rint(np.array(target) * 5), np.rint(np.array(truth) * 5)
    denominator = sum(a[:-2]) + sum(b[:-2])
    return {"weapon_f1": float(2 * np.minimum(a[:-2], b[:-2]).sum() / denominator)
            if denominator else 1.0,
            "configuration_exact": bool(np.array_equal(a, b)),
            "private_count_mae": float(np.abs(a[-2:] - b[-2:]).mean())}


def series_weights(states):
    sizes = collections.Counter(s["demo_id"] for s in states)
    weight = np.array([1 / sizes[s["demo_id"]] for s in states])
    return weight / weight.mean()


def make_folds(states):
    result = []
    for map_name in sorted({s["map_name"] for s in states}):
        train = [s for s in states if s["map_name"] != map_name]
        test = [s for s in states if s["map_name"] == map_name]
        train_ids, test_ids = ({s["demo_id"] for s in group} for group in (train, test))
        train_players, test_players = ({p["steamid"] for s in group for p in s["players"]}
                                      for group in (train, test))
        if train_ids & test_ids or train_players & test_players:
            raise ValueError("Series/player overlap in leave-map-out fold.")
        result.append({"test_map": map_name, "train_series": sorted(train_ids),
                       "test_series": sorted(test_ids), "train_states": len(train),
                       "test_states": len(test), "shared_players": 0})
    return result


def validate_predictions(states, categories, predictions):
    inputs = {state_id(s): s for s in states}
    expected = {(f"{family}/{rep}", 0) for family in ("knn5", "ridge")
                for rep in ("pooled", "individual")}
    expected |= {(f"mlp/{rep}", seed) for rep in ("pooled", "individual") for seed in SEEDS}
    seen = collections.defaultdict(set)
    for row in predictions:
        key = row["state_id"]
        model_seed = row["model"], row["seed"]
        if key not in inputs or model_seed not in expected or model_seed in seen[key]:
            raise ValueError("Unknown or duplicate state/model/seed prediction.")
        if any(row[k] != inputs[key][k] for k in ("demo_id", "map_name")):
            raise ValueError("Prediction is assigned to the wrong held-out state.")
        vector = np.asarray(row["prediction"])
        if (vector.shape != (len(categories) + 2,) or not np.isfinite(vector).all()
                or np.any(vector < 0) or np.any(vector > 1)):
            raise ValueError("Invalid predicted count vector.")
        seen[key].add(model_seed)
    if set(seen) != set(inputs) or any(v != expected for v in seen.values()):
        raise ValueError("Incomplete held-out predictions.")


def make_predictor(family, seed=0):
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    if family == "knn5":
        return KNeighborsRegressor(n_neighbors=5, weights="uniform", algorithm="brute", n_jobs=1)
    if family == "ridge":
        return Ridge(alpha=1.0)
    if family == "mlp":
        return MLPRegressor(hidden_layer_sizes=(48, 24), activation="relu", solver="adam",
                            alpha=.001, batch_size=64, learning_rate_init=.001,
                            max_iter=300, n_iter_no_change=301, tol=0,
                            early_stopping=False, random_state=seed)
    raise ValueError("Unknown fixed predictor family.")


def fit_predictions(states, ends, categories, dest):
    from threadpoolctl import threadpool_limits

    folds = make_folds(states)
    predictions, fits = [], []
    (dest / "models").mkdir()
    for fold in folds:
        train = [s for s in states if s["demo_id"] in fold["train_series"]]
        test = [s for s in states if s["demo_id"] in fold["test_series"]]
        y = np.stack([counts(ends[state_id(s)]["players"], categories) for s in train])
        weight = series_weights(train)
        for representation in ("pooled", "individual"):
            x = np.stack([features(s, categories, representation == "individual") for s in train])
            xt = np.stack([features(s, categories, representation == "individual") for s in test])
            specs = [("knn5", 0), ("ridge", 0)] + [("mlp", seed) for seed in SEEDS]
            for family, seed in specs:
                model = make_predictor(family, seed)
                start = time.perf_counter()
                with threadpool_limits(limits=4), warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter("always")
                    if family == "knn5":
                        model.fit(x, y)
                    else:
                        model.fit(x, y, sample_weight=weight)
                    predicted = np.clip(model.predict(xt), 0, 1)
                model_id = f"{family}/{representation}"
                fit = {"test_map": fold["test_map"], "model": model_id, "seed": seed,
                       "train_states": len(train), "feature_dimensions": x.shape[1],
                       "wall_seconds": time.perf_counter() - start,
                       "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in recorded]}
                if family == "mlp":
                    if model.n_iter_ != 300:
                        raise ValueError("MLP did not execute the specified 300-epoch budget.")
                    fit.update(epochs=int(model.n_iter_), final_training_loss=float(model.loss_),
                               parameters=int(sum(a.size for a in model.coefs_ + model.intercepts_)))
                    arrays = {**{f"weight_{i}": a for i, a in enumerate(model.coefs_)},
                              **{f"bias_{i}": a for i, a in enumerate(model.intercepts_)}}
                    forward = xt.copy()
                    for layer, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
                        forward = forward @ w + b
                        if layer < len(model.coefs_) - 1:
                            forward = np.maximum(forward, 0)
                elif family == "ridge":
                    arrays = {"weight": model.coef_, "bias": model.intercept_}
                    forward = xt @ model.coef_.T + model.intercept_
                else:
                    arrays = {"training_x": x, "training_y": y}
                    forward = y[model.kneighbors(xt, return_distance=False)].mean(axis=1)
                np.testing.assert_allclose(predicted, np.clip(forward, 0, 1), rtol=0, atol=1e-12)
                fit["saved_parameter_forward_check"] = "PASS"
                name = f"{fold['test_map']}_{family}_{representation}_{seed}.npz"
                np.savez_compressed(dest / "models" / name, **arrays)
                fit["model_file"] = f"models/{name}"
                fits.append(fit)
                for state, pred in zip(test, predicted):
                    predictions.append({"state_id": state_id(state), "demo_id": state["demo_id"],
                                        "map_name": state["map_name"], "model": model_id,
                                        "seed": seed, "prediction": pred.tolist()})
                print(f"{fold['test_map']} {model_id} seed={seed} fit complete", flush=True)
    return predictions, fits, folds


def decisions_from_predictions(states, ends, queries, categories, predictions, *, masks=None):
    by_state = collections.defaultdict(list)
    for row in queries:
        by_state[state_id(row)].append(row)
    for rows in by_state.values():
        rows.sort(key=lambda r: r["target_index"])
    inputs = {state_id(s): s for s in states}
    predicted = collections.defaultdict(list)
    for row in predictions:
        predicted[row["state_id"]].append(row)
    output = []
    for key, rows in by_state.items():
        state = inputs[key]
        vectors = np.stack([candidate_counts(r, categories) for r in rows])
        truth = counts(ends[key]["players"], categories)
        covered = bool(np.isclose(vectors, truth, atol=1e-12).all(axis=1).any())
        policies = [("frequency/reference", 0, np.array([r["weight"] for r in rows]))]
        policies += [(p["model"], p["seed"], -np.abs(vectors - p["prediction"]).sum(axis=1))
                     for p in predicted[key]]
        for model, seed, scores in policies:
            for mask in (MASKS if masks is None else masks):
                index = choose(scores, rows, mask, masks=masks)
                row = {"state_id": key, "demo_id": state["demo_id"], "map_name": state["map_name"],
                       "round_num": state["round_num"], "side": state["side"], "model": model,
                       "seed": seed, "mask": mask, "selected": index is not None,
                       "truth_in_catalog": covered, "query_id": None, "joint": None,
                       "score": None, "weapon_f1": None, "configuration_exact": None,
                       "private_count_mae": None}
                if index is not None:
                    row.update(query_id=rows[index]["query_id"], joint=rows[index]["joint"],
                               score=float(scores[index]), **quality(vectors[index], truth))
                output.append(row)
    return output


def aggregate_decisions(rows, replicates=10000):
    """Ratios within seed/series, then seeds within series, then equal series."""
    buckets = collections.defaultdict(list)
    lookup = {}
    for row in rows:
        buckets[row["model"], row["mask"], row["demo_id"], row["seed"]].append(row)
        lookup[row["model"], row["mask"], row["state_id"], row["seed"]] = row
    series_seed = []
    metrics = ("coverage", "invalid_among_selected", "weapon_f1_selected",
               "exact_match_all_states", "private_count_mae_selected")
    for (model, mask, series, seed), values in sorted(buckets.items()):
        selected = [r for r in values if r["selected"]]
        record = {"model": model, "mask": mask, "demo_id": series, "seed": seed,
                  "map_name": values[0]["map_name"], "states": len(values), "selected": len(selected),
                  "invalid": sum(not r["joint"] for r in selected),
                  "coverage": len(selected) / len(values),
                  "invalid_among_selected": sum(not r["joint"] for r in selected) / len(selected) if selected else None,
                  "weapon_f1_selected": np.mean([r["weapon_f1"] for r in selected]).item() if selected else None,
                  "exact_match_all_states": sum(bool(r["configuration_exact"]) for r in selected) / len(values),
                  "private_count_mae_selected": np.mean([r["private_count_mae"] for r in selected]).item() if selected else None}
        series_seed.append(record)
    by_series = collections.defaultdict(list)
    for row in series_seed:
        by_series[row["model"], row["mask"], row["demo_id"]].append(row)
    series = []
    for (model, mask, name), seeds in sorted(by_series.items()):
        row = {"model": model, "mask": mask, "demo_id": name, "map_name": seeds[0]["map_name"],
               "seeds": len(seeds)}
        for metric in metrics:
            values = [s[metric] for s in seeds]
            row[metric] = float(np.mean(values)) if all(v is not None for v in values) else None
        series.append(row)
    summaries = []
    groups = collections.defaultdict(list)
    for row in series:
        groups[row["model"], row["mask"]].append(row)
    for (model, mask), values in sorted(groups.items()):
        indices = (stratified_indices([r["map_name"] for r in values], replicates,
                                      np.random.default_rng(20261026)) if replicates else None)
        row = {"model": model, "mask": mask, "series": len(values)}
        for metric in metrics:
            data = [v[metric] for v in values]
            if any(v is None for v in data):
                row[metric] = {"estimate": None, "interval": None}
            else:
                data = np.array(data)
                row[metric] = {"estimate": float(data.mean()),
                               "interval": np.quantile(data[indices].mean(axis=1), [.025, .975]).tolist() if indices is not None else None}
        summaries.append(row)
    # Within each series/seed, pair the same states for approximate-vs-exact masks.
    paired_seed = []
    for (model, mask, series_id, seed), values in sorted(buckets.items()):
        if mask not in ("P", "M", "T"):
            continue
        pairs = [(r, lookup[model, "O", r["state_id"], seed]) for r in values
                 if r["selected"] and lookup[model, "O", r["state_id"], seed]["selected"]]
        paired_seed.append({"model": model, "approximation": mask, "demo_id": series_id,
                            "seed": seed, "map_name": values[0]["map_name"], "paired_states": len(pairs),
                            "changed_fraction": float(np.mean([a["query_id"] != b["query_id"] for a, b in pairs])) if pairs else None,
                            "weapon_f1_change_O_minus_approx": float(np.mean([b["weapon_f1"] - a["weapon_f1"] for a, b in pairs])) if pairs else None,
                            "exact_match_change_O_minus_approx": float(np.mean([int(b["configuration_exact"]) - int(a["configuration_exact"]) for a, b in pairs])) if pairs else None,
                            "score_sacrifice": float(np.mean([a["score"] - b["score"] for a, b in pairs])) if pairs else None})
    paired_groups = collections.defaultdict(list)
    for row in paired_seed:
        paired_groups[row["model"], row["approximation"]].append(row)
    paired = []
    for (model, approximation), values in sorted(paired_groups.items()):
        sgroups = collections.defaultdict(list)
        for row in values:
            sgroups[row["demo_id"]].append(row)
        names = sorted(sgroups)
        indices = (stratified_indices([sgroups[n][0]["map_name"] for n in names], replicates,
                                      np.random.default_rng(20261026)) if replicates else None)
        result = {"model": model, "approximation": approximation, "series": len(names)}
        for metric in ("changed_fraction", "weapon_f1_change_O_minus_approx",
                       "exact_match_change_O_minus_approx", "score_sacrifice"):
            data = []
            for name in names:
                seed_values = [r[metric] for r in sgroups[name]]
                data.append(float(np.mean(seed_values)) if all(v is not None for v in seed_values) else None)
            if any(v is None for v in data):
                result[metric] = {"estimate": None, "interval": None}
            else:
                a = np.array(data)
                result[metric] = {"estimate": float(a.mean()),
                                  "interval": np.quantile(a[indices].mean(axis=1), [.025, .975]).tolist() if indices is not None else None}
        paired.append(result)
    # Complete fixed family/MLP comparisons, not a selection of the winning seed.
    comparisons = [(f"{family}/individual", f"{family}/pooled") for family in ("knn5", "ridge", "mlp")]
    comparisons += [(f"mlp/{rep}", f"{base}/{rep}") for rep in ("pooled", "individual")
                    for base in ("knn5", "ridge")]
    series_lookup = {(r["model"], r["mask"], r["demo_id"]): r for r in series}
    names = sorted({r["demo_id"] for r in series})
    comparisons_output = []
    for a, b in comparisons:
        if not all((a, "O", name) in series_lookup and (b, "O", name) in series_lookup for name in names):
            continue  # toy tests may supply only one model
        values = [series_lookup[a, "O", name] for name in names]
        indices = (stratified_indices([v["map_name"] for v in values], replicates,
                                      np.random.default_rng(20261026)) if replicates else None)
        row = {"model_a": a, "model_b": b, "mask": "O", "series": len(names)}
        for metric in ("weapon_f1_selected", "exact_match_all_states", "private_count_mae_selected"):
            data = np.array([series_lookup[a, "O", name][metric] - series_lookup[b, "O", name][metric]
                             for name in names])
            row[metric + "_a_minus_b"] = {"estimate": float(data.mean()),
                                          "interval": np.quantile(data[indices].mean(axis=1), [.025, .975]).tolist() if indices is not None else None}
        comparisons_output.append(row)
    return {"summaries": summaries, "series_seed": series_seed, "series": series,
            "paired_summaries": paired, "paired_series_seed": paired_seed,
            "O_model_comparisons": comparisons_output}


def validate_selections(root, states, queries, decisions):
    """Rejoin selected queries to starts and recompute P/M/O/N two ways."""
    sys.path.insert(0, str(root / "full_study/scripts"))
    from allocation_model import evaluate
    from validate_all_queries import check
    inputs = {state_id(s): s for s in states}
    lookup = {r["query_id"]: r for r in queries}
    selected = sorted({r["query_id"] for r in decisions if r["selected"]})
    for query_id in selected:
        row = lookup[query_id]
        state = inputs[state_id(row)]
        target = {"weapons": json.loads(row["weapons"]), "private_spec": json.loads(row["private_spec"])}
        direct = evaluate(state["players"], state["side"], target)
        expected = tuple(row[k] for k in ("pooled", "per_type", "joint", "no_gifts"))
        actual = tuple(direct[k] for k in ("pooled", "per_type", "joint", "no_gifts"))
        if actual != expected or check(state, row) != expected:
            raise ValueError(f"Selected-query join or solver mismatch: {query_id}")
    return {"status": "PASS", "distinct_selected_queries_checked_twice": len(selected),
            "scope": "two existing allocation implementations; shared measured inputs, prices, semantics"}


def run_learning(root: Path, dest: Path, *, replay_predictions=None, check_reference=None):
    if dest.exists():
        raise RuntimeError("Choose a new learning output directory.")
    verify(root)
    paper_before = {str(p.relative_to(root)): sha256(p) for p in (root / "paper").rglob("*") if p.is_file()}
    dest.mkdir(parents=True)
    start = time.perf_counter()
    receipt = {"status": "RUNNING", "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    write_json(dest / "run_receipt.json", receipt)
    try:
        base = root / "full_study"
        states = json.loads((base / "data/analysis_states/start_states.json").read_text())
        ends = {state_id(s): s for s in json.loads((base / "data/analysis_states/end_states.json").read_text())}
        categories = json.loads((base / "data/frozen_targets.json").read_text())["categories"]
        queries = pl.read_parquet(base / "artifacts/query_rows.parquet").filter(pl.col("primary")).to_dicts()
        if replay_predictions:
            predictions = pl.read_parquet(replay_predictions).to_dicts()
            fits, folds = [], make_folds(states)
        else:
            predictions, fits, folds = fit_predictions(states, ends, categories, dest)
        validate_predictions(states, categories, predictions)
        pl.DataFrame(predictions).write_parquet(dest / "predictions.parquet", compression="zstd")
        decisions = decisions_from_predictions(states, ends, queries, categories, predictions)
        pl.DataFrame(decisions).write_parquet(dest / "decisions.parquet", compression="zstd")
        result = aggregate_decisions(decisions)
        result.update({"analysis": "post-primary held-out-map equipment-imitation decision audit",
                       "input_states": len(states), "supported_states": len({r['state_id'] for r in decisions}),
                       "primary_queries": len(queries), "prediction_rows": len(predictions),
                       "decision_rows": len(decisions), "catalog_truth_states": len({r['state_id'] for r in decisions if r['truth_in_catalog']}),
                       "seeds": list(SEEDS), "folds": folds, "categories": list(categories),
                       "interpretation": "closed-resource recommendation validity and recorded-configuration imitation; no win, intention, engine or causal labels"})
        validation = validate_selections(root, states, queries, decisions)
        if check_reference:
            from .robustness import compare_values
            compare_values(result, json.loads(check_reference.read_text()))
            validation["saved_semantic_results_match"] = True
        write_json(dest / "results.json", result)
        write_json(dest / "fits.json", fits)
        write_json(dest / "validation.json", validation)
        from .learning_report import write_report, plot_results
        write_report(dest, result, fits)
        plot_results(dest, result)
        verify(root)
        if any(sha256(root / name) != expected for name, expected in paper_before.items()):
            raise RuntimeError("The protected manuscript changed during the learning audit.")
        inputs = ["full_study/data/analysis_states/start_states.json", "full_study/data/analysis_states/end_states.json",
                  "full_study/data/frozen_targets.json", "full_study/artifacts/query_rows.parquet",
                  "src/cs2_armament/learning.py", "src/cs2_armament/learning_report.py",
                  "research/learning_gate_20261026/PLAN.md", "pyproject.toml", "uv.lock"]
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        receipt.update(status="COMPLETE", completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       wall_seconds=time.perf_counter() - start, cpu_only=True,
                       peak_process_rss_bytes=int(rss if sys.platform == "darwin" else rss * 1024),
                       versions={name: importlib.metadata.version(name) for name in
                                 ("numpy", "polars", "scikit-learn", "scipy")},
                       protected_paper_sha256=paper_before,
                       input_and_code_sha256={name: sha256(root / name) for name in inputs},
                       replay_predictions_sha256=sha256(replay_predictions) if replay_predictions else None,
                       output_sha256={str(p.relative_to(dest)): sha256(p) for p in sorted(dest.rglob("*"))
                                      if p.is_file() and p.name != "run_receipt.json"})
        write_json(dest / "run_receipt.json", receipt)
        log_summary = [{"model": r["model"], "mask": r["mask"],
                        "invalid": r["invalid_among_selected"]["estimate"],
                        "weapon_f1": r["weapon_f1_selected"]["estimate"],
                        "coverage": r["coverage"]["estimate"]}
                       for r in result["summaries"] if r["mask"] in ("P", "M", "O")]
        print("LEARNED_AUDIT_SUMMARY " + json.dumps(log_summary), flush=True)
        print(json.dumps({**validation, "status": "COMPLETE", "seconds": receipt["wall_seconds"],
                          "decision_rows": len(decisions)}))
    except Exception as exc:
        receipt.update(status="FAILED", error_type=type(exc).__name__, error=str(exc),
                       wall_seconds=time.perf_counter() - start)
        write_json(dest / "run_receipt.json", receipt)
        raise
