"""Fixed CPU payer-edge learners, identical-score decoding and clustered analysis."""
from __future__ import annotations
import collections
import datetime
import hashlib
import json
from pathlib import Path
import platform
import resource
import time
import warnings
import numpy as np
import polars as pl
from .cli import verify
from .funding_labels import mean_defined
from .funding_prediction import edge_features, prepare_plans, decode, agreement
from .robustness import write_json

SEEDS = (20261026, 20261027, 20261028)
MODES = ('request_pooled', 'request_wallets')
METRICS = ('coverage', 'invalid_selected', 'unit_accuracy', 'whole_plan_agreement',
           'gift_precision', 'gift_recall', 'transfer_edge_f1', 'gift_payer_accuracy',
           'replacement_accuracy', 'self_infeasible_accuracy')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def parameter_logits(parameters, x):
    h = x
    for j in range(int(parameters['layers'])):
        h = h @ parameters[f'w{j}'] + parameters[f'b{j}']
        if j < int(parameters['layers']) - 1:
            h = np.maximum(h, 0)
    return h.ravel()


def fit_predictor(tasks, mode, family, seed, categories, output):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from scipy.special import expit
    counts = collections.Counter(t['demo_id'] for t in tasks for _ in t['units'])
    n_edges = sum(len(t['units']) * 5 for t in tasks)
    xs, ys, weights = [], [], []
    for task in tasks:
        x, _ = edge_features(task, categories, mode)
        xs.append(x.reshape(-1, x.shape[-1]))
        ys.extend(int(buyer == u['payer']) for u in task['units'] for buyer in range(5))
        weights.extend([n_edges / (len(counts) * 5 * counts[task['demo_id']])] * (5 * len(task['units'])))
    x, y, weights = np.concatenate(xs), np.array(ys), np.array(weights)
    if family == 'logistic':
        model = LogisticRegression(C=1., l1_ratio=0., solver='lbfgs', max_iter=1000, random_state=0)
    else:
        model = MLPClassifier(hidden_layer_sizes=(32, 16), activation='relu', solver='adam',
            alpha=.001, batch_size=64, learning_rate_init=.001, max_iter=300,
            random_state=seed, early_stopping=False, tol=0., n_iter_no_change=301)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(x, y, sample_weight=weights)
    seconds = time.perf_counter() - start
    assert np.array_equal(model.classes_, [0, 1])
    if family == 'logistic':
        params = {'layers': np.array(1), 'w0': model.coef_.T, 'b0': model.intercept_}
    else:
        params = {'layers': np.array(len(model.coefs_))}
        params.update({f'w{i}': w for i, w in enumerate(model.coefs_)})
        params.update({f'b{i}': b for i, b in enumerate(model.intercepts_)})
    if not np.allclose(expit(parameter_logits(params, x)), model.predict_proba(x)[:, 1], atol=1e-10, rtol=1e-10):
        raise ValueError('Manual parameter-forward computation differs from estimator.')
    np.savez_compressed(output, **params)
    meta = {'family': family, 'features': mode, 'seed': seed, 'training_tasks': len(tasks),
        'training_units': len(y) // 5, 'training_edges': len(y), 'feature_dimensions': x.shape[1],
        'parameters': sum(v.size for k, v in params.items() if k != 'layers'),
        'wall_seconds': seconds, 'iterations': int(np.max(model.n_iter_)),
        'warnings': [{'category': w.category.__name__, 'message': str(w.message)} for w in caught],
        'training_weight_mean': float(weights.mean()), 'manual_parameter_forward_check': 'PASS'}
    if family == 'mlp':
        meta['loss_curve'] = list(map(float, model.loss_curve_))
    print(json.dumps({k: v for k, v in meta.items() if k not in ['warnings', 'loss_curve']}), flush=True)
    return params, meta


def metric_rows(rows):
    n, selected = len(rows), sum(r['selected'] for r in rows)
    units, gifts = sum(r['units'] for r in rows), sum(r['true_gifts'] for r in rows)
    replacements = sum(r['replacement_units'] for r in rows)
    coupled = [r for r in rows if r['self_infeasible']]
    c_units = sum(r['units'] for r in coupled)
    tp, fp, fn = (sum(r[k] for r in rows) for k in ['gift_tp', 'gift_fp', 'gift_fn'])
    etp, efp, efn = (sum(r[k] for r in rows) for k in ['edge_tp', 'edge_fp', 'edge_fn'])
    return {'tasks': n, 'selected_tasks': selected, 'units': units,
        'coverage': selected / n if n else None,
        'invalid_selected': sum(r['selected'] and not r['valid'] for r in rows) / selected if selected else None,
        'unit_accuracy': sum(r['correct_units'] for r in rows) / units if units else None,
        'whole_plan_agreement': sum(r['whole_correct'] for r in rows) / n if n else None,
        'gift_precision': tp / (tp + fp) if tp + fp else None,
        'gift_recall': tp / (tp + fn) if tp + fn else None,
        'transfer_edge_f1': 2 * etp / (2 * etp + efp + efn) if 2 * etp + efp + efn else None,
        'gift_payer_accuracy': sum(r['correct_gift_payers'] for r in rows) / gifts if gifts else None,
        'replacement_accuracy': sum(r['correct_replacements'] for r in rows) / replacements if replacements else None,
        'self_infeasible_accuracy': sum(r['correct_units'] for r in coupled) / c_units if c_units else None}


def bootstrap_stat(values, maps, cohort, draws=10000):
    keep = [i for i, v in enumerate(values) if v is not None]
    if not keep:
        return {'estimate': None, 'interval': None, 'defined_series': 0}
    arr, interval = np.array([values[i] for i in keep]), None
    if cohort == 'original':
        rng = np.random.default_rng(20261026)
        retained_maps = [maps[i] for i in keep]
        ix = []
        for name in sorted(set(retained_maps)):
            indices = np.array([j for j, value in enumerate(retained_maps) if value == name])
            ix.append(rng.choice(indices, size=(draws, len(indices)), replace=True))
        interval = np.quantile(arr[np.concatenate(ix, axis=1)].mean(axis=1), [.025, .975]).tolist()
    return {'estimate': float(arr.mean()), 'interval': interval, 'defined_series': len(arr)}


def aggregate(decisions):
    keys = ('cohort', 'demo_id', 'model', 'seed', 'decoder')
    groups = collections.defaultdict(list)
    for row in decisions:
        groups[tuple(row[k] for k in keys)].append(row)
    series_seed = [dict(zip(keys, key), map_name=rows[0]['map_name'], **metric_rows(rows)) for key, rows in sorted(groups.items())]
    seeds = collections.defaultdict(list)
    for row in series_seed:
        seeds[row['cohort'], row['demo_id'], row['model'], row['decoder']].append(row)
    series = [dict(cohort=k[0], demo_id=k[1], model=k[2], decoder=k[3], map_name=rows[0]['map_name'],
                   **{m: mean_defined(r[m] for r in rows) for m in METRICS}) for k, rows in sorted(seeds.items())]
    grouped = collections.defaultdict(list)
    for row in series:
        grouped[row['cohort'], row['model'], row['decoder']].append(row)
    summaries = [dict(cohort=k[0], model=k[1], decoder=k[2],
        **{m: bootstrap_stat([r[m] for r in rows], [r['map_name'] for r in rows], k[0]) for m in METRICS}) for k, rows in sorted(grouped.items())]
    indexed = {(r['cohort'], r['state_id'], r['model'], r['seed'], r['decoder']): r for r in decisions}
    paired = collections.defaultdict(list)
    for joint in [r for r in decisions if r['decoder'] == 'J']:
        for base in ['U', 'A', 'G']:
            other = indexed[joint['cohort'], joint['state_id'], joint['model'], joint['seed'], base]
            paired[joint['cohort'], joint['demo_id'], joint['model'], joint['seed'], base].append((joint, other))
    paired_seed = []
    for (cohort, demo, model, seed, base), rows in sorted(paired.items()):
        common = [(j, b) for j, b in rows if j['selected'] and b['selected']]
        den, c_den = sum(j['units'] for j, _ in rows), sum(j['units'] for j, _ in common)
        paired_seed.append(dict(cohort=cohort, demo_id=demo, model=model, seed=seed, base=base, map_name=rows[0][0]['map_name'],
            unit_accuracy_change_all=sum(j['correct_units'] - b['correct_units'] for j, b in rows) / den,
            unit_accuracy_change_common=sum(j['correct_units'] - b['correct_units'] for j, b in common) / c_den if c_den else None,
            plan_change_common=sum(j['payers'] != b['payers'] for j, b in common) / len(common) if common else None))
    pg = collections.defaultdict(list)
    for r in paired_seed:
        pg[r['cohort'], r['demo_id'], r['model'], r['base']].append(r)
    pm = ['unit_accuracy_change_all', 'unit_accuracy_change_common', 'plan_change_common']
    paired_series = [dict(cohort=k[0], demo_id=k[1], model=k[2], base=k[3], map_name=rows[0]['map_name'],
                         **{m: mean_defined(r[m] for r in rows) for m in pm}) for k, rows in sorted(pg.items())]
    ps = collections.defaultdict(list)
    for r in paired_series:
        ps[r['cohort'], r['model'], r['base']].append(r)
    paired_summaries = [dict(cohort=k[0], model=k[1], base=k[2],
        **{m: bootstrap_stat([r[m] for r in rows], [r['map_name'] for r in rows], k[0]) for m in pm}) for k, rows in sorted(ps.items())]
    lookup = {(r['cohort'], r['demo_id'], r['model'], r['decoder']): r for r in series}
    contrast_pairs = [(f'mlp/{m}', f'logistic/{m}', 'J', 'J') for m in MODES]
    contrast_pairs += [(f'{f}/request_wallets', f'{f}/request_pooled', 'J', 'J') for f in ['logistic', 'mlp']]
    contrast_pairs += [(f'{f}/{m}', 'heuristic/' + h, 'J', 'H') for f in ['logistic', 'mlp'] for m in MODES
                      for h in ['expensive_first_self_best_fit', 'min_gifts_exact']]
    comparisons = []
    for cohort in ['original', 'iem_rio']:
        demos = sorted({r['demo_id'] for r in series if r['cohort'] == cohort})
        for a, b, da, db in contrast_pairs:
            pairs = [(lookup[cohort, d, a, da], lookup[cohort, d, b, db]) for d in demos]
            comparisons.append(dict(cohort=cohort, A=a, B=b,
                **{m: bootstrap_stat([ra[m] - rb[m] if ra[m] is not None and rb[m] is not None else None for ra, rb in pairs],
                                    [ra['map_name'] for ra, _ in pairs], cohort)
                   for m in ['unit_accuracy', 'whole_plan_agreement', 'transfer_edge_f1']}))
    return dict(summaries=summaries, series=series, series_seed=series_seed,
                paired_summaries=paired_summaries, paired_series=paired_series, model_comparisons=comparisons,
                interval_scope='conditional fitted-fold/map-stratified series bootstrap; no retraining uncertainty; external descriptive')


def evaluate_scores(tasks, scores):
    lookup = {(t['cohort'], t['state_id']): t for t in tasks}
    feasible = {key: prepare_plans(t) for key, t in lookup.items()}
    decisions, ties = [], []
    for row in scores:
        task = lookup[row['cohort'], row['state_id']]
        logits = np.array(row['logits']).reshape(len(task['units']), 5)
        choices, audit = decode(task, logits, feasible[row['cohort'], row['state_id']])
        meta = {k: row[k] for k in ['cohort', 'state_id', 'model', 'seed']}
        ties.append(meta | audit)
        for decoder, payers in choices.items():
            decisions.append(meta | dict(demo_id=task['demo_id'], map_name=task['map_name'], decoder=decoder,
                payers=payers, self_infeasible=task['minimum_gifts'] > 0, **agreement(task, payers)))
    for task in tasks:
        meta = {k: task[k] for k in ['cohort', 'state_id', 'demo_id', 'map_name']}
        for name, value in task['heuristics'].items():
            payers = value['payers']
            decisions.append(meta | dict(model='heuristic/' + name, seed=0, decoder='H', payers=payers,
                self_infeasible=task['minimum_gifts'] > 0, **agreement(task, payers)))
        plans = feasible[task['cohort'], task['state_id']]
        receivers = np.array([u['recipient'] for u in task['units']])
        payers = plans[np.argmax((plans == receivers).sum(axis=1))].astype(int).tolist()
        decisions.append(meta | dict(model='heuristic/min_gifts_exact', seed=0, decoder='H', payers=payers,
            self_infeasible=task['minimum_gifts'] > 0, **agreement(task, payers)))
    return decisions, ties


def run_funding_learning(root: Path, output: Path, replay_scores=None):
    if output.exists():
        raise RuntimeError('Use a new learning directory; preserve earlier runs.')
    output.mkdir(parents=True)
    (output / 'models').mkdir()
    start, started = time.perf_counter(), now()
    verify(root)
    source = root / 'research/payer_gate_20261026/results_v1/tasks.json'
    tasks = [t for t in json.loads(source.read_text()) if t['eligible'] and t['units']]
    src = [t for t in tasks if t['cohort'] == 'original']
    ext = [t for t in tasks if t['cohort'] == 'iem_rio']
    categories = json.loads((root / 'full_study/data/frozen_targets.json').read_text())['categories']
    _, schema = edge_features(tasks[0], categories, MODES[0])
    write_json(output / 'feature_schema.json', dict(names=schema, dimensions=len(schema), identifying_fields=False,
        future_context='equipment and private goals explicitly conditioned; no endpoint cash/payer in features'))
    protected = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in [root / 'paper', root / 'paper_revisions/20261026_v3'] for p in folder.rglob('*')
        if p.is_file() and p.suffix not in ['.log', '.blg', '.aux', '.out']}
    scores, fits, splits = [], [], []
    if replay_scores is None:
        originals = json.loads((root / 'full_study/data/analysis_states/start_states.json').read_text())
        ids = {t['demo_id']: {p['steamid'] for s in originals if s['demo_id'] == t['demo_id'] for p in s['players']} for t in src}
        def fit_and_score(train, test, split):
            local = []
            for mode in MODES:
                for family in ['logistic', 'mlp']:
                    for seed in ([0] if family == 'logistic' else SEEDS):
                        name = f'{split}_{family}_{mode}_{seed}.npz'
                        params, record = fit_predictor(train, mode, family, seed, categories, output / 'models' / name)
                        record.update(split=split, file='models/' + name)
                        fits.append(record)
                        local.append((mode, family, seed, params))
            frozen = now()
            for mode, family, seed, params in local:
                for task in test:
                    x, _ = edge_features(task, categories, mode)
                    scores.append(dict(cohort=task['cohort'], state_id=task['state_id'], model=family + '/' + mode,
                                       seed=seed, logits=parameter_logits(params, x.reshape(-1, x.shape[-1])).tolist()))
            return frozen
        for map_name in sorted({t['map_name'] for t in src}):
            train, test = [t for t in src if t['map_name'] != map_name], [t for t in src if t['map_name'] == map_name]
            if set().union(*(ids[t['demo_id']] for t in train)) & set().union(*(ids[t['demo_id']] for t in test)):
                raise ValueError('Source player overlap across held-out map.')
            splits.append(dict(map=map_name, training_states=[t['state_id'] for t in train],
                               test_states=[t['state_id'] for t in test], player_overlap=0))
            fit_and_score(train, test, map_name)
        frozen = fit_and_score(src, ext, 'all_source')
        write_json(output / 'external_freeze.json', dict(eight_source_only_models_complete_before_external_scoring_utc=frozen,
                                                       external_label_audit_previously_known=True, external_tuning=False))
    else:
        scores = pl.read_parquet(replay_scores).to_dicts()
    expected = len(tasks) * 8
    if len(scores) != expected or len({(r['cohort'], r['state_id'], r['model'], r['seed']) for r in scores}) != expected:
        raise ValueError('Score coverage differs from frozen design.')
    pl.DataFrame(scores).write_parquet(output / 'scores.parquet', compression='zstd')
    decisions, ties = evaluate_scores(tasks, scores)
    pl.DataFrame(decisions).write_parquet(output / 'decisions.parquet', compression='zstd')
    write_json(output / 'fits.json', fits)
    write_json(output / 'splits.json', splits)
    write_json(output / 'tie_audit.json', ties)
    result = aggregate(decisions)
    write_json(output / 'results.json', result)
    verify(root)
    if any(hashlib.sha256((root / p).read_bytes()).hexdigest() != h for p, h in protected.items()):
        raise ValueError('An existing manuscript changed.')
    write_json(output / 'validation.json', dict(status='PASS', source_tasks=len(src), external_tasks=len(ext),
        score_rows=len(scores), decisions=len(decisions), joint_independent_objective_checks=len(ties), DP_disagreements=0,
        fit_count=len(fits), mlp_fits=sum(r['family'] == 'mlp' for r in fits),
        parameters=sorted({r['parameters'] for r in fits}), replayed_scores=replay_scores is not None))
    write_json(output / 'run_receipt.json', dict(status='COMPLETE', started_utc=started, completed_utc=now(),
        wall_seconds=time.perf_counter() - start, peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        platform=platform.platform(), cpu_only=True, input_tasks_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        implementation_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), Path(__file__).with_name('funding_prediction.py'), root / 'research/payer_gate_20261026/LEARNING_PLAN.md']},
        protected_manuscript_sha256=protected))
    print(json.dumps(dict(status='COMPLETE', fits=len(fits), decisions=len(decisions), seconds=time.perf_counter() - start)), flush=True)
    return result
