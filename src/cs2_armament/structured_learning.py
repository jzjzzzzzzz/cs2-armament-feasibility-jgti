"""Paired supervised payer learners with independent or exact feasible-set loss.

Established log-linear/CRF likelihoods; no new allocation or learning algorithm.
NumPy float64 only. Existing task/features and exact inference are unchanged.
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
import polars as pl
from scipy.special import logsumexp, softmax

from .cli import verify
from .funding_learning import metric_rows, parameter_logits
from .funding_prediction import edge_features, prepare_plans, decode, agreement
from .robustness import write_json

SEEDS = (20261029, 20261030, 20261031)
OBJECTIVES = ('independent', 'feasible')
EPOCHS = 300
BATCH_SIZE = 32
L2 = .001


def independent_plans(task):
    """Exhaustive Cartesian check, without the production iter_plans generator."""
    prices = np.array([u['price'] for u in task['units']])
    budgets = np.array([a['budget'] for a in task['actors']])
    choices = np.array(list(itertools.product(range(5), repeat=len(prices))), dtype=np.int8)
    spend = np.stack([(choices == i) @ prices for i in range(5)], axis=1)
    return choices[(spend <= budgets).all(axis=1)]


def subset_log_partition(budgets, prices, logits):
    """Independent buyer/subset log-sum-exp recurrence, not plan enumeration."""
    n = len(prices)
    costs = [sum(prices[u] for u in range(n) if mask >> u & 1) for mask in range(1 << n)]
    values = np.full(1 << n, -np.inf)
    values[0] = 0.
    for buyer, budget in enumerate(budgets):
        scores = [sum(float(logits[u, buyer]) for u in range(n) if mask >> u & 1)
                  for mask in range(1 << n)]
        updated = np.full_like(values, -np.inf)
        for used, old in enumerate(values):
            if np.isneginf(old):
                continue
            free = ((1 << n) - 1) ^ used
            subset = free
            while True:
                if costs[subset] <= budget:
                    key = used | subset
                    updated[key] = np.logaddexp(updated[key], old + scores[subset])
                if subset == 0:
                    break
                subset = (subset - 1) & free
        values = updated
    return float(values[-1])


def initialize(seed, dimensions=88):
    rng = np.random.default_rng(seed)
    params = {'layers': np.array(3)}
    for j, (a, b) in enumerate(zip((dimensions, 32, 16), (32, 16, 1))):
        scale = np.sqrt(6 / (a + b))
        params[f'w{j}'] = rng.uniform(-scale, scale, (a, b))
        params[f'b{j}'] = np.zeros(b)
    return params


def pack(records, weights=None):
    """Pack variable-length tasks without truncating any feasible assignment."""
    xs, truth, lengths, plan_edges, groups = [], [], [], [], []
    offset = 0
    for i, record in enumerate(records):
        x, plans, actual = record['x'], record['plans'], record['truth']
        m = x.shape[0]
        xs.append(x.reshape(-1, x.shape[-1]))
        truth.extend(offset + np.arange(m) * 5 + actual)
        lengths.append(m)
        edges = np.full((len(plans), 5), -1, dtype=np.int64)
        edges[:, :m] = offset + np.arange(m)[None, :] * 5 + plans
        plan_edges.append(edges)
        groups.extend([i] * len(plans))
        offset += m * 5
    plans = np.concatenate(plan_edges)
    plans[plans < 0] = offset  # sentinel has constant zero score
    lengths = np.array(lengths)
    return dict(x=np.concatenate(xs), truth=np.array(truth), lengths=lengths,
                unit_task=np.repeat(np.arange(len(records)), lengths),
                plan_edges=plans, plan_task=np.array(groups),
                plan_start=np.r_[0, np.cumsum([len(r['plans']) for r in records])[:-1]],
                weights=np.ones(len(records)) if weights is None else np.array(weights),
                tasks=len(records))


def score_loss_gradient(logits, batch, objective):
    """Exact scalar loss and derivative with respect to every edge logit."""
    if objective not in OBJECTIVES:
        raise ValueError(objective)
    z = np.asarray(logits).ravel()
    weights = batch['weights'] / batch['tasks']
    uw = weights[batch['unit_task']]
    truth = batch['truth']
    if objective == 'independent':
        zz = z.reshape(-1, 5)
        nll = logsumexp(zz, axis=1) - z[truth]
        value = np.dot(nll, uw)
        gradient = (softmax(zz, axis=1) * uw[:, None]).ravel()
    else:
        padded = np.r_[z, 0.]
        totals = padded[batch['plan_edges']].sum(axis=1)
        starts, groups = batch['plan_start'], batch['plan_task']
        maximum = np.maximum.reduceat(totals, starts)
        exps = np.exp(totals - maximum[groups])
        sums = np.add.reduceat(exps, starts)
        partitions = maximum + np.log(sums)
        actual = np.add.reduceat(z[truth], np.r_[0, np.cumsum(batch['lengths'])[:-1]])
        value = np.dot(partitions - actual, weights)
        probability = exps / sums[groups]
        edge_weights = np.repeat(probability * weights[groups], 5)
        gradient = np.bincount(batch['plan_edges'].ravel(), weights=edge_weights,
                               minlength=len(z) + 1)[:-1]
    gradient[truth] -= uw
    return float(value), gradient


def loss_gradient(params, batch, objective, l2=L2):
    x = batch['x']
    h1 = np.maximum(x @ params['w0'] + params['b0'], 0)
    h2 = np.maximum(h1 @ params['w1'] + params['b1'], 0)
    scores = h2 @ params['w2'] + params['b2']
    loss, d = score_loss_gradient(scores, batch, objective)
    d = d[:, None]
    grads = {'w2': h2.T @ d, 'b2': d.sum(axis=0)}
    dh2 = (d @ params['w2'].T) * (h2 > 0)
    grads.update(w1=h1.T @ dh2, b1=dh2.sum(axis=0))
    dh1 = (dh2 @ params['w1'].T) * (h1 > 0)
    grads.update(w0=x.T @ dh1, b0=dh1.sum(axis=0))
    for j in range(3):
        key = f'w{j}'
        loss += .5 * l2 * float((params[key] ** 2).sum())
        grads[key] += l2 * params[key]
    return loss, grads


def fit(records, objective, seed, deadline):
    params = initialize(seed, records[0]['x'].shape[-1])
    initial = {k: v.copy() for k, v in params.items()}
    keys = [k for k in params if k != 'layers']
    first, second = ({k: np.zeros_like(params[k]) for k in keys} for _ in range(2))
    counts = collections.Counter(r['task']['demo_id'] for r in records for _ in r['truth'])
    n = len(records)
    weights = np.array([n / (len(counts) * counts[r['task']['demo_id']]) for r in records])
    batches = []
    # Pack once for each deterministic epoch's grouping? No: keep only one epoch
    # in memory. RNG independent of initialization and identical for both losses.
    rng = np.random.default_rng(seed + 100000)
    t, losses = 0, []
    start = time.perf_counter()
    for epoch in range(EPOCHS):
        if time.monotonic() > deadline:
            raise TimeoutError('Frozen 30-minute run limit reached; outputs preserved.')
        order = rng.permutation(n)
        total = 0.
        for lo in range(0, n, BATCH_SIZE):
            ix = order[lo:lo + BATCH_SIZE]
            batch = pack([records[i] for i in ix], weights[ix])
            value, grad = loss_gradient(params, batch, objective)
            if not np.isfinite(value) or not all(np.isfinite(g).all() for g in grad.values()):
                raise ValueError('Nonfinite training loss/gradient.')
            total += value * len(ix)
            t += 1
            for key in keys:
                first[key] = .9 * first[key] + .1 * grad[key]
                second[key] = .999 * second[key] + .001 * grad[key] ** 2
                m = first[key] / (1 - .9 ** t)
                v = second[key] / (1 - .999 ** t)
                params[key] -= .001 * m / (np.sqrt(v) + 1e-8)
        losses.append(total / n)
    init_hash = hashlib.sha256(b''.join(initial[k].tobytes() for k in sorted(keys))).hexdigest()
    return params, dict(objective=objective, seed=seed, tasks=n,
        parameters=sum(params[k].size for k in keys), initialization_sha256=init_hash,
        epochs=EPOCHS, updates=t, running_training_loss=losses,
        seconds=time.perf_counter() - start, warnings=[], converged_by_test=False,
        stopping='fixed epochs, no validation selection')


def probabilities(logits, plans, truth):
    totals = logits[np.arange(len(truth))[None, :], plans].sum(axis=1)
    logzf = float(logsumexp(totals))
    logzi = float(logsumexp(logits, axis=1).sum())
    actual = float(logits[np.arange(len(truth)), truth].sum())
    prob = np.exp(totals - logzf)
    marginals = np.stack([np.bincount(plans[:, u], weights=prob, minlength=5)
                          for u in range(len(truth))])
    target = np.eye(5)[truth]
    return dict(conditional_nll=logzf - actual, independent_nll=logzi - actual,
                feasible_mass=float(np.exp(min(0., logzf - logzi))),
                brier_sum=float(((marginals - target) ** 2).sum()),
                log_partition=logzf, units=len(truth))


def bootstrap(values, maps):
    arr = np.array(values, dtype=float)
    keep = np.isfinite(arr)
    arr, maps = arr[keep], np.array(maps)[keep]
    if not len(arr):
        return dict(estimate=None, interval=None, defined_series=0)
    rng = np.random.default_rng(20261029)
    ix = np.concatenate([rng.choice(np.where(maps == name)[0], size=(10000, int((maps == name).sum())))
                         for name in sorted(set(maps))], axis=1)
    return dict(estimate=float(arr.mean()), interval=np.quantile(arr[ix].mean(axis=1), [.025, .975]).tolist(),
                defined_series=len(arr))


def summarize(decisions, prob_rows):
    grouped = collections.defaultdict(list)
    for r in decisions:
        grouped[r['cohort'], r['demo_id'], r['model'], r['seed'], r['decoder']].append(r)
    series_seed = [dict(zip(('cohort', 'demo_id', 'model', 'seed', 'decoder'), key),
                        map_name=rr[0]['map_name'], **metric_rows(rr)) for key, rr in sorted(grouped.items())]
    pg = collections.defaultdict(list)
    for r in prob_rows:
        pg[r['cohort'], r['demo_id'], r['model'], r['seed']].append(r)
    for r in series_seed:
        rr = pg[r['cohort'], r['demo_id'], r['model'], r['seed']]
        n = sum(a['units'] for a in rr)
        r.update(conditional_nll=sum(a['conditional_nll'] for a in rr) / n,
                 independent_nll=sum(a['independent_nll'] for a in rr) / n,
                 brier=sum(a['brier_sum'] for a in rr) / n,
                 feasible_mass=sum(a['units'] * a['feasible_mass'] for a in rr) / n)
    metrics = ('unit_accuracy', 'whole_plan_agreement', 'transfer_edge_f1', 'coverage', 'invalid_selected',
               'conditional_nll', 'independent_nll', 'brier', 'feasible_mass')
    sg = collections.defaultdict(list)
    for r in series_seed:
        sg[r['cohort'], r['demo_id'], r['model'], r['decoder']].append(r)
    series = []
    for key, rows in sorted(sg.items()):
        row = dict(zip(('cohort', 'demo_id', 'model', 'decoder'), key), map_name=rows[0]['map_name'])
        for m in metrics:
            vv = [r[m] for r in rows if r[m] is not None]
            row[m] = float(np.mean(vv)) if vv else None
        series.append(row)
    summaries = []
    for cohort in ['original', 'iem_rio']:
        for model in OBJECTIVES:
            for decoder in ['U', 'A', 'G', 'J']:
                rr = [r for r in series if (r['cohort'], r['model'], r['decoder']) == (cohort, model, decoder)]
                row = dict(cohort=cohort, model=model, decoder=decoder)
                for m in metrics:
                    v = [r[m] if r[m] is not None else float('nan') for r in rr]
                    stat = bootstrap(v, [r['map_name'] for r in rr])
                    if cohort != 'original':
                        stat['interval'] = None
                    row[m] = stat
                summaries.append(row)
    comparisons = []
    lookup = {(r['cohort'], r['demo_id'], r['model'], r['decoder']): r for r in series}
    for cohort in ['original', 'iem_rio']:
        for decoder in ['U', 'A', 'G', 'J']:
            demos = sorted({r['demo_id'] for r in series if r['cohort'] == cohort})
            pairs = [(lookup[cohort, d, 'feasible', decoder], lookup[cohort, d, 'independent', decoder]) for d in demos]
            row = dict(cohort=cohort, decoder=decoder, A='feasible', B='independent')
            for m in metrics:
                v = [a[m] - b[m] if a[m] is not None and b[m] is not None else float('nan') for a, b in pairs]
                stat = bootstrap(v, [a['map_name'] for a, _ in pairs])
                if cohort != 'original':
                    stat['interval'] = None
                row[m] = stat
            comparisons.append(row)
    return dict(summaries=summaries, comparisons=comparisons, series=series, series_seed=series_seed,
        scope='Seeds averaged within series; equal series means; pointwise conditional fixed-fit intervals; external descriptive.')


def run(root: Path, output: Path):
    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory; preserve prior experiments.')
    output.mkdir(parents=True)
    (output / 'models').mkdir()
    start, deadline = time.perf_counter(), time.monotonic() + 1800
    protected = json.loads((root / 'research/structured_learning_20261026/prior_files_sha256.json').read_text())
    changed = [p for p, h in protected.items() if hashlib.sha256((root / p).read_bytes()).hexdigest() != h]
    if changed:
        raise ValueError('Prior files changed: ' + repr(changed))
    verify(root)
    path = root / 'research/payer_gate_20261026/results_v1/tasks.json'
    tasks = [t for t in json.loads(path.read_text()) if t['eligible'] and t['units']]
    categories = json.loads((root / 'full_study/data/frozen_targets.json').read_text())['categories']
    records = []
    rng = np.random.default_rng(20261029)
    for task in tasks:
        x, names = edge_features(task, categories, 'request_wallets')
        plans = prepare_plans(task)
        independent = independent_plans(task)
        if not np.array_equal(plans, independent):
            raise ValueError('Independent Cartesian plan set disagreement.')
        truth = np.array([u['payer'] for u in task['units']])
        if not (plans == truth).all(axis=1).any():
            raise ValueError('Observed payer plan is outside B0 feasible set.')
        z = rng.normal(size=(len(truth), 5))
        p = probabilities(z, plans, truth)
        check = subset_log_partition([a['budget'] for a in task['actors']], [u['price'] for u in task['units']], z)
        if not np.isclose(p['log_partition'], check, atol=1e-10, rtol=1e-10):
            raise ValueError('Independent subset-DP partition disagreement.')
        records.append(dict(task=task, x=x, plans=plans, truth=truth))
    write_json(output / 'preflight.json', dict(status='PASS', tasks=len(records),
        exact_cartesian_sets=len(records), independent_subset_partitions=len(records), features=names,
        dimensions=len(names), empirical_labels_not_solver_generated=True))
    src = [r for r in records if r['task']['cohort'] == 'original']
    ext = [r for r in records if r['task']['cohort'] == 'iem_rio']
    starts = json.loads((root / 'full_study/data/analysis_states/start_states.json').read_text())
    ids = {r['task']['demo_id']: {p['steamid'] for s in starts if s['demo_id'] == r['task']['demo_id'] for p in s['players']} for r in src}
    scores, fits, splits = [], [], []
    for split in sorted({r['task']['map_name'] for r in src}) + ['all_source']:
        train = src if split == 'all_source' else [r for r in src if r['task']['map_name'] != split]
        test = ext if split == 'all_source' else [r for r in src if r['task']['map_name'] == split]
        if split != 'all_source' and set().union(*(ids[r['task']['demo_id']] for r in train)) & set().union(*(ids[r['task']['demo_id']] for r in test)):
            raise ValueError('Source player overlap.')
        splits.append(dict(split=split, train=[r['task']['state_id'] for r in train],
                           test=[r['task']['state_id'] for r in test], source_player_overlap=0 if split != 'all_source' else None))
        for seed in SEEDS:
            init_hashes = []
            for objective in OBJECTIVES:
                params, record = fit(train, objective, seed, deadline)
                name = f'{split}_{objective}_{seed}.npz'
                np.savez_compressed(output / 'models' / name, **params)
                record.update(split=split, file='models/' + name)
                fits.append(record)
                init_hashes.append(record['initialization_sha256'])
                for r in test:
                    z = parameter_logits(params, r['x'].reshape(-1, r['x'].shape[-1]))
                    scores.append(dict(cohort=r['task']['cohort'], state_id=r['task']['state_id'],
                        demo_id=r['task']['demo_id'], map_name=r['task']['map_name'], model=objective,
                        seed=seed, logits=z.tolist()))
                write_json(output / 'fits.json', fits)
                print(json.dumps(dict(split=split, seed=seed, objective=objective,
                    seconds=record['seconds'], fits=len(fits))), flush=True)
            if len(set(init_hashes)) != 1:
                raise ValueError('Paired initialization mismatch.')
    pl.DataFrame(scores).write_parquet(output / 'scores.parquet', compression='zstd')
    write_json(output / 'splits.json', splits)
    indexed = {(r['task']['cohort'], r['task']['state_id']): r for r in records}
    decisions, prob_rows, ties = [], [], []
    for row in scores:
        r = indexed[row['cohort'], row['state_id']]
        z = np.array(row['logits']).reshape(len(r['truth']), 5)
        chosen, tie = decode(r['task'], z, r['plans'])
        meta = {k: row[k] for k in ['cohort', 'state_id', 'demo_id', 'map_name', 'model', 'seed']}
        prob_rows.append(meta | probabilities(z, r['plans'], r['truth']))
        ties.append(meta | tie)
        for decoder, payers in chosen.items():
            decisions.append(meta | dict(decoder=decoder, payers=payers,
                self_infeasible=r['task']['minimum_gifts'] > 0, **agreement(r['task'], payers)))
    pl.DataFrame(decisions).write_parquet(output / 'decisions.parquet', compression='zstd')
    pl.DataFrame(prob_rows).write_parquet(output / 'probabilities.parquet', compression='zstd')
    write_json(output / 'ties.json', ties)
    result = summarize(decisions, prob_rows)
    write_json(output / 'results.json', result)
    changed = [p for p, h in protected.items() if hashlib.sha256((root / p).read_bytes()).hexdigest() != h]
    if changed:
        raise ValueError('Prior files changed during experiment: ' + repr(changed))
    verify(root)
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(output / 'run_receipt.json', dict(status='COMPLETE', cpu_only=True,
        source_tasks=len(src), external_tasks=len(ext), fits=len(fits), score_rows=len(scores),
        decision_rows=len(decisions), independent_maximum_objective_checks=len(ties),
        seconds=time.perf_counter() - start, peak_rss_bytes=usage if sys.platform == 'darwin' else usage * 1024,
        platform=platform.platform(), prior_files_preserved=len(protected),
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        plan_sha256=hashlib.sha256((root / 'research/structured_learning_20261026/ANALYSIS_PLAN.md').read_bytes()).hexdigest()))
    print(json.dumps(dict(status='COMPLETE', fits=len(fits), seconds=time.perf_counter() - start)), flush=True)
    return result
