"""E2/E3: conditional funding with full-bundle budgets, role features, stratified
evaluation, and training diagnostics (JGTI revision, Dec 2026).

Reuses the frozen tasks, 88 features, exact plan sets, Adam MLP and losses from
src/cs2_armament/structured_learning.py. No prior output is modified.

Usage: python funding_revision.py OUTDIR [e2|e3]
"""
from __future__ import annotations

import collections
import copy
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import logsumexp, softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from cs2_armament import structured_learning as SL  # noqa: E402
from cs2_armament.funding_prediction import edge_features, prepare_plans, decode, agreement  # noqa: E402

SEEDS = SL.SEEDS
PISTOLS = {'deagle', 'elite', 'fiveseven', 'glock', 'tec9', 'hkp2000', 'p250', 'usp_silencer', 'cz75a', 'revolver'}
UTILITY = {'flashbang', 'hegrenade', 'smokegrenade', 'molotov', 'decoy', 'incgrenade', 'taser'}
ROLE_NAMES = ['payer_awp_share', 'recipient_awp_share', 'payer_main_awper', 'recipient_main_awper',
              'unit_awp_x_recipient_main_awper', 'unit_awp_x_payer_main_awper',
              'payer_overflow_risk', 'recipient_overflow_risk']
BUNDLE_NAMES = ['payer_other_utility', 'payer_other_pistol', 'payer_other_rest',
                'recipient_other_utility', 'recipient_other_pistol', 'recipient_other_rest']


# ---------------------------------------------------------------- data
def load_states():
    starts, ends = {}, {}
    for path_s, path_e in [('full_study/data/analysis_states/start_states.json', 'full_study/data/analysis_states/end_states.json'),
                           ('research/external_validation_20261026/results/start_states.json',
                            'research/external_validation_20261026/results/end_states.json')]:
        for s in json.loads((ROOT / path_s).read_text()):
            starts[s['demo_id'], s['round_num'], s['side']] = s
        for e in json.loads((ROOT / path_e).read_text()):
            ends[e['demo_id'], e['round_num'], e['side']] = e
    return starts, ends


def role_table(starts, ends):
    """Prefix-only AWP role: share of earlier rounds in the same series ending with an AWP."""
    history = collections.defaultdict(lambda: collections.Counter())
    rounds = collections.Counter()
    table = {}
    for key in sorted(starts, key=lambda k: (k[0], k[1])):
        demo, rnd, side = key
        s = starts[key]
        team = frozenset(p['steamid'] for p in s['players'])
        stats = {}
        for p in s['players']:
            n = rounds[demo, p['steamid']]
            stats[p['steamid']] = history[demo][p['steamid']] / n if n else 0.0
        top = max(stats, key=lambda k: (stats[k], k))
        main = {sid: int(sid == top and stats[sid] >= .25 and rounds[demo, sid] >= 3) for sid in stats}
        table[key] = {sid: (stats[sid], main[sid]) for sid in stats}
        e = ends.get(key)
        if e:
            for p in e['players']:
                rounds[demo, p['steamid']] += 1
                history[demo][p['steamid']] += int(p.get('primary') == 'awp')
    return table


def roster_ids(start):
    roster = sorted(start['players'], key=lambda p: (p['cash'], p['armor'], p['helmet'], p['kit'], p['primary'] or '', str(p['steamid'])))
    return [p['steamid'] for p in roster]


def other_spend(actor, items):
    out = collections.Counter()
    for inv in actor['other_invoices']:
        name = items.get(inv['definition'], '')
        cat = 'utility' if name in UTILITY else 'pistol' if name in PISTOLS else 'rest'
        out[cat] += inv['price'] * inv['count']
    return out


def build_records(contract, role):
    catalog = json.loads((ROOT / 'data/catalog.json').read_text())
    items = {int(k): v for k, v in catalog['invoice_items'].items()}
    tasks = [t for t in json.loads((ROOT / 'research/payer_gate_20261026/results_v1/tasks.json').read_text()) if t['eligible'] and t['units']]
    obl = {t['state_id']: t for t in json.loads((ROOT / 'research/obligation_sensitivity_20261026/measurement_v2/tasks.json').read_text())}
    categories = json.loads((ROOT / 'full_study/data/frozen_targets.json').read_text())['categories']
    starts, ends = load_states()
    roles = role_table(starts, ends)
    records = []
    for task in tasks:
        task = copy.deepcopy(task)
        key = (task['demo_id'], task['round_num'], task['side'])
        start = starts[key]
        ids = roster_ids(start)
        assert [a['cash'] for a in task['actors']] == sorted(p['cash'] for p in start['players'])
        o = obl[task['state_id']]
        assert o['budgets_B0'] == [a['budget'] for a in task['actors']]
        spend = [other_spend(a, items) for a in sorted(o['actors'], key=lambda a: a['actor_index'])]
        if contract == 'B1':
            for a, b in zip(task['actors'], o['budgets_B1']):
                a['budget'] = b
        x, names = edge_features(task, categories, 'request_wallets')
        extra, extra_names = [], []
        if contract == 'B1':
            ex = np.zeros(x.shape[:2] + (6,))
            for j, u in enumerate(task['units']):
                r = u['recipient']
                for i in range(5):
                    ex[j, i] = [spend[i]['utility'] / 1600, spend[i]['pistol'] / 700, spend[i]['rest'] / 5000,
                                spend[r]['utility'] / 1600, spend[r]['pistol'] / 700, spend[r]['rest'] / 5000]
            extra.append(ex)
            extra_names += BUNDLE_NAMES
        if role:
            ex = np.zeros(x.shape[:2] + (8,))
            rs = roles[key]
            for j, u in enumerate(task['units']):
                r = u['recipient']
                awp = int(u['family'] == 'awp')
                for i in range(5):
                    ps, pm = rs[ids[i]]
                    qs, qm = rs[ids[r]]
                    ex[j, i] = [ps, qs, pm, qm, awp * qm, awp * pm,
                                int(task['actors'][i]['cash'] >= 14600), int(task['actors'][r]['cash'] >= 14600)]
            extra.append(ex)
            extra_names += ROLE_NAMES
        if extra:
            x = np.concatenate([x] + extra, axis=-1)
            names = names + extra_names
        plans = prepare_plans(task)
        truth = np.array([u['payer'] for u in task['units']])
        assert (plans == truth).all(axis=1).any(), 'observed plan outside contract'
        records.append(dict(task=task, x=x, plans=plans, truth=truth, names=names, ids=ids))
    return records


# ---------------------------------------------------------------- training with curves
def eval_loss(params, recs, weights=None):
    """Mean conditional (feasible) and independent NLL per unit, series-balanced."""
    out_f, out_i = collections.defaultdict(list), collections.defaultdict(list)
    for r in recs:
        z = SL.parameter_logits(params, r['x'].reshape(-1, r['x'].shape[-1])).reshape(len(r['truth']), 5)
        p = SL.probabilities(z, r['plans'], r['truth'])
        out_f[r['task']['demo_id']].append((p['conditional_nll'], p['units']))
        out_i[r['task']['demo_id']].append((p['independent_nll'], p['units']))
    f = np.mean([sum(a for a, _ in v) / sum(b for _, b in v) for v in out_f.values()])
    i = np.mean([sum(a for a, _ in v) / sum(b for _, b in v) for v in out_i.values()])
    return float(f), float(i)


def fit_curve(records, objective, seed, epochs, monitor=None, every=10, snapshots=()):
    params = SL.initialize(seed, records[0]['x'].shape[-1])
    keys = [k for k in params if k != 'layers']
    first, second = ({k: np.zeros_like(params[k]) for k in keys} for _ in range(2))
    counts = collections.Counter(r['task']['demo_id'] for r in records for _ in r['truth'])
    n = len(records)
    weights = np.array([n / (len(counts) * counts[r['task']['demo_id']]) for r in records])
    rng = np.random.default_rng(seed + 100000)
    t, losses, curve, saved = 0, [], [], {}
    for epoch in range(epochs):
        order = rng.permutation(n)
        total = 0.
        for lo in range(0, n, SL.BATCH_SIZE):
            ix = order[lo:lo + SL.BATCH_SIZE]
            batch = SL.pack([records[i] for i in ix], weights[ix])
            value, grad = SL.loss_gradient(params, batch, objective)
            total += value * len(ix)
            t += 1
            for key in keys:
                first[key] = .9 * first[key] + .1 * grad[key]
                second[key] = .999 * second[key] + .001 * grad[key] ** 2
                params[key] -= .001 * (first[key] / (1 - .9 ** t)) / (np.sqrt(second[key] / (1 - .999 ** t)) + 1e-8)
        losses.append(total / n)
        if monitor is not None and ((epoch + 1) % every == 0 or epoch == 0):
            row = dict(epoch=epoch + 1, train_running=total / n)
            for name, recs in monitor.items():
                row[name + '_cond_nll'], row[name + '_indep_nll'] = eval_loss(params, recs)
            curve.append(row)
        if epoch + 1 in snapshots:
            saved[epoch + 1] = {k: v.copy() for k, v in params.items()}
    return params, losses, curve, saved


# ---------------------------------------------------------------- scoring
def score(params, recs, meta):
    rows = []
    for r in recs:
        z = SL.parameter_logits(params, r['x'].reshape(-1, r['x'].shape[-1])).reshape(len(r['truth']), 5)
        chosen, _ = decode(r['task'], z, r['plans'])
        pr = SL.probabilities(z, r['plans'], r['truth'])
        J = chosen['J']
        ag = agreement(r['task'], J)
        # unit-level strata
        forced = [bool((r['plans'][:, j] == r['plans'][0, j]).all()) for j in range(len(r['truth']))]
        equiv = []
        for j in range(len(r['truth'])):
            xj = r['x'][j]
            equiv.append(bool(np.allclose(xj[J[j]], xj[r['truth'][j]])))
        task = r['task']
        slack = (sum(a['budget'] for a in task['actors']) - sum(u['price'] for u in task['units'])) / max(1, sum(u['price'] for u in task['units']))
        rows.append(meta | dict(cohort=task['cohort'], state_id=task['state_id'], demo_id=task['demo_id'], map_name=task['map_name'],
                                units=len(J), correct=ag['correct_units'], whole=int(ag['whole_correct']),
                                edge_tp=ag['edge_tp'], edge_fp=ag['edge_fp'], edge_fn=ag['edge_fn'],
                                cond_nll=pr['conditional_nll'], brier=pr['brier_sum'], feasible_mass=pr['feasible_mass'],
                                plans=len(r['plans']), unique=int(len(r['plans']) == 1),
                                forced_units=sum(forced), forced_correct=sum(f and J[j] == r['truth'][j] for j, f in enumerate(forced)),
                                free_units=sum(not f for f in forced),
                                free_correct=sum((not f) and J[j] == r['truth'][j] for j, f in enumerate(forced)),
                                equiv_correct=sum(e for e in equiv),
                                self_infeasible=int(task['minimum_gifts'] > 0),
                                has_gift=int(any(u['payer'] != u['recipient'] for u in task['units'])),
                                awp_units=sum(u['family'] == 'awp' for u in task['units']),
                                awp_correct=sum(u['family'] == 'awp' and J[j] == u['payer'] for j, u in enumerate(task['units'])),
                                gift_units=sum(u['payer'] != u['recipient'] for u in task['units']),
                                gift_correct=sum(u['payer'] != u['recipient'] and J[j] == u['payer'] for j, u in enumerate(task['units'])),
                                slack=slack))
    return rows


def splits(records):
    src = [r for r in records if r['task']['cohort'] == 'original']
    ext = [r for r in records if r['task']['cohort'] == 'iem_rio']
    out = []
    for m in sorted({r['task']['map_name'] for r in src}):
        out.append((m, [r for r in src if r['task']['map_name'] != m], [r for r in src if r['task']['map_name'] == m]))
    out.append(('all_source', src, ext))
    return out


# ---------------------------------------------------------------- E2 jobs
FEATURE_SETS = {'F0': ('B0', False), 'F0R': ('B0', True), 'F1': ('B1', False), 'F1R': ('B1', True)}
_CACHE = {}


def records_for(fs):
    if fs not in _CACHE:
        _CACHE[fs] = build_records(*FEATURE_SETS[fs])
    return _CACHE[fs]


def e2_job(args):
    fs, split, seed, objective = args
    recs = records_for(fs)
    name, train, test = [s for s in splits(recs) if s[0] == split][0]
    t0 = time.perf_counter()
    params, losses, _, _ = fit_curve(train, objective, seed, SL.EPOCHS)
    return score(params, test, dict(feature_set=fs, split=split, seed=seed, objective=objective)), \
        dict(feature_set=fs, split=split, seed=seed, objective=objective, seconds=time.perf_counter() - t0,
             final_running_loss=losses[-1], dims=train[0]['x'].shape[-1])


# ---------------------------------------------------------------- E3 jobs
def e3_job(args):
    split, seed, objective, mode = args
    recs = records_for('F0')
    name, train, test = [s for s in splits(recs) if s[0] == split][0]
    t0 = time.perf_counter()
    if mode == 'full':
        # train on the original training set; monitor held-out test fold (diagnostic only, no selection)
        params, losses, curve, saved = fit_curve(train, objective, seed, 1000, monitor={'test': test, 'train': train},
                                                 every=10, snapshots=(100, 300, 600, 1000))
        rows = []
        for ep, p in saved.items():
            rows += score(p, test, dict(split=split, seed=seed, objective=objective, mode=f'epoch{ep}'))
        return rows, dict(split=split, seed=seed, objective=objective, mode=mode, curve=curve, running=losses,
                          seconds=time.perf_counter() - t0)
    # inner validation: hold out one training series per training map, pick epoch by validation loss
    rng = np.random.default_rng(seed)
    val_demos = set()
    for m in sorted({r['task']['map_name'] for r in train}):
        demos = sorted({r['task']['demo_id'] for r in train if r['task']['map_name'] == m})
        val_demos.add(demos[int(rng.integers(len(demos)))])
    inner = [r for r in train if r['task']['demo_id'] not in val_demos]
    val = [r for r in train if r['task']['demo_id'] in val_demos]
    snaps = tuple(range(10, 1001, 10))
    params, losses, curve, saved = fit_curve(inner, objective, seed, 1000, monitor={'val': val}, every=10, snapshots=snaps)
    key = 'val_cond_nll' if objective == 'feasible' else 'val_indep_nll'
    best = min((c for c in curve if c['epoch'] in saved), key=lambda c: c[key])['epoch']
    rows = score(saved[best], test, dict(split=split, seed=seed, objective=objective, mode='early_stop'))
    rows += score(saved[300], test, dict(split=split, seed=seed, objective=objective, mode='inner_epoch300'))
    return rows, dict(split=split, seed=seed, objective=objective, mode=mode, best_epoch=best, curve=curve,
                      val_demos=sorted(val_demos), seconds=time.perf_counter() - t0)


def main(out, which):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if which == 'e2':
        jobs = [(fs, sp, seed, obj) for fs in FEATURE_SETS for sp in ['de_ancient', 'de_dust2', 'de_inferno', 'de_mirage', 'de_nuke', 'all_source']
                for seed in SEEDS for obj in SL.OBJECTIVES]
        fn = e2_job
    else:
        jobs = [(sp, seed, obj, mode) for sp in ['de_ancient', 'de_dust2', 'de_inferno', 'de_mirage', 'de_nuke']
                for seed in SEEDS for obj in SL.OBJECTIVES for mode in ['full', 'inner']]
        fn = e3_job
    with mp.Pool(14) as pool:
        results = pool.map(fn, jobs, chunksize=1)
    rows = [r for rs, _ in results for r in rs]
    meta = [m for _, m in results]
    pl.DataFrame(rows).write_parquet(out / f'{which}_rows.parquet', compression='zstd')
    (out / f'{which}_fits.json').write_text(json.dumps(meta, default=float))
    print(which, 'fits', len(meta), 'rows', len(rows), 'seconds', time.perf_counter() - t0)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
