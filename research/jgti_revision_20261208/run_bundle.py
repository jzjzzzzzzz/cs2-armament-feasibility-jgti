"""E1: full-bundle configuration-transfer feasibility (reviewers 1, 2, 4).

Usage: python run_bundle.py OUTDIR
"""
from __future__ import annotations

import collections
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import bundle as B  # noqa: E402

ROOT = B.ROOT
SETTINGS = [
    # name, library, items, pricing, flash
    ('dev/primary/counts', 'dev', 'primary', 'counts', 'observed'),
    ('dev/full/counts', 'dev', 'full', 'counts', 'observed'),
    ('dev/full/counts/flash2', 'dev', 'full', 'counts', 'upper'),
    ('dev/full/L', 'dev', 'full', 'L', 'observed'),
    ('dev/full/D', 'dev', 'full', 'D', 'observed'),
    ('dev/primary/D', 'dev', 'primary', 'D', 'observed'),
    ('xmap/primary/counts', 'xmap', 'primary', 'counts', 'observed'),
    ('xmap/full/counts', 'xmap', 'full', 'counts', 'observed'),
]


def key_of(target):
    return tuple(sorted((tuple(sorted(t['items'].items())), t['bundle']) for t in target))


def library(donor_states, flash):
    groups = collections.defaultdict(list)
    for players in donor_states:
        target = [B.loadout(p, flash) for p in players]
        groups[key_of(target)].append(target)
    n = len(donor_states)
    return [dict(target=v[0], weight=len(v) / n, count=len(v)) for v in groups.values()]


def build_libraries():
    frozen = json.loads((ROOT / 'full_study/data/frozen_targets.json').read_text())
    starts = json.loads((ROOT / 'full_study/data/analysis_states/start_states.json').read_text())
    ends = json.loads((ROOT / 'full_study/data/analysis_states/end_states.json').read_text())
    endmap = {(e['demo_id'], e['round_num'], e['side']): e for e in ends}
    libs = {}
    for flash in ['observed', 'upper']:
        dev = collections.defaultdict(list)
        for d in frozen['donors']:
            dev[d['side'], d['band']].append(d['complete_observed_players'])
        for k, v in dev.items():
            libs['dev', flash, k] = library(v, flash)
    # leave-map-out library from the 30 source series' own endpoints
    xm = collections.defaultdict(list)
    for s in starts:
        e = endmap[s['demo_id'], s['round_num'], s['side']]
        xm[s['map_name'], s['side'], B.band([p['cash'] for p in s['players']])].append(e['players'])
    maps = sorted({s['map_name'] for s in starts})
    for m in maps:
        for side in ['terrorist', 'counter-terrorist']:
            for bd in ['pistol_or_very_low', 'low', 'medium', 'high']:
                donors = [x for mm in maps if mm != m for x in xm[mm, side, bd]]
                libs['xmap', 'observed', (m, side, bd)] = library(donors, 'observed') if donors else []
    return starts, endmap, libs


def work(args):
    s, setting, lib, validate_ids = args
    name, libname, items, pricing, flash = setting
    rows = []
    for j, t in enumerate(lib):
        r = B.evaluate(s['players'], s['side'], t['target'], pricing, items, flash,
                       validate=(s['demo_id'], s['round_num'], s['side'], j) in validate_ids)
        rows.append(dict(setting=name, demo_id=s['demo_id'], map_name=s['map_name'], round_num=s['round_num'],
                         side=s['side'], band=B.band([p['cash'] for p in s['players']]), round_type=B.round_type(s),
                         target_index=j, weight=t['weight'], **{k: r[k] for k in 'PMTWON'},
                         need_units=r['need_units'], need_value=r['need_value'], private_min=r['private_min']))
    return rows


def ffp(df, b, by=None, draws=10000, seed=20261024):
    d = df.with_columns(acc=pl.col(b) * pl.col('weight'), gap=(pl.col(b) & ~pl.col('O')) * pl.col('weight'))
    keys = ['demo_id'] + ([by] if by else [])
    # sort: polars group_by order is arbitrary, and the seeded bootstrap must see series in a fixed order
    s = d.group_by(keys).agg(pl.col('acc').sum(), pl.col('gap').sum()).filter(pl.col('acc') > 0).sort(keys)
    s = s.with_columns(rate=pl.col('gap') / pl.col('acc'))
    out = {}
    for g, part in (s.group_by(by, maintain_order=True) if by else [(('all',), s)]):
        v = part['rate'].to_numpy()
        rng = np.random.default_rng(seed)
        boots = v[rng.integers(0, len(v), (draws, len(v)))].mean(axis=1) if len(v) > 1 else v
        out[g[0] if isinstance(g, tuple) else g] = dict(estimate=float(v.mean()), interval=np.quantile(boots, [.025, .975]).tolist(),
                                                     series=len(v), raw_accepts=int(df.filter(pl.col(b) if not by else (pl.col(b) & (pl.col(by) == (g[0] if isinstance(g, tuple) else g))))
                                                                                    .height),
                                                     raw_failures=int(df.filter(pl.col(b) & ~pl.col('O') if not by else (pl.col(b) & ~pl.col('O') & (pl.col(by) == (g[0] if isinstance(g, tuple) else g)))).height))
    return out


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    starts, endmap, libs = build_libraries()
    jobs = []
    rng = random.Random(20261208)
    for setting in SETTINGS:
        name, libname, items, pricing, flash = setting
        for s in starts:
            bd = B.band([p['cash'] for p in s['players']])
            key = (s['side'], bd) if libname == 'dev' else (s['map_name'], s['side'], bd)
            lib = libs.get((libname, flash, key), [])
            if not lib:
                continue
            val = {(s['demo_id'], s['round_num'], s['side'], j) for j in range(len(lib)) if rng.random() < .02}
            jobs.append((s, setting, lib, val))
    with mp.Pool(14) as pool:
        rows = [r for chunk in pool.imap_unordered(work, jobs, chunksize=4) for r in chunk]
    df = pl.DataFrame(rows)
    df = df.sort(df.columns)  # imap_unordered returns rows in arbitrary order; fix it for exact reruns
    df.write_parquet(out / 'rows.parquet', compression='zstd')
    # independent MILP check on every capacity-accepted / exact-rejected query (the residual)
    resid = df.filter(pl.col('W') & ~pl.col('O'))
    summary = dict(seconds=None, queries={}, ffp={}, by_band={}, by_round_type={}, by_side={},
                   residual_milp_checked=resid.height)
    for setting in SETTINGS:
        name = setting[0]
        d = df.filter(pl.col('setting') == name)
        summary['queries'][name] = dict(queries=d.height, states=d.select('demo_id', 'round_num', 'side').unique().height,
                                       **{b: int(d[b].sum()) for b in 'PMTWON'})
        summary['ffp'][name] = {b: ffp(d, b)['all'] for b in 'PMTW'}
        summary['by_round_type'][name] = {b: ffp(d, b, 'round_type') for b in 'PMT'}
        summary['by_band'][name] = {b: ffp(d, b, 'band') for b in 'PMT'}
        summary['by_side'][name] = {b: ffp(d, b, 'side') for b in 'PMT'}
    summary['seconds'] = time.perf_counter() - t0
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary['ffp'], indent=1, default=str)[:4000])
    print('seconds', summary['seconds'])


if __name__ == '__main__':
    main(sys.argv[1])
