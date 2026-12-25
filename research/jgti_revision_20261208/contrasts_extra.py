"""Paired contrasts reported in the revision that sit on top of funding_revision.py outputs.

Usage: python contrasts_extra.py OUTDIR   (OUTDIR holds e2_rows.parquet, e3_rows.parquet)
Writes OUTDIR/rule_contrasts.json  (MLP vs donor rules, all and ambiguous units; Table V)
       OUTDIR/strata_by_mode.json  (gift/AWP NLL strata at early stop, epoch 100, epoch 300)
Rule accuracies per series come from the earlier rule replay
(research/obligation_sensitivity_20261026/replay_v2/results.json; contracts B0 and B1).
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from cs2_armament.structured_learning import bootstrap  # noqa: E402

OUT = Path(sys.argv[1])


def rule_contrasts():
    r = json.loads((ROOT / 'research/obligation_sensitivity_20261026/replay_v2/results.json').read_text())
    ser = {(s['demo_id'], s['model'], s['contract']): s for s in r['series'] if s['cohort'] == 'original'}
    e = pl.read_parquet(OUT / 'e2_rows.parquet').filter(pl.col('cohort') == 'original')
    out = {}
    for fs, contract in [('F1', 'B1'), ('F0', 'B0')]:
        d = e.filter((pl.col('feature_set') == fs) & (pl.col('objective') == 'feasible'))
        g = d.group_by('demo_id', 'map_name', 'seed').agg(pl.col('correct').sum(), pl.col('units').sum(), pl.col('forced_units').sum(),
                                                         pl.col('free_correct').sum(), pl.col('free_units').sum())
        g = g.group_by('demo_id', 'map_name').agg((pl.col('correct') / pl.col('units')).mean().alias('acc'),
                                                   (pl.col('free_correct') / pl.col('free_units')).mean().alias('free'),
                                                   pl.col('units').first(), pl.col('forced_units').first()).sort('demo_id')
        for rule in ['rule/spare', 'rule/rich']:
            ra = np.array([ser[(dm, rule, contract)]['unit_accuracy'] for dm in g['demo_id']])
            units, forced = g['units'].to_numpy(), g['forced_units'].to_numpy()
            rfree = (ra * units - forced) / (units - forced)  # rules are always correct on forced units
            maps = g['map_name'].to_list()
            out[f'{fs} vs {rule}'] = dict(mlp_free=bootstrap(g['free'].to_list(), maps), rule_free=bootstrap(rfree.tolist(), maps),
                                          acc_diff=bootstrap((g['acc'].to_numpy() - ra).tolist(), maps),
                                          free_diff=bootstrap((g['free'].to_numpy() - rfree).tolist(), maps))
        out[fs + '_forced_share'] = float((g['forced_units'] / g['units']).mean())
    (OUT / 'rule_contrasts.json').write_text(json.dumps(out, indent=1))


def strata_by_mode():
    e = pl.read_parquet(OUT / 'e3_rows.parquet').filter(pl.col('mode').is_in(['early_stop', 'epoch100', 'epoch300']))
    out = {}
    for mode in ['early_stop', 'epoch100', 'epoch300']:
        for col in ['has_gift', 'awp_units']:
            for val in [0, 1]:
                p = e.filter(pl.col('mode') == mode).filter((pl.col(col) > 0) == bool(val))
                g = p.group_by('objective', 'demo_id', 'map_name', 'seed').agg((pl.col('cond_nll').sum() / pl.col('units').sum()).alias('n')) \
                    .group_by('objective', 'demo_id', 'map_name').agg(pl.col('n').mean())
                j = g.filter(pl.col('objective') == 'feasible').join(g.filter(pl.col('objective') == 'independent'),
                                                                    on=['demo_id', 'map_name'], suffix='_i').sort('demo_id')
                b = bootstrap((j['n'] - j['n_i']).to_list(), j['map_name'].to_list())
                # (independent NLL, feasible NLL, feasible - independent, 95% interval)
                out[f'{mode} {col}={val}'] = (round(j['n_i'].mean(), 4), round(j['n'].mean(), 4), round(b['estimate'], 4),
                                              [round(x, 4) for x in b['interval']])
    (OUT / 'strata_by_mode.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    rule_contrasts()
    strata_by_mode()
    print('ok')
