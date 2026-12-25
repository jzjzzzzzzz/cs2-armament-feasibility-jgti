"""Summaries for E2 (feature sets / strata) and E3 (training diagnostics)."""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from cs2_armament.structured_learning import bootstrap  # noqa: E402

OUT = Path(sys.argv[1])
SUMS = ['units', 'correct', 'whole', 'edge_tp', 'edge_fp', 'edge_fn', 'cond_nll', 'brier', 'forced_units', 'forced_correct',
        'free_units', 'free_correct', 'equiv_correct', 'awp_units', 'awp_correct', 'gift_units', 'gift_correct']


def metrics(df, keys):
    g = df.group_by(keys + ['demo_id', 'map_name', 'seed']).agg(
        [pl.col(c).sum() for c in SUMS] + [pl.len().alias('tasks'),
         (pl.col('correct') * pl.col('unique')).sum().alias('u_correct'), (pl.col('units') * pl.col('unique')).sum().alias('u_units'),
         (pl.col('correct') * (1 - pl.col('unique'))).sum().alias('m_correct'), (pl.col('units') * (1 - pl.col('unique'))).sum().alias('m_units')])
    g = g.with_columns(acc=pl.col('correct') / pl.col('units'), nll=pl.col('cond_nll') / pl.col('units'),
                       whole_rate=pl.col('whole') / pl.col('tasks'), brier_u=pl.col('brier') / pl.col('units'),
                       f1=2 * pl.col('edge_tp') / (2 * pl.col('edge_tp') + pl.col('edge_fp') + pl.col('edge_fn')),
                       free_acc=pl.col('free_correct') / pl.col('free_units'), forced_acc=pl.col('forced_correct') / pl.col('forced_units'),
                       equiv_acc=pl.col('equiv_correct') / pl.col('units'), awp_acc=pl.col('awp_correct') / pl.col('awp_units'),
                       gift_acc=pl.col('gift_correct') / pl.col('gift_units'),
                       unique_acc=pl.col('u_correct') / pl.col('u_units'), multi_acc=pl.col('m_correct') / pl.col('m_units'))
    m = ['acc', 'nll', 'whole_rate', 'brier_u', 'f1', 'free_acc', 'forced_acc', 'equiv_acc', 'awp_acc', 'gift_acc', 'unique_acc', 'multi_acc']
    return g.group_by(keys + ['demo_id', 'map_name']).agg([pl.col(c).fill_nan(None).mean() for c in m]).sort(keys + ['demo_id']), m


def boot(v, maps, cohort):
    s = bootstrap([np.nan if x is None else x for x in v], maps)
    if cohort != 'original':
        s['interval'] = None
    return s


def summarize(series, keys, m, cohort):
    out = {}
    for k, part in series.group_by(keys):
        out['/'.join(map(str, k))] = {c: boot(part[c].to_list(), part['map_name'].to_list(), cohort) for c in m}
    return out


def contrast(series, keys, a, b, m, cohort):
    A = series.filter(pl.all_horizontal([pl.col(k) == v for k, v in zip(keys, a)])).sort('demo_id')
    B = series.filter(pl.all_horizontal([pl.col(k) == v for k, v in zip(keys, b)])).sort('demo_id')
    assert A['demo_id'].to_list() == B['demo_id'].to_list()
    return {c: boot([None if x is None or y is None else x - y for x, y in zip(A[c].to_list(), B[c].to_list())], A['map_name'].to_list(), cohort) for c in m}


res = {}
e2 = pl.read_parquet(OUT / 'e2_rows.parquet')
for cohort in ['original', 'iem_rio']:
    d = e2.filter(pl.col('cohort') == cohort)
    s, m = metrics(d, ['feature_set', 'objective'])
    res[f'e2_{cohort}'] = summarize(s, ['feature_set', 'objective'], m, cohort)
    k = ['feature_set', 'objective']
    res[f'e2_contrasts_{cohort}'] = {
        'F0: feasible-independent': contrast(s, k, ('F0', 'feasible'), ('F0', 'independent'), m, cohort),
        'F1: feasible-independent': contrast(s, k, ('F1', 'feasible'), ('F1', 'independent'), m, cohort),
        'feasible: F0R-F0 (roles)': contrast(s, k, ('F0R', 'feasible'), ('F0', 'feasible'), m, cohort),
        'independent: F0R-F0 (roles)': contrast(s, k, ('F0R', 'independent'), ('F0', 'independent'), m, cohort),
        'feasible: F1R-F1 (roles)': contrast(s, k, ('F1R', 'feasible'), ('F1', 'feasible'), m, cohort),
        'independent: F1R-F1 (roles)': contrast(s, k, ('F1R', 'independent'), ('F1', 'independent'), m, cohort)}
    # subgroup NLL contrast (reviewer 3): F0 feasible vs independent within strata
    f0 = d.filter(pl.col('feature_set') == 'F0').with_columns(
        tight=(pl.col('slack') < pl.col('slack').quantile(1 / 3)).cast(int), multi=(1 - pl.col('unique')), awp=(pl.col('awp_units') > 0).cast(int))
    strata = {}
    for col in ['self_infeasible', 'has_gift', 'tight', 'awp']:
        for val in [0, 1]:
            part = f0.filter(pl.col(col) == val)
            g = part.group_by('objective', 'demo_id', 'map_name', 'seed').agg(pl.col('cond_nll').sum(), pl.col('units').sum(), pl.col('correct').sum())
            g = g.with_columns(nll=pl.col('cond_nll') / pl.col('units'), acc=pl.col('correct') / pl.col('units')).group_by('objective', 'demo_id', 'map_name').agg(pl.col('nll').mean(), pl.col('acc').mean())
            A = g.filter(pl.col('objective') == 'feasible').sort('demo_id')
            B = g.filter(pl.col('objective') == 'independent').sort('demo_id')
            j = A.join(B, on=['demo_id', 'map_name'], suffix='_i')
            strata[f'{col}={val}'] = dict(tasks=part.filter(pl.col('objective') == 'feasible').height // 3,
                                          nll_I=float(j['nll_i'].mean()), nll_F=float(j['nll'].mean()),
                                          dnll=boot((j['nll'] - j['nll_i']).to_list(), j['map_name'].to_list(), cohort),
                                          dacc=boot((j['acc'] - j['acc_i']).to_list(), j['map_name'].to_list(), cohort))
    res[f'nll_strata_{cohort}'] = strata

e3p = OUT / 'e3_rows.parquet'
if e3p.exists():
    e3 = pl.read_parquet(e3p)
    s, m = metrics(e3, ['mode', 'objective'])
    res['e3'] = summarize(s, ['mode', 'objective'], m, 'original')
    res['e3_contrasts'] = {f'{mode}: feasible-independent': contrast(s, ['mode', 'objective'], (mode, 'feasible'), (mode, 'independent'), m, 'original')
                           for mode in s['mode'].unique().sort()}
    for obj in ['feasible', 'independent']:
        res['e3_contrasts'][f'{obj}: epoch1000-epoch300'] = contrast(s, ['mode', 'objective'], ('epoch1000', obj), ('epoch300', obj), m, 'original')
        res['e3_contrasts'][f'{obj}: early_stop-inner300'] = contrast(s, ['mode', 'objective'], ('early_stop', obj), ('inner_epoch300', obj), m, 'original')
    fits = json.loads((OUT / 'e3_fits.json').read_text())
    res['e3_best_epochs'] = {o: sorted(f['best_epoch'] for f in fits if f['mode'] == 'inner' and f['objective'] == o) for o in ['feasible', 'independent']}
    # mean curves
    curves = {}
    for f in fits:
        if f['mode'] != 'full':
            continue
        for row in f['curve']:
            for k, v in row.items():
                if k != 'epoch':
                    curves.setdefault((f['objective'], k), {}).setdefault(row['epoch'], []).append(v)
    res['e3_curves'] = {f'{o}/{k}': {str(ep): float(np.mean(v)) for ep, v in sorted(d.items())} for (o, k), d in curves.items()}

(OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))


def show(s):
    return 'NA' if s['estimate'] is None else f"{s['estimate']:.4f}" + ('' if not s['interval'] else f" [{s['interval'][0]:.4f},{s['interval'][1]:.4f}]")


for key in ['e2_original', 'e2_iem_rio', 'e3']:
    if key in res:
        print('==', key)
        for k, v in sorted(res[key].items()):
            print(k, ' '.join(f"{c}={show(v[c])}" for c in ['acc', 'nll', 'free_acc', 'forced_acc', 'equiv_acc', 'unique_acc', 'multi_acc', 'awp_acc', 'gift_acc', 'f1']))
for key in ['e2_contrasts_original', 'e2_contrasts_iem_rio', 'e3_contrasts']:
    if key in res:
        print('==', key)
        for k, v in res[key].items():
            print(k, ' '.join(f"{c}={show(v[c])}" for c in ['acc', 'nll', 'free_acc', 'awp_acc', 'gift_acc', 'f1']))
print('== strata')
for k, v in res['nll_strata_original'].items():
    print(k, v['tasks'], round(v['nll_I'], 4), round(v['nll_F'], 4), show(v['dnll']), show(v['dacc']))
if 'e3_best_epochs' in res:
    print(res['e3_best_epochs'])
