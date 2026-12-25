"""E1 extras: MILP validation of residuals, attainability shares, spending composition."""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import bundle as B  # noqa: E402
import run_bundle as R  # noqa: E402

OUT = Path(sys.argv[1])
df = pl.read_parquet(OUT / 'rows.parquet')
starts, endmap, libs = R.build_libraries()
smap = {(s['demo_id'], s['round_num'], s['side']): s for s in starts}
setting = {s[0]: s for s in R.SETTINGS}

# 1. independent MILP check on every W-accepted/O-rejected query and every O-accepted/N-rejected sample
checked = collections.Counter()
resid = df.filter(pl.col('W') & ~pl.col('O'))
rng = np.random.default_rng(20261208)
sample = df.filter(pl.col('O')).sample(n=3000, seed=20261208)
for r in pl.concat([resid, sample]).iter_rows(named=True):
    name, libname, items, pricing, flash = setting[r['setting']]
    s = smap[r['demo_id'], r['round_num'], r['side']]
    bd = B.band([p['cash'] for p in s['players']])
    key = (s['side'], bd) if libname == 'dev' else (s['map_name'], s['side'], bd)
    t = libs[libname, flash, key][r['target_index']]
    res = B.evaluate(s['players'], s['side'], t['target'], pricing, items, flash, validate=True)
    assert res['O'] == r['O']
    checked['residual' if not r['O'] else 'accepted_sample'] += 1

# 2. weighted attainability (unconditional) per series, then equal-series mean
def series_mean(expr, d):
    s = d.group_by('demo_id').agg((expr * pl.col('weight')).sum().alias('num'), pl.col('weight').sum().alias('den')).sort('demo_id')
    v = (s['num'] / s['den']).to_numpy()
    rng = np.random.default_rng(20261024)
    b = v[rng.integers(0, len(v), (10000, len(v)))].mean(axis=1)
    return dict(estimate=float(v.mean()), interval=np.quantile(b, [.025, .975]).tolist())

attain = {}
for name in df['setting'].unique().sort():
    d = df.filter(pl.col('setting') == name)
    attain[name] = {'O_share': series_mean(pl.col('O').cast(float), d),
                    'N_share': series_mean(pl.col('N').cast(float), d),
                    'P_gap_unconditional': series_mean((pl.col('P') & ~pl.col('O')).cast(float), d),
                    'T_gap_unconditional': series_mean((pl.col('T') & ~pl.col('O')).cast(float), d)}
    for rt in ['pistol', 'eco', 'force', 'full']:
        dd = d.filter(pl.col('round_type') == rt)
        if dd.height:
            attain[name]['O_share_' + rt] = series_mean(pl.col('O').cast(float), dd)
            attain[name]['N_share_' + rt] = series_mean(pl.col('N').cast(float), dd)

# 3. primary-feasible targets that become infeasible once their own utility/pistols are added
pair = {}
for lib in ['dev', 'xmap']:
    a = df.filter(pl.col('setting') == f'{lib}/primary/counts').select('demo_id', 'round_num', 'side', 'target_index', 'weight', 'round_type', pl.col('O').alias('Op'), pl.col('N').alias('Np'))
    b = df.filter(pl.col('setting') == f'{lib}/full/counts').select('demo_id', 'round_num', 'side', 'target_index', pl.col('O').alias('Of'), pl.col('N').alias('Nf'), pl.col('P').alias('Pf'))
    j = a.join(b, on=['demo_id', 'round_num', 'side', 'target_index'])
    jj = j.filter(pl.col('Op'))
    pair[lib] = dict(lost_when_full=series_mean((~pl.col('Of')).cast(float), jj),
                     by_round_type={rt: series_mean((~pl.col('Of')).cast(float), jj.filter(pl.col('round_type') == rt))
                                    for rt in ['eco', 'force', 'full', 'pistol'] if jj.filter(pl.col('round_type') == rt).height})

# 4. realized spending composition by start round type (start->end inventory, valued at catalogue prices)
def value(players, side, flash='observed'):
    price = B.item_prices(side)
    out = collections.Counter()
    for p in players:
        for k, n in B.player_items(p, flash).items():
            cat = 'primary' if k in B.categories() else 'pistol' if k.startswith('pistol') else 'utility'
            out[cat] += price[k] * n
    return out

comp = collections.defaultdict(lambda: collections.defaultdict(list))
types = collections.Counter()
for s in starts:
    e = endmap[s['demo_id'], s['round_num'], s['side']]
    rt = B.round_type(s)
    types[rt] += 1
    vs, ve = value(s['players'], s['side']), value(e['players'], s['side'])
    priv = sum(B.private_cost(B.private_state(a), (int(b['armor'] > 0), bool(b['helmet']), bool(b['kit'])), 'D')
               for a, b in zip(s['players'], e['players']))
    new = {k: max(0, ve[k] - vs[k]) for k in ['primary', 'pistol', 'utility']}
    new['armor_helmet_kit'] = priv
    spent = sum(p['cash'] for p in s['players']) - sum(p['cash'] for p in e['players'])
    for k, v in new.items():
        comp[rt][k].append(v)
    comp[rt]['actual_cash_spent'].append(spent)
    comp[rt]['team_start_cash'].append(sum(p['cash'] for p in s['players']))
    comp[rt]['utility_per_player'].append(new['utility'] / 5)
composition = {rt: {k: float(np.mean(v)) for k, v in d.items()} | {'starts': types[rt]} for rt, d in comp.items()}

json.dump(dict(milp_checks=checked, attainability=attain, primary_to_full=pair, spending_by_round_type=composition,
               start_round_types=types), open(OUT / 'extras.json', 'w'), indent=2)
print(json.dumps(dict(milp_checks=checked, primary_to_full=pair, composition=composition), indent=1)[:6000])
for k, v in attain.items():
    print(k, {a: round(100 * b['estimate'], 2) for a, b in v.items()})
