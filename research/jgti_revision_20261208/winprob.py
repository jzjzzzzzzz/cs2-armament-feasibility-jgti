"""E4: does wallet-aware attainability add to a pre-buy round win-probability model?

Rows: one per (round, team) with both teams' start states measured (30 source series).
Target: team wins the round (metadata). All features are known at buy-phase start.
Information settings (reviewer 2):
  pooled      : own and opponent pooled cash + held equipment, score, side, round
  wallet_own  : pooled + own exact-allocation attainability (opponent pooled only)
  wallet_both : pooled + both teams' attainability (post-match analysis setting)
Evaluation: map-held-out folds (no shared players), log loss / Brier, series-balanced,
paired map-stratified series bootstrap (10,000, seed 20261208).
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import bundle as B  # noqa: E402

ROOT = B.ROOT
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
starts = json.loads((ROOT / 'full_study/data/analysis_states/start_states.json').read_text())
by = {(s['demo_id'], s['round_num'], s['side']): s for s in starts}
meta = {}
for s in starts:
    if s['demo_id'] not in meta:
        meta[s['demo_id']] = json.loads((ROOT / f"full_study/data/metadata/{s['demo_id']}.analysis.json").read_text())
SIDE = {'t': 'terrorist', 'ct': 'counter-terrorist'}


def held_value(s):
    price = B.item_prices(s['side'])
    v = 0
    for p in s['players']:
        v += sum(price[k] * n for k, n in B.player_items(p).items())
        v += 650 * (p['armor'] > 0) + 350 * p['helmet'] + 400 * p['kit']
    return v


def attain(s):
    """Max number k of rifles fundable after every player buys armor+helmet (exact vs pooled vs per-type)."""
    side = s['side']
    rifle = B.item_prices(side)['service']
    cash = [p['cash'] for p in s['players']]
    priv = [0 if p['helmet'] and p['armor'] >= 100 else (350 if p['armor'] >= 100 else 1000) for p in s['players']]
    b = [c - a for c, a in zip(cash, priv)]
    held = sum(1 for p in s['players'] if p['primary'] and B.family_of()[p['primary']] in ('service', 'budget', 'awp'))
    armor_ok = min(b) >= 0
    k_pool = max(0, min(5, held + max(0, (sum(cash) - sum(priv)) // rifle))) if sum(b) >= 0 else held
    bb = [max(0, x) for x in b]  # players who cannot afford armor buy nothing
    k_exact = held
    for k in range(1, 6 - held):
        if B.dfs_allocate(bb, [rifle] * k) is None:
            break
        k_exact = held + k
    self_fund = held + sum(1 for x, p in zip(bb, s['players']) if x >= rifle and not p['primary'])
    self_fund = min(5, self_fund)
    full5 = int(k_exact == 5 and armor_ok)
    return dict(k_pool=k_pool, k_exact=k_exact, k_self=self_fund, full5=full5,
                gift_needed=k_exact - self_fund, shortfall=k_pool - k_exact,
                cash_cv=float(np.std(cash) / (np.mean(cash) + 1)))


rows = []
for demo, m in meta.items():
    score = {'t': 0, 'ct': 0}
    for r in sorted(m['rounds'], key=lambda r: r['round_num']):
        rn = r['round_num']
        if rn == 13:  # MR12 side swap: scores follow teams; express as own/opp below
            score = {'t': score['ct'], 'ct': score['t']}
        ss = {k: by.get((demo, rn, v)) for k, v in SIDE.items()}
        if all(ss.values()) and r['winner'] in ('t', 'ct'):
            f = {k: dict(cash=sum(p['cash'] for p in s['players']), held=held_value(s), **attain(s)) for k, s in ss.items()}
            for own, opp in [('t', 'ct'), ('ct', 't')]:
                row = dict(demo_id=demo, map_name=ss[own]['map_name'], round_num=rn, side=own,
                           win=int(r['winner'] == own), is_ct=int(own == 'ct'),
                           pistol=int(rn in (1, 13)), score_diff=score[own] - score[opp])
                for who, k in [('own', own), ('opp', opp)]:
                    for name, v in f[k].items():
                        row[f'{who}_{name}'] = v
                rows.append(row)
        if r['winner'] in score:
            score[r['winner']] += 1
df = pl.DataFrame(rows)
df.write_parquet(OUT / 'winprob_rows.parquet')

BASE = ['is_ct', 'pistol', 'score_diff', 'own_cash', 'opp_cash', 'own_held', 'opp_held']
OWN = ['own_k_exact', 'own_k_self', 'own_full5', 'own_gift_needed', 'own_shortfall', 'own_k_pool', 'own_cash_cv']
OPP = [c.replace('own_', 'opp_') for c in OWN]
SETS = {'pooled': BASE, 'pooled_plus_kpool': BASE + ['own_k_pool', 'opp_k_pool'],
        'wallet_own': BASE + OWN + ['opp_k_pool'], 'wallet_both': BASE + OWN + OPP}


def fit_predict(train, test, cols):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(train.select(cols).to_numpy())
    m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(train.select(cols).to_numpy()), train['win'].to_numpy())
    return m.predict_proba(sc.transform(test.select(cols).to_numpy()))[:, 1]


preds = []
for mp in sorted(df['map_name'].unique()):
    tr, te = df.filter(pl.col('map_name') != mp), df.filter(pl.col('map_name') == mp)
    out = te.select('demo_id', 'map_name', 'round_num', 'side', 'win')
    for name, cols in SETS.items():
        p = np.clip(fit_predict(tr, te, cols), 1e-6, 1 - 1e-6)
        out = out.with_columns(pl.Series(name, p))
    preds.append(out)
pr = pl.concat(preds)
pr.write_parquet(OUT / 'winprob_predictions.parquet')


def series_metric(name):
    y, p = pr['win'].to_numpy(), pr[name].to_numpy()
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    br = (p - y) ** 2
    d = pr.select('demo_id', 'map_name').with_columns(ll=ll, br=br).group_by('demo_id', 'map_name').agg(pl.col('ll').mean(), pl.col('br').mean()).sort('demo_id')
    return d


def boot(values, maps, seed=20261208):
    values, maps = np.array(values), np.array(maps)
    rng = np.random.default_rng(seed)
    ix = np.concatenate([rng.choice(np.where(maps == m)[0], (10000, (maps == m).sum())) for m in sorted(set(maps))], axis=1)
    return dict(estimate=float(values.mean()), interval=np.quantile(values[ix].mean(1), [.025, .975]).tolist())


res = {'rows': df.height, 'rounds': df.height // 2, 'series': df['demo_id'].n_unique(), 'models': {}, 'contrasts': {}}
base = series_metric('pooled')
for name in SETS:
    s = series_metric(name)
    res['models'][name] = dict(log_loss=boot(s['ll'], s['map_name']), brier=boot(s['br'], s['map_name']))
    if name != 'pooled':
        res['contrasts'][name + '_minus_pooled'] = dict(log_loss=boot(s['ll'] - base['ll'], s['map_name']),
                                                        brier=boot(s['br'] - base['br'], s['map_name']))
# contrasts against the pooled-plus-rifle-count model (reported in the paper)
kp = series_metric('pooled_plus_kpool')
res['contrasts_vs_kpool'] = {}
for name in ['wallet_own', 'wallet_both']:
    s = series_metric(name)
    r = {}
    for key, col in [('ll', 'll'), ('br', 'br')]:
        b = boot(s[col] - kp[col], s['map_name'])
        r[key] = [round(b['estimate'], 4), [round(v, 4) for v in b['interval']]]
    res['contrasts_vs_kpool'][name + '_minus_kpool'] = r
# descriptive: how often is pooled rifle count wrong, and win rate by shortfall
res['shortfall_share'] = float((df['own_shortfall'] > 0).mean())
res['gift_needed_share'] = float((df['own_gift_needed'] > 0).mean())
res['winrate_by_full5'] = df.group_by('own_full5').agg(pl.col('win').mean(), pl.len()).sort('own_full5').to_dicts()
res['winrate_pool_full_but_not_exact'] = df.filter((pl.col('own_k_pool') == 5) & (pl.col('own_k_exact') < 5)).select(pl.col('win').mean(), pl.len()).to_dicts()
(OUT / 'winprob.json').write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=1))
