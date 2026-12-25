"""Realized buy type (post-outcome, descriptive) and FFP within each realized type."""
import collections, json, sys
from pathlib import Path
import numpy as np, polars as pl
sys.path.insert(0, str(Path(__file__).parent))
import bundle as B, run_bundle as R
OUT = Path(sys.argv[1])
starts, endmap, libs = R.build_libraries()
rows = []
for s in starts:
    e = endmap[s['demo_id'], s['round_num'], s['side']]
    spent = (sum(p['cash'] for p in s['players']) - sum(p['cash'] for p in e['players'])) / 5
    if s['round_num'] in (1, 13): t = 'pistol'
    elif spent < 1000: t = 'eco'          # save / eco
    elif spent < 3000: t = 'force'        # force or half buy
    else: t = 'full'
    rows.append(dict(demo_id=s['demo_id'], round_num=s['round_num'], side=s['side'], realized=t, spent_pp=spent,
                     start_type=B.round_type(s)))
rt = pl.DataFrame(rows)
share = rt.group_by('realized').len().with_columns(share=pl.col('len') / rt.height).sort('realized')
cross = rt.group_by('start_type', 'realized').len().sort('start_type', 'realized')
df = pl.read_parquet(OUT / 'rows.parquet').drop('round_type').join(rt.select('demo_id', 'round_num', 'side', 'realized'), on=['demo_id', 'round_num', 'side'])
out = {'share': share.to_dicts(), 'cross': cross.to_dicts(), 'ffp': {}}
for name in ['dev/primary/counts', 'dev/full/counts', 'xmap/primary/counts', 'xmap/full/counts']:
    d = df.filter(pl.col('setting') == name)
    out['ffp'][name] = {}
    for b in 'PMT':
        r = R.ffp(d.rename({'realized': 'round_type'}), b, 'round_type')
        out['ffp'][name][b] = r
        print(name, b, {k: (round(100 * v['estimate'], 2), v['raw_failures'], v['raw_accepts'], v['series']) for k, v in r.items()})
    for t in ['pistol', 'eco', 'force', 'full']:
        dd = d.filter(pl.col('realized') == t)
        s = dd.group_by('demo_id').agg((pl.col('O') * pl.col('weight')).sum() / pl.col('weight').sum(), (pl.col('N') * pl.col('weight')).sum() / pl.col('weight').sum())
        out['ffp'][name]['O_N_share_' + t] = [float(s['O'].mean()), float(s['N'].mean())]
        print('  ', t, 'O share %.1f  N share %.1f' % (100 * s['O'].mean(), 100 * s['N'].mean()))
print(share); print(cross)
json.dump(out, open(OUT / 'realized.json', 'w'), indent=2, default=str)
