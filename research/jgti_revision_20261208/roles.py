"""Role/AWP and donor-motive descriptives (reviewer 4)."""
import collections, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import funding_revision as F
starts, ends = F.load_states()
roles = F.role_table(starts, ends)
out = {}
# 1. AWPs carried into a round (saved/held at start): who ends with them?
c = collections.Counter()
for key, s in starts.items():
    e = ends.get(key)
    if not e or not key[0].startswith('ext') or key[0].startswith('extIEM'):
        continue
    endp = {p['steamid']: p for p in e['players']}
    for p in s['players']:
        if p['primary'] == 'awp':
            c['held_awp_starts'] += 1
            main = [sid for sid, (sh, m) in roles[key].items() if m]
            stays = endp.get(p['steamid'], {}).get('primary') == 'awp'
            c['stays_with_holder'] += stays
            if not stays:
                to = [q['steamid'] for q in e['players'] if q['primary'] == 'awp' and q['steamid'] != p['steamid']]
                c['moved'] += bool(to)
                c['moved_to_main_awper'] += bool(to and main and to[0] == main[0])
            c['holder_is_main_awper'] += bool(main and p['steamid'] == main[0])
            c['holder_not_main_and_main_exists'] += bool(main and p['steamid'] != main[0])
            if main and p['steamid'] != main[0]:
                c['nonmain_holder_hands_to_main'] += bool(endp.get(main[0], {}).get('primary') == 'awp')
out['held_awp'] = dict(c)
# 2. funding tasks: requested AWPs
recs = F.records_for('F0R')
a = collections.Counter(); g = collections.Counter(); cash_gap = []
for r in recs:
    t = r['task']; key = (t['demo_id'], t['round_num'], t['side']); rs = roles[key]
    e = ends[key]; endp = {p['steamid']: p for p in e['players']}
    richest = max(range(5), key=lambda i: t['actors'][i]['budget'])
    for u in t['units']:
        rid = r['ids'][u['recipient']]
        if u['family'] == 'awp':
            a['awp_units'] += 1
            a['recipient_main_awper'] += rs[rid][1]
            a['gifted'] += u['payer'] != u['recipient']
            a['recipient_no_armor_at_end'] += endp[rid]['armor'] == 0
            a['recipient_main_and_no_armor'] += rs[rid][1] and endp[rid]['armor'] == 0
        if u['payer'] != u['recipient']:
            g['gifts'] += 1
            d = t['actors'][u['payer']]
            g['donor_is_richest_budget'] += u['payer'] == richest
            g['donor_cash_ge_10000'] += d['cash'] >= 10000
            g['donor_cash_ge_14600'] += d['cash'] >= 14600
            g['gift_to_main_awper_awp'] += u['family'] == 'awp' and rs[rid][1]
            g[t['cohort'] + '_gifts'] += 1
out['awp_requests'] = dict(a); out['gifts'] = dict(g)
dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
(dest / 'roles.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
