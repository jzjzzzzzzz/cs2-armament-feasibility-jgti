"""Full-bundle extension of the closed-resource model (JGTI revision, Dec 2026).

Adds purchasable pistols, grenades and the taser to the primary-weapon model.
All of these items, like primaries, can be dropped to a teammate in CS2, so the
team-level demand is assigned to payers exactly as in Eq. (5) of the paper.
Carry limits are respected by construction (targets are recorded endpoints and
holders are anonymous); per-round purchase limits and buy-menu order are relaxed,
as in the original contract.

No earlier file is modified. Prices come from the pinned patch catalogue.
"""
from __future__ import annotations

import collections
import functools
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T_ONLY = {'ak47', 'sg556', 'galilar', 'mac10', 'sawedoff', 'g3sg1', 'tec9', 'glock', 'molotov'}
CT_ONLY = {'m4a1', 'm4a1_silencer', 'aug', 'famas', 'mp9', 'mag7', 'scar20', 'fiveseven',
           'usp_silencer', 'hkp2000', 'incgrenade'}
DEFAULT_PISTOLS = {'glock', 'usp_silencer', 'hkp2000'}
PISTOL_TIER = {'p250': 'pistol_light', 'elite': 'pistol_light', 'tec9': 'pistol_mid',
               'fiveseven': 'pistol_mid', 'cz75a': 'pistol_mid', 'deagle': 'pistol_heavy',
               'revolver': 'pistol_heavy'}
GRENADE_KEYS = {'flashbangs': 'flash', 'smoke_grenades': 'smoke', 'he_grenades': 'he',
                'fire_grenades': 'fire', 'decoy_grenades': 'decoy'}
UTILITY = ('flash', 'smoke', 'he', 'fire', 'decoy', 'taser')
PISTOLS = ('pistol_light', 'pistol_mid', 'pistol_heavy')


@functools.lru_cache(None)
def raw_prices():
    return json.loads((ROOT / 'data/catalog.json').read_text())['prices']


@functools.lru_cache(None)
def categories():
    return json.loads((ROOT / 'full_study/data/frozen_targets.json').read_text())['categories']


@functools.lru_cache(None)
def family_of():
    return {w: c for c, ws in categories().items() for w in ws}


@functools.lru_cache(None)
def item_prices(side):
    """Cheapest side-permitted member of each family (paper convention)."""
    raw = raw_prices()
    banned = CT_ONLY if side == 'terrorist' else T_ONLY
    out = {c: min(raw[w] for w in ws if w not in banned) for c, ws in categories().items()}
    for tier in PISTOLS:
        out[tier] = min(raw[w] for w, t in PISTOL_TIER.items() if t == tier and w not in banned)
    out.update(flash=raw['flashbang'], smoke=raw['smokegrenade'], he=raw['hegrenade'],
               decoy=raw['decoy'], taser=raw['taser'],
               fire=raw['molotov'] if side == 'terrorist' else raw['incgrenade'])
    return out


def player_items(p, flash_mode='observed'):
    """Counter of transferable item families held by one player."""
    c = collections.Counter()
    if p.get('primary'):
        c[family_of()[p['primary']]] += 1
    sec = p.get('secondary')
    if sec and sec not in DEFAULT_PISTOLS and sec in PISTOL_TIER:
        c[PISTOL_TIER[sec]] += 1
    for key, name in GRENADE_KEYS.items():
        n = int(p['grenades'].get(key, 0) or 0)
        if name == 'flash' and n and flash_mode == 'upper':
            n = 2
        c[name] += n
    if 'taser' in (p.get('inventory') or '').split(','):
        c['taser'] += 1
    return +c


def private_state(p):
    return (int(p['armor']), bool(p['helmet']), bool(p['kit']))


def private_cost(current, target, pricing):
    """Cost of moving one wearer from current (armor, helmet, kit) to target bundle.

    pricing 'L': helmet top-up $350 whenever armor>0 (optimistic lower bound).
    pricing 'D': helmet top-up $350 only at 100 armor, otherwise $1000 (CS2 shop rule).
    pricing 'counts': helmet ignored (paper's primary setting).
    """
    armor, helmet, kit = current
    tb, th, tk = target
    cost = 0
    if pricing != 'counts' and th and not helmet:
        cost += 350 if (armor >= 100 if pricing == 'D' else armor > 0) else 1000
    elif tb and armor == 0:
        cost += 650
    if tk and not kit:
        cost += 400
    return cost


@functools.lru_cache(400000)
def private_options(current, bundles, pricing):
    """All private cost vectors for anonymous assignment of target bundles."""
    out = set()
    for perm in set(itertools.permutations(bundles)):
        out.add(tuple(private_cost(c, t, pricing) for c, t in zip(current, perm)))
    return tuple(sorted(out))


def count_options(stats, spec):
    import sys
    sys.path.insert(0, str(ROOT / 'full_study/scripts'))
    from allocation_model import private_allocations
    return private_allocations(stats, 'armor_kit_counts', spec)


def dfs_allocate(budgets, prices):
    """Exact multiple-knapsack feasibility (items to buyers), memoised DFS."""
    if min(budgets) < 0:
        return None
    if not prices:
        return []
    items = sorted(enumerate(prices), key=lambda z: -z[1])
    if sum(prices) > sum(budgets):
        return None
    remaining, buyers, failed = list(budgets), [None] * len(items), set()

    def visit(k):
        if k == len(items):
            return True
        key = (k, tuple(sorted(remaining)))
        if key in failed:
            return False
        index, price = items[k]
        rest = sum(p for _, p in items[k:])
        if rest > sum(r for r in remaining if r >= items[-1][1]):
            failed.add(key)
            return False
        tried = set()
        for i in sorted(range(len(remaining)), key=lambda j: remaining[j]):
            if remaining[i] < price or remaining[i] in tried:
                continue
            tried.add(remaining[i])
            remaining[i] -= price
            buyers[index] = i
            if visit(k + 1):
                return True
            remaining[i] += price
        failed.add(key)
        return False
    return buyers if visit(0) else None


def milp_allocate(budgets, need, price):
    """Independent exact check with HiGHS integer programming (scipy)."""
    import numpy as np
    from scipy.optimize import milp, LinearConstraint, Bounds
    types = [k for k, n in need.items() if n]
    if not types:
        return min(budgets) >= 0
    if min(budgets) < 0:
        return False
    n = len(budgets)
    nv = n * len(types)
    a_eq = np.zeros((len(types), nv))
    a_ub = np.zeros((n, nv))
    for t, k in enumerate(types):
        for i in range(n):
            a_eq[t, i * len(types) + t] = 1
            a_ub[i, i * len(types) + t] = price[k]
    cons = [LinearConstraint(a_eq, [need[k] for k in types], [need[k] for k in types]),
            LinearConstraint(a_ub, -np.inf, np.array(budgets, dtype=float))]
    res = milp(np.zeros(nv), constraints=cons, integrality=np.ones(nv), bounds=Bounds(0, np.inf))
    return res.status == 0


def capacity_tests(b, need, price):
    """M, T, W tests for one private allocation (paper Eqs. 2-4)."""
    if min(b) < 0:
        return False, False, False
    total = sum(price[k] * n for k, n in need.items())
    if sum(b) < total:
        return False, False, False
    m = all(sum(v // price[k] for v in b) >= n for k, n in need.items() if n)
    req = sorted({price[k] for k, n in need.items() if n})
    t = all(sum(n for k, n in need.items() if price[k] >= th) <= sum(v // th for v in b) for th in req)
    w = all(sum((price[k] // th) * n for k, n in need.items()) <= sum(v // th for v in b) for th in req)
    return m, m and t, m and t and w


def evaluate(players, side, target, pricing='counts', items='full', flash_mode='observed', validate=False):
    """target: list of 5 per-player loadouts {'items': Counter, 'bundle': (body, helmet, kit)}."""
    price = item_prices(side)
    keep = (lambda k: True) if items == 'full' else (lambda k: k in categories())
    held = collections.Counter()
    for p in players:
        held.update({k: v for k, v in player_items(p, flash_mode).items() if keep(k)})
    want = collections.Counter()
    for t in target:
        want.update({k: v for k, v in t['items'].items() if keep(k)})
    need = +(want - held)
    units = [price[k] for k, n in sorted(need.items()) for _ in range(n)]
    current = tuple((min(1, s[0]) if pricing == 'counts' else s[0], s[1], s[2]) for s in map(private_state, players))
    if pricing == 'counts':
        current = tuple((100 if c[0] else 0, False, c[2]) for c in current)
        bundles = tuple(sorted((t['bundle'][0], False, t['bundle'][2]) for t in target))
    else:
        bundles = tuple(sorted(t['bundle'] for t in target))
    if pricing == 'counts':
        spec = (sum(t['bundle'][0] for t in target), sum(int(t['bundle'][2]) for t in target))
        options = count_options(tuple((int(p['armor'] > 0), int(p['helmet']), int(p['kit'])) for p in players), spec)
    else:
        options = private_options(current, bundles, pricing)
    cash = [p['cash'] for p in players]
    res = dict(P=False, M=False, T=False, W=False, O=False, N=False, need_units=len(units),
               need_value=sum(units), private_min=min(sum(a) for a in options))
    res['P'] = any(sum(cash) >= sum(a) + sum(units) for a in options)
    for a in options:
        b = [c - x for c, x in zip(cash, a)]
        if min(b) < 0:
            continue
        m, t, w = capacity_tests(b, need, price)
        res['M'] |= m
        res['T'] |= t
        res['W'] |= w
        if w and not res['O'] and dfs_allocate(b, units) is not None:
            res['O'] = True
        if res['O'] and res['M'] and res['T'] and res['W']:
            break
    res['N'] = no_gift(players, side, target, pricing, keep, flash_mode)
    if validate:
        ind = any(milp_allocate([c - x for c, x in zip(cash, a)], need, price) for a in options)
        assert ind == res['O'], ('MILP disagreement', need, cash, options)
    assert not res['O'] or res['W']
    assert not res['W'] or res['T']
    assert not res['T'] or res['M']
    assert not res['M'] or res['P']
    assert not res['N'] or res['O'], 'no-gift outside joint'
    return res


def no_gift(players, side, target, pricing, keep, flash_mode):
    """Each player self-funds one anonymous loadout; initial items stay with holders."""
    price = item_prices(side)
    held = [collections.Counter({k: v for k, v in player_items(p, flash_mode).items() if keep(k)}) for p in players]
    loads = [collections.Counter({k: v for k, v in t['items'].items() if keep(k)}) for t in target]
    cur = [private_state(p) for p in players]
    if pricing == 'counts':
        cur = [(100 if c[0] else 0, False, c[2]) for c in cur]
    cost = [[sum(price[k] * n for k, n in (loads[j] - held[i]).items())
             + private_cost(cur[i], (target[j]['bundle'][0], False if pricing == 'counts' else target[j]['bundle'][1], target[j]['bundle'][2]), pricing)
             for j in range(5)] for i in range(5)]
    ok = [[cost[i][j] <= players[i]['cash'] for j in range(5)] for i in range(5)]
    # bipartite perfect matching (5x5)
    match = [-1] * 5

    def aug(i, seen):
        for j in range(5):
            if ok[i][j] and not seen[j]:
                seen[j] = True
                if match[j] < 0 or aug(match[j], seen):
                    match[j] = i
                    return True
        return False
    return all(aug(i, [False] * 5) for i in range(5))


def loadout(p, flash_mode='observed'):
    return dict(items=player_items(p, flash_mode), bundle=(int(p['armor'] > 0), bool(p['helmet']), bool(p['kit'])))


def band(cash):
    mean = sum(cash) / len(cash)
    return 'pistol_or_very_low' if mean < 1000 else 'low' if mean < 2000 else 'medium' if mean < 4000 else 'high'


def round_type(state):
    """Economy round type from information available at the start of the buy phase."""
    r = state['round_num']
    if r in (1, 13):
        return 'pistol'
    b = band([p['cash'] for p in state['players']])
    return {'pistol_or_very_low': 'eco', 'low': 'eco', 'medium': 'force', 'high': 'full'}[b]
