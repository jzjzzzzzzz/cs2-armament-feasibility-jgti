"""Factual same-round payer/recipient labels, not inferred purchase intentions."""
from __future__ import annotations

import collections
import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import polars as pl

from .cli import verify
from .private_prices import direct_private_cost
from .robustness import write_json

P = 'm_pBuyServices.m_vecSellbackPurchaseEntries'
I = 'm_pWeaponServices.m_hMyWeapons'
M = 'm_pInGameMoneyServices.'
FIELDS = ('m_unDefIdx', 'm_nCost', 'm_nPrevArmor', 'm_bPrevHelmet', 'm_hItem')
INVALID = {None, 0, 16777215, 4294967295}


def mean_defined(values):
    available = [v for v in values if v is not None]
    return sum(available) / len(available) if available else None


def sid(value):
    return str(value)


def iter_plans(budgets, prices):
    """All labeled payer assignments, including equal-budget actors separately."""
    if any(b < 0 for b in budgets):
        return
    order = sorted(range(len(prices)), key=lambda j: (-prices[j], j))
    remaining, assignment = list(budgets), [-1] * len(prices)
    def visit(k):
        if k == len(order):
            yield tuple(assignment)
            return
        j = order[k]
        for buyer in range(len(budgets)):
            if remaining[buyer] >= prices[j]:
                remaining[buyer] -= prices[j]
                assignment[j] = buyer
                yield from visit(k + 1)
                remaining[buyer] += prices[j]
    yield from visit(0)


def plan_valid(budgets, prices, plan):
    if plan is None or len(plan) != len(prices) or any(b < 0 for b in budgets):
        return False
    used = [0] * len(budgets)
    for price, buyer in zip(prices, plan):
        if not isinstance(buyer, int) or not 0 <= buyer < len(budgets):
            return False
        used[buyer] += price
    return all(c <= b for c, b in zip(used, budgets))


def heuristic_plans(budgets, prices, recipients):
    independent = []
    for p, receiver in zip(prices, recipients):
        if budgets[receiver] >= p:
            independent.append(receiver)
        else:
            affordable = [i for i, b in enumerate(budgets) if b >= p]
            if not affordable:
                independent = None
                break
            independent.append(max(affordable, key=lambda i: (budgets[i], -i)))
    def sequential(reserve_self):
        remaining = list(budgets)
        result = [-1] * len(prices)
        order = sorted(range(len(prices)), key=lambda j: (-prices[j], j))
        if reserve_self:
            for j in order:
                r = recipients[j]
                if remaining[r] >= prices[j]:
                    result[j] = r
                    remaining[r] -= prices[j]
        for j in order:
            if result[j] >= 0:
                continue
            p, r = prices[j], recipients[j]
            if remaining[r] >= p:
                buyer = r
            else:
                options = [i for i, b in enumerate(remaining) if b >= p]
                if not options:
                    return None
                buyer = min(options, key=lambda i: (remaining[i] - p, i))
            remaining[buyer] -= p
            result[j] = buyer
        return result
    return {'self_only': list(recipients), 'independent_self_else_richest': independent,
            'expensive_first_self_best_fit': sequential(False),
            'reserve_self_then_best_fit': sequential(True)}


def raw_registry(frame):
    """Reconstruct ownership from decoded arrays without boundary-definition JSON."""
    ownership = collections.defaultdict(dict)
    debit_supported = set()
    snapshots = {}
    previous = {}
    matched_updates = 0
    for row in frame.sort('steamid', 'round_num', 'tick').iter_rows(named=True):
        actor, rn, tick = sid(row['steamid']), int(row['round_num']), int(row['tick'])
        count = int(row[P] or 0)
        slots = [tuple(row[f'{P}.{j}.{f}'] for f in FIELDS) for j in range(count)]
        current = collections.Counter(slots)
        old = previous.get((rn, actor))
        if old is not None:
            # Set multiplicity matters for simultaneous duplicate registrations.
            added, removed = current - old[0], old[0] - current
            cost = sum(t[1] * n for t, n in added.items() if t[1] is not None)
            all_prices_known = all(t[1] is not None for t in added)
            if added and not removed and all_prices_known and row[M + 'm_iAccount'] - old[1] == -cost and row[M + 'm_iTotalCashSpent'] - old[2] == cost:
                matched_updates += 1
                debit_supported.update((rn, int(t[4]), actor, int(t[0]), int(t[1]))
                                       for t in added if t[4] not in INVALID)
        previous[rn, actor] = current, row[M + 'm_iAccount'], row[M + 'm_iTotalCashSpent']
        for definition, cost, _, _, handle in slots:
            if handle not in INVALID and definition is not None and cost is not None:
                key, value = (rn, int(handle)), (actor, int(definition), int(cost))
                ownership[key][value] = min(tick, ownership[key].get(value, tick))
        inventory = tuple(row[f'{I}.{j}'] for j in range(int(row[I] or 0)))
        key = rn, tick, actor
        if key in snapshots:
            raise ValueError('Duplicate raw player snapshot.')
        snapshots[key] = inventory
    return ownership, debit_supported, snapshots, matched_updates


def aggregate_tasks(tasks):
    out = []
    for (cohort, demo), rows in itertools.groupby(sorted(tasks, key=lambda t: (t['cohort'], t['demo_id'])), key=lambda t: (t['cohort'], t['demo_id'])):
        rows = list(rows)
        usable = [t for t in rows if t['eligible'] and t['units']]
        summary = {'cohort': cohort, 'demo_id': demo, 'map_name': rows[0]['map_name'],
                   'states': len(rows), 'eligible_states': sum(t['eligible'] for t in rows),
                   'nonempty_tasks': len(usable), 'units': sum(len(t['units']) for t in usable),
                   'gift_units': sum(sum(u['payer'] != u['recipient'] for u in t['units']) for t in usable),
                   'multiunit_tasks': sum(len(t['units']) > 1 for t in usable),
                   'multiple_units_same_buyer_tasks': sum(max(collections.Counter(u['payer'] for u in t['units']).values()) > 1 for t in usable),
                   'self_infeasible_tasks': sum(not t['heuristics']['self_only']['resource_valid'] for t in usable),
                   'multiple_feasible_plan_tasks': sum(t['feasible_plan_count'] > 1 for t in usable),
                   'heuristics': {}}
        for name in ['self_only', 'independent_self_else_richest', 'expensive_first_self_best_fit', 'reserve_self_then_best_fit']:
            h = [t['heuristics'][name] for t in usable]
            selected = sum(r['selected'] for r in h)
            correct_units = sum(r['correct_units'] for r in h)
            unit_den = sum(r['units'] for r in h if r['selected'])
            tp, fp, fn = (sum(r[k] for r in h) for k in ('gift_tp', 'gift_fp', 'gift_fn'))
            summary['heuristics'][name] = {'selected_tasks': selected,
                'coverage': selected / len(h) if h else None,
                'invalid_selected_tasks': sum(r['selected'] and not r['resource_valid'] for r in h),
                'invalid_among_selected': sum(r['selected'] and not r['resource_valid'] for r in h) / selected if selected else None,
                'whole_plan_agreement': sum(r['whole_plan_correct'] for r in h) / len(h) if h else None,
                'unit_accuracy_all_requests': correct_units / summary['units'] if summary['units'] else None,
                'unit_accuracy_selected': correct_units / unit_den if unit_den else None,
                'gift_tp': tp, 'gift_fp': fp, 'gift_fn': fn,
                'gift_precision': tp / (tp + fp) if tp + fp else None,
                'gift_recall': tp / (tp + fn) if tp + fn else None}
        out.append(summary)
    return out


def run_funding_audit(root: Path, output: Path):
    if output.exists():
        raise RuntimeError('Use a new payer-audit output directory.')
    started, wall = datetime.datetime.now(datetime.timezone.utc), time.perf_counter()
    output.mkdir(parents=True)
    verify(root)
    os.environ['CS2_STUDY_ROOT'] = str(root / 'full_study')
    sys.path.insert(0, str(root / 'full_study/scripts'))
    from audit_recorded_rules import source_defaults, prices
    items, _, _ = source_defaults()
    expected = prices()
    categories = json.loads((root / 'full_study/data/frozen_targets.json').read_text())['categories']
    primary = {w for members in categories.values() for w in members}
    inputs = {}
    def read(path):
        inputs[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    protected = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for folder in [root / 'paper', root / 'paper_revisions/20261026_v3']
                 for p in folder.rglob('*') if p.is_file() and p.suffix not in ['.log', '.blg', '.aux', '.out']}
    cohorts = [('original', root / 'full_study/data/analysis_states', root / 'full_study/data/effective_manifest.json', root / 'full_study/data/purchase_registry'),
               ('iem_rio', root / 'research/external_validation_20261026/results', root / 'research/external_validation_20261026/frozen_manifest.json', root / 'research/payer_gate_20261026/inputs/iem_registry')]
    tasks, links, issues, checks = [], [], [], []
    endpoints = collections.Counter()
    for cohort, states_dir, manifest_path, registry in cohorts:
        starts = read(states_dir / 'start_states.json')
        ends = {(s['demo_id'], s['round_num'], s['side']): s for s in read(states_dir / 'end_states.json')}
        maps = {d['id']: d['map_name'] for d in read(manifest_path)['demos']}
        for demo in sorted(maps):
            base = registry / demo
            boundaries = read(base / 'boundary_item_definitions.json')
            derived = collections.defaultdict(list)
            for b in boundaries:
                if items.get(b['definition']) in primary and b['purchase_round'] == b['round_num']:
                    derived[b['round_num'], b['tick'], sid(b['holder'])].append(b)
            debits = read(base / 'matched_wallet_debits.json')
            derived_paid = {(r['round_num'], int(t[4]), sid(r['steamid']), int(t[0]), int(t[1]))
                            for r in debits for t in r['new_entries'] if t[4] not in INVALID}
            path = base / 'registration_states.parquet'
            inputs[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
            ownership, raw_paid, snapshots, raw_updates = raw_registry(pl.read_parquet(path))
            if raw_paid != derived_paid or raw_updates != len(debits):
                raise ValueError(f'Debit reconstruction differs for {demo}.')
            demo_checks = collections.Counter()
            for start in [s for s in starts if s['demo_id'] == demo]:
                key = demo, start['round_num'], start['side']
                end = ends.get(key)
                state_id = f'{demo}/{start["round_num"]}/{start["side"]}'
                errors, units = [], []
                if end is None:
                    issues.append({'cohort': cohort, 'state_id': state_id, 'reason': 'missing_endpoint'})
                    continue
                roster = sorted(start['players'], key=lambda p: (p['cash'], p['armor'], p['helmet'], p['kit'], p['primary'] or '', sid(p['steamid'])))
                by_id = {sid(p['steamid']): i for i, p in enumerate(roster)}
                end_by_id = {sid(p['steamid']): p for p in end['players']}
                if len(by_id) != 5 or set(by_id) != set(end_by_id):
                    raise ValueError('Endpoint/start rosters differ.')
                actors = []
                for actor in roster:
                    finish = end_by_id[sid(actor['steamid'])]
                    goal = [int(finish['armor'] > 0), int(finish['helmet']), int(finish['kit'])]
                    cost = direct_private_cost((actor['armor'], actor['helmet'], actor['kit']), goal)
                    actors.append({k: actor[k] for k in ['cash', 'armor', 'helmet', 'kit', 'primary']} |
                                  {'private_goal': goal, 'private_cost': cost, 'budget': actor['cash'] - cost})
                all_holders = collections.defaultdict(list)
                for actor in roster:
                    raw_inventory = snapshots.get((start['round_num'], end['tick'], sid(actor['steamid'])))
                    if raw_inventory is None:
                        errors.append({'reason': 'missing_exact_raw_endpoint', 'recipient': by_id[sid(actor['steamid'])]})
                    else:
                        for handle in raw_inventory:
                            all_holders[handle].append(sid(actor['steamid']))
                for actor in roster:
                    aid = sid(actor['steamid'])
                    receiver = by_id[aid]
                    finish = end_by_id[aid]
                    point = start['round_num'], end['tick'], aid
                    rows = derived.get(point, [])
                    raw_candidates = []
                    for handle in snapshots.get(point, ()):
                        candidates = ownership.get((start['round_num'], handle), {})
                        primary_facts = [fact for fact, first_tick in candidates.items()
                                         if items.get(fact[1]) in primary and first_tick <= end['tick']]
                        if primary_facts:
                            if len(primary_facts) != 1 or len(all_holders[handle]) != 1:
                                errors.append({'reason': 'ambiguous_raw_owner_or_holder', 'recipient': receiver, 'handle': handle})
                            else:
                                buyer, definition, cost = primary_facts[0]
                                raw_candidates.append((int(handle), buyer, definition, cost))
                    derived_candidates = sorted({(int(r['handle']), sid(r['buyer']), int(r['definition']), int(r['cost'])) for r in rows})
                    if sorted(raw_candidates) != derived_candidates:
                        errors.append({'reason': 'raw_derived_link_disagreement', 'recipient': receiver})
                    if not derived_candidates:
                        endpoints['no_primary' if finish['primary'] is None else 'no_same_round_registered_primary'] += 1
                        continue
                    if len(derived_candidates) != 1:
                        errors.append({'reason': 'multiple_new_primaries_for_holder', 'recipient': receiver})
                        continue
                    handle, buyer, definition, cost = derived_candidates[0]
                    weapon = items[definition]
                    invoice = start['round_num'], handle, buyer, definition, cost
                    reason = ('payer_not_same_team' if buyer not in by_id else
                              'endpoint_identity_mismatch' if weapon != finish['primary'] else
                              'price_mismatch' if cost != expected.get(weapon) else
                              'missing_debit_support' if invoice not in derived_paid or invoice not in raw_paid else None)
                    if reason:
                        errors.append({'reason': reason, 'recipient': receiver, 'handle': handle})
                        continue
                    payer = by_id[buyer]
                    endpoints['verified_new_primary'] += 1
                    demo_checks['verified_units'] += 1
                    units.append({'weapon': weapon, 'family': next(k for k, ws in categories.items() if weapon in ws),
                                  'price': cost, 'recipient': receiver, 'payer': payer,
                                  'recipient_started_with_primary': actor['primary'] is not None})
                    links.append({'cohort': cohort, 'state_id': state_id, 'end_tick': end['tick'],
                                  'handle': handle, 'definition': definition, 'cost': cost,
                                  'recipient_index': receiver, 'payer_index': payer,
                                  'raw_and_derived_link_agree': True, 'exact_debit_supported': True})
                budgets = [p['budget'] for p in actors]
                prices_for_task = [u['price'] for u in units]
                recipients = [u['recipient'] for u in units]
                actual = [u['payer'] for u in units]
                if not plan_valid(budgets, prices_for_task, actual):
                    errors.append({'reason': 'actual_plan_budget_violation', 'budgets': budgets,
                                   'prices': prices_for_task, 'payer_labels': actual})
                if errors:
                    issues.extend({'cohort': cohort, 'state_id': state_id, **e} for e in errors)
                feasible_count = 0
                minimum_gifts = None
                heuristic_results = {}
                if not errors:
                    for plan in iter_plans(budgets, prices_for_task):
                        feasible_count += 1
                        gifts = sum(a != r for a, r in zip(plan, recipients))
                        minimum_gifts = gifts if minimum_gifts is None else min(gifts, minimum_gifts)
                    if feasible_count == 0:
                        raise ValueError('Validated factual plan is missing from enumerated set.')
                    for name, predicted in heuristic_plans(budgets, prices_for_task, recipients).items():
                        pgifts = [False] * len(units) if predicted is None else [b != r for b, r in zip(predicted, recipients)]
                        truth = [b != r for b, r in zip(actual, recipients)]
                        heuristic_results[name] = {'selected': predicted is not None,
                            'payers': predicted, 'resource_valid': plan_valid(budgets, prices_for_task, predicted),
                            'correct_units': 0 if predicted is None else sum(a == b for a, b in zip(predicted, actual)),
                            'whole_plan_correct': predicted == actual, 'units': len(units),
                            'gift_tp': sum(a and b for a, b in zip(pgifts, truth)),
                            'gift_fp': sum(a and not b for a, b in zip(pgifts, truth)),
                            'gift_fn': sum(not a and b for a, b in zip(pgifts, truth))}
                tasks.append({'cohort': cohort, 'state_id': state_id, 'demo_id': demo, 'round_num': start['round_num'],
                              'side': start['side'], 'map_name': maps[demo], 'eligible': not errors,
                              'actors': actors, 'units': units, 'feasible_plan_count': feasible_count,
                              'minimum_gifts': minimum_gifts, 'actual_gifts': sum(p != r for p, r in zip(actual, recipients)),
                              'affordable_buyers_per_unit': [sum(b >= p for b in budgets) for p in prices_for_task],
                              'heuristics': heuristic_results})
            checks.append({'cohort': cohort, 'demo_id': demo, 'derived_debit_updates': len(debits),
                           'raw_debit_updates': raw_updates, 'debit_sets_equal': True, **demo_checks})
            print(json.dumps({'cohort': cohort, 'demo': demo, **demo_checks}), flush=True)
    series = aggregate_tasks(tasks)
    summaries = {}
    for cohort in ['original', 'iem_rio']:
        rows = [t for t in tasks if t['cohort'] == cohort]
        usable = [t for t in rows if t['eligible'] and t['units']]
        units = [u for t in usable for u in t['units']]
        ss = [s for s in series if s['cohort'] == cohort]
        summaries[cohort] = {'states': len(rows), 'eligible_states': sum(t['eligible'] for t in rows),
            'issue_states': len({r['state_id'] for r in issues if r['cohort'] == cohort}),
            'nonempty_tasks': len(usable), 'units': len(units),
            'gift_units': sum(u['payer'] != u['recipient'] for u in units),
            'gift_containing_tasks': sum(t['actual_gifts'] > 0 for t in usable),
            'multiunit_tasks': sum(len(t['units']) > 1 for t in usable),
            'multiple_units_same_buyer_tasks': sum(max(collections.Counter(u['payer'] for u in t['units']).values()) > 1 for t in usable),
            'self_funding_infeasible_tasks': sum(t['minimum_gifts'] > 0 for t in usable),
            'multiple_feasible_plan_tasks': sum(t['feasible_plan_count'] > 1 for t in usable),
            'recipient_already_armed_units': sum(u['recipient_started_with_primary'] for u in units),
            'unit_count_distribution': dict(sorted(collections.Counter(len(t['units']) for t in usable).items())),
            'individually_affordable_buyer_counts': dict(sorted(collections.Counter(n for t in usable for n in t['affordable_buyers_per_unit']).items())),
            'heuristics': {}}
        for name in ['self_only', 'independent_self_else_richest', 'expensive_first_self_best_fit', 'reserve_self_then_best_fit']:
            summaries[cohort]['heuristics'][name] = {
                k: mean_defined(s['heuristics'][name][k] for s in ss)
                for k in ['coverage', 'invalid_among_selected', 'whole_plan_agreement', 'unit_accuracy_all_requests',
                          'gift_precision', 'gift_recall']}
    write_json(output / 'tasks.json', tasks)
    write_json(output / 'link_evidence.json', links)
    write_json(output / 'issues.json', issues)
    write_json(output / 'series.json', series)
    write_json(output / 'summary.json', summaries)
    write_json(output / 'validation.json', {'status': 'PASS' if not issues else 'NEEDS_INVESTIGATION',
        'raw_derived_checks': checks, 'endpoint_categories': dict(endpoints),
        'issues': len(issues), 'scope': 'computational label linkage from shared decoded records, not independent human or engine validation'})
    for p, h in protected.items():
        if hashlib.sha256((root / p).read_bytes()).hexdigest() != h:
            raise ValueError('An existing manuscript file changed.')
    verify(root)
    write_json(output / 'run_receipt.json', {'status': 'COMPLETE', 'started_utc': started.isoformat(),
        'completed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'wall_seconds': time.perf_counter() - wall, 'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'platform': platform.platform(), 'cpu_only': True, 'source_sha256': inputs,
        'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'protected_manuscript_sha256': protected,
        'model_training': False, 'interpretation': 'conditional surviving-new-primary requests, not intent or optimum purchases'})
    print(json.dumps(summaries, indent=2))
    return summaries
