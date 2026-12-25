"""Retrospective fixed-other-spending sensitivity; never forecasting features."""
from __future__ import annotations

import collections
import copy
import datetime
import hashlib
import itertools
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
import polars as pl

from .funding_labels import P, M, FIELDS, iter_plans, plan_valid
from .robustness import write_json


BOUNDS = 'raw account and matched registration costs; post-input obligations fixed'


def inspect_actor(rows, ledger, start_tick, end_tick, start_cash, end_cash, selected, allow_refunds=False):
    """Two accounting paths for one wallet; returns all unsupported conditions."""
    errors = []
    def issue(reason):
        if reason not in errors:
            errors.append(reason)
    rows = sorted((r for r in rows if start_tick <= r['tick'] <= end_tick), key=lambda r: r['tick'])
    if not rows or rows[0]['tick'] != start_tick or rows[-1]['tick'] != end_tick:
        return {'supported': False, 'issues': ['missing_exact_wallet_boundary']}
    if len({r['tick'] for r in rows}) != len(rows):
        issue('duplicate_wallet_tick')
    if rows[0][M + 'm_iAccount'] != start_cash or rows[-1][M + 'm_iAccount'] != end_cash:
        issue('boundary_cash_disagreement')
    if rows[0][P] != 0:
        issue('nonzero_initial_registration')
    def slots(row):
        return collections.Counter(tuple(row[f'{P}.{j}.{f}'] for f in FIELDS)
                                   for j in range(int(row[P] or 0)))
    raw_invoices, reversals = [], []
    for before, after in zip(rows, rows[1:]):
        old, new = slots(before), slots(after)
        added, removed = new - old, old - new
        cash_delta = after[M + 'm_iAccount'] - before[M + 'm_iAccount']
        spent_delta = after[M + 'm_iTotalCashSpent'] - before[M + 'm_iTotalCashSpent']
        if cash_delta > 0 and not allow_refunds:
            issue('positive_cash_transition')
        if removed and not allow_refunds:
            issue('removed_registration')
        if spent_delta != -cash_delta:
            issue('account_spending_disagreement')
        if any(t[1] is None or t[1] < 0 for t in list(added) + list(removed)):
            issue('unknown_or_negative_registration_cost')
            continue
        cost = sum(t[1] * n for t, n in added.items())
        reversed_cost = sum(t[1] * n for t, n in removed.items())
        if cost - (reversed_cost if allow_refunds else 0) != -cash_delta:
            issue('registration_account_disagreement')
        for item, count in added.items():
            raw_invoices.extend([(int(after['tick']), item)] * count)
        for item, count in removed.items():
            reversals.extend([(int(after['tick']), item)] * count)
    invoices = [(int(row['tick']), tuple(t)) for row in ledger if start_tick < row['tick'] <= end_tick
                for t in row['new_entries']]
    if collections.Counter(invoices) != collections.Counter(raw_invoices):
        issue('ledger_raw_invoice_disagreement')
    requests = collections.Counter(selected)
    recorded = collections.Counter(item for _, item in invoices)
    if any(recorded[item] != count for item, count in requests.items()):
        issue('requested_invoice_missing_or_duplicated')
    reversed_items = collections.Counter(item for _, item in reversals) if allow_refunds else collections.Counter()
    if any(reversed_items[item] for item in requests):
        issue('requested_invoice_reversed')
    net = dict(recorded)
    for item, count in (requests + reversed_items).items():
        net[item] = net.get(item, 0) - count
    if any(count < 0 for count in net.values()):
        issue('negative_net_registration_count')
    rest = collections.Counter({item: count for item, count in net.items() if count > 0})
    other_cost = sum(item[1] * count for item, count in rest.items())
    requested_cost = sum(item[1] * count for item, count in requests.items())
    account_other = start_cash - end_cash - requested_cost
    if other_cost != account_other:
        issue('ledger_boundary_other_cost_disagreement')
    if allow_refunds and rest != slots(rows[-1]) - requests:
        issue('ledger_final_registration_disagreement')
    return {'supported': not errors, 'issues': errors, 'other_cost': other_cost,
            'other_cost_from_accounts': account_other, 'requested_cost': requested_cost,
            'total_ledger_cost': sum(t[1] for _, t in invoices),
            'reversed_cost': sum(t[1] for _, t in reversals),
            'reversed_registration_count': len(reversals), 'start_cash': start_cash,
            'end_cash': end_cash, 'raw_wallet_rows': len(rows),
            'other_invoices': [{'definition': int(t[0]), 'price': int(t[1]),
                                'handle': t[4], 'count': int(n)} for t, n in sorted(rest.items(), key=str)]}


def cartesian_plans(budgets, prices):
    """Separate exhaustive product implementation, not the recursive solver."""
    if any(b < 0 for b in budgets):
        return []
    output = []
    for payers in itertools.product(range(len(budgets)), repeat=len(prices)):
        cost = [sum(p for p, buyer in zip(prices, payers) if buyer == i)
                for i in range(len(budgets))]
        if all(cost[i] <= budgets[i] for i in range(len(budgets))):
            output.append(payers)
    return output


def plan_properties(plans, recipients, actual):
    plans = list(plans)
    if not plans:
        raise ValueError('Factual control must leave at least one assignment.')
    return {'plans': len(plans), 'unique_plan': len(plans) == 1,
            'minimum_gifts': min(sum(p != r for p, r in zip(a, recipients)) for a in plans),
            'forced_payer_units': sum(len({a[j] for a in plans}) == 1 for j in range(len(recipients))),
            'forced_transfer_units': sum(all(a[j] != r for a in plans) for j, r in enumerate(recipients)),
            'actual_plan_present': tuple(actual) in set(plans)}


def _protected(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in [root / 'paper', root / 'paper_revisions']
            for p in folder.rglob('*') if p.is_file() and p.suffix not in ['.log', '.blg', '.aux', '.out', '.pyc']}


def run_measurement(root, output, allow_refunds=False):
    if output.exists():
        raise RuntimeError('Use a fresh obligation-audit directory.')
    output.mkdir(parents=True)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    clock = time.perf_counter()
    protected, inputs = _protected(root), {}
    def read(path):
        inputs[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    source = root / 'research/payer_gate_20261026'
    tasks = [t for t in read(source / 'results_v1/tasks.json') if t['eligible'] and t['units']]
    links = read(source / 'results_v1/link_evidence.json')
    grouped_links = collections.defaultdict(list)
    for link in links:
        grouped_links[link['cohort'], link['state_id']].append(link)
    cohorts = [('original', root / 'full_study/data/analysis_states', root / 'full_study/data/purchase_registry'),
               ('iem_rio', root / 'research/external_validation_20261026/results', source / 'inputs/iem_registry')]
    rows, issues, checks = [], [], collections.Counter()
    for cohort, states, registry in cohorts:
        starts = {(s['demo_id'], s['round_num'], s['side']): s for s in read(states / 'start_states.json')}
        ends = {(s['demo_id'], s['round_num'], s['side']): s for s in read(states / 'end_states.json')}
        for demo in sorted({t['demo_id'] for t in tasks if t['cohort'] == cohort}):
            base = registry / demo
            ledger = read(base / 'matched_wallet_debits.json')
            ledgers = collections.defaultdict(list)
            for d in ledger:
                ledgers[d['round_num'], str(d['steamid'])].append(d)
            path = base / 'registration_states.parquet'
            inputs[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
            raw = collections.defaultdict(list)
            for r in pl.read_parquet(path).iter_rows(named=True):
                raw[int(r['round_num']), str(r['steamid'])].append(r)
            demo_tasks = [t for t in tasks if t['cohort'] == cohort and t['demo_id'] == demo]
            for task in demo_tasks:
                key = demo, task['round_num'], task['side']
                start, end = starts[key], ends[key]
                actors = sorted(start['players'], key=lambda p: (p['cash'], p['armor'], p['helmet'], p['kit'], p['primary'] or '', str(p['steamid'])))
                finish = {str(p['steamid']): p for p in end['players']}
                facts = grouped_links[cohort, task['state_id']]
                assert len(facts) == len(task['units'])
                required = collections.defaultdict(list)
                for u, link in zip(task['units'], facts):
                    assert (u['payer'], u['recipient'], u['price']) == (link['payer_index'], link['recipient_index'], link['cost'])
                    assert link['end_tick'] == end['tick']
                    # Full registration tuple includes historical armor/helmet
                    # fields. Recover it uniquely by handle/definition/price.
                    payer = str(actors[u['payer']]['steamid'])
                    choices = [tuple(t) for d in ledgers[task['round_num'], payer]
                               if start['tick'] < d['tick'] <= end['tick'] for t in d['new_entries']
                               if (t[0], t[1], t[4]) == (link['definition'], link['cost'], link['handle'])]
                    assert len(choices) == 1, (cohort, task['state_id'], 'requested invoice not unique')
                    required[u['payer']].append(choices[0])
                records = []
                for i, actor in enumerate(actors):
                    sid = str(actor['steamid'])
                    assert all(actor[k] == task['actors'][i][k] for k in ['cash', 'armor', 'helmet', 'kit', 'primary'])
                    a = inspect_actor(raw[task['round_num'], sid], ledgers[task['round_num'], sid], start['tick'], end['tick'], actor['cash'], finish[sid]['cash'], required[i], allow_refunds=allow_refunds)
                    a['minimum_private_cost'] = task['actors'][i]['private_cost']
                    if a['supported'] and a['other_cost'] < a['minimum_private_cost']:
                        a['issues'].append('observed_other_cost_below_private_minimum'); a['supported'] = False
                    a['actor_index'] = i
                    records.append(a)
                    for reason in a['issues']:
                        issues.append({'cohort': cohort, 'state_id': task['state_id'], 'actor_index': i, 'reason': reason})
                supported = all(a['supported'] for a in records)
                row = {k: task[k] for k in ['cohort', 'state_id', 'demo_id', 'round_num', 'side', 'map_name']}
                row.update(supported=supported, actors=records, units=len(task['units']))
                if supported:
                    b0 = [a['budget'] for a in task['actors']]
                    b1 = [a['cash'] - r['other_cost'] for a, r in zip(task['actors'], records)]
                    prices, receivers, actual = ([u[k] for u in task['units']] for k in ['price', 'recipient', 'payer'])
                    assert all(0 <= x <= y for x, y in zip(b1, b0))
                    plans0 = sorted(iter_plans(b0, prices)); plans1 = sorted(iter_plans(b1, prices))
                    alternative = cartesian_plans(b1, prices)
                    assert plans1 == alternative
                    assert set(plans1) <= set(plans0)
                    assert plan_valid(b1, prices, actual)
                    p0, p1 = (plan_properties(plans, receivers, actual) for plans in [plans0, plans1])
                    assert p0['plans'] == task['feasible_plan_count']
                    assert p0['minimum_gifts'] == task['minimum_gifts']
                    row.update(budgets_B0=b0, budgets_B1=b1, B0=p0, B1=p1,
                               feasible_plan_retention=p1['plans']/p0['plans'])
                    checks['supported_tasks'] += 1; checks['cartesian_plan_checks'] += 1
                    checks['account_ledger_actor_checks'] += 5
                rows.append(row)
            print(json.dumps({'cohort': cohort, 'demo': demo, 'tasks': len(demo_tasks), 'supported': sum(r['supported'] for r in rows if r['cohort']==cohort and r['demo_id']==demo)}), flush=True)
    write_json(output / 'tasks.json', rows)
    write_json(output / 'issues.json', issues)
    summary = {}
    for cohort in ['original', 'iem_rio']:
        rr = [r for r in rows if r['cohort'] == cohort]
        supported = [r for r in rr if r['supported']]
        summary[cohort] = {'original_tasks': len(rr), 'supported_tasks': len(supported),
            'original_units': sum(r['units'] for r in rr), 'supported_units': sum(r['units'] for r in supported),
            'unsupported_reasons': dict(collections.Counter(i['reason'] for i in issues if i['cohort']==cohort)),
            'structural_counts': {contract: {'unique_plan_tasks': sum(r[contract]['unique_plan'] for r in supported),
                 'self_funding_infeasible_tasks': sum(r[contract]['minimum_gifts']>0 for r in supported),
                 'forced_payer_units': sum(r[contract]['forced_payer_units'] for r in supported),
                 'forced_transfer_units': sum(r[contract]['forced_transfer_units'] for r in supported)} for contract in ['B0','B1']}}
    write_json(output / 'summary.json', summary)
    for path, expected in protected.items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == expected
    write_json(output / 'validation.json', {'status':'PASS', **checks,
        'scope':'common-support ledger/account agreement and independent Cartesian assignment sets; not engine/human validation'})
    write_json(output / 'run_receipt.json', {'status':'COMPLETE','started_utc':started,
        'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(), 'wall_seconds':time.perf_counter()-clock,
        'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == 'Darwin' else 1024), 'platform':platform.platform(),
        'source_sha256':inputs, 'protected_manuscript_sha256':protected,
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'model_training':False,
        'interpretation':BOUNDS, 'refund_aware':allow_refunds})
    print(json.dumps(summary,indent=2), flush=True)
    return summary


def bootstrap(values, maps, cohort, draws=10000):
    keep = [j for j, value in enumerate(values) if value is not None]
    if not keep:
        return {'estimate': None, 'interval': None, 'defined_series': 0}
    vector = np.array([values[j] for j in keep]); retained_maps = [maps[j] for j in keep]
    interval = None
    if cohort == 'original':
        rng = np.random.default_rng(20261027)
        samples = []
        for name in sorted(set(retained_maps)):
            pos = np.array([j for j, m in enumerate(retained_maps) if m == name])
            samples.append(pos[rng.integers(0,len(pos),size=(draws,len(pos)))])
        interval = np.quantile(vector[np.concatenate(samples,axis=1)].mean(axis=1),[.025,.975]).tolist()
    return {'estimate':float(vector.mean()),'interval':interval,'defined_series':len(keep)}


def donor_rule(task, plans, spare=False):
    receivers = np.array([u['recipient'] for u in task['units']])
    budgets = np.array([a['budget'] for a in task['actors']])
    own = np.zeros(5,dtype=int)
    for u in task['units']:
        own[u['recipient']] = u['price']
    gifts = plans != receivers
    best = plans[gifts.sum(axis=1) == gifts.sum(axis=1).min()]
    wealth = budgets - own if spare else budgets
    score = (wealth[best] * (best != receivers)).sum(axis=1)
    return best[score.argmax()].astype(int).tolist()


def run_replay(root, measurement, output):
    """Same archived scores, new financial conditioning, no estimator fitting."""
    from .funding_prediction import prepare_plans, decode, agreement
    from .funding_learning import metric_rows, METRICS
    root, measurement = root.resolve(), measurement.resolve()
    if output.exists():
        raise RuntimeError('Use a fresh obligation-replay directory.')
    output.mkdir(parents=True)
    wall = time.perf_counter(); protected = _protected(root); inputs = {}
    def read(path):
        inputs[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    observed = [r for r in read(measurement / 'tasks.json') if r['supported']]
    obs = {(r['cohort'],r['state_id']):r for r in observed}
    source = root / 'research/payer_gate_20261026'
    tasks = {(t['cohort'],t['state_id']):t for t in read(source / 'results_v1/tasks.json') if t['eligible'] and t['units']}
    score_path, decision_path = source/'learning_v1/scores.parquet', source/'learning_v1/decisions.parquet'
    for path in [score_path,decision_path]:
        inputs[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    archived = {(r['cohort'],r['state_id'],r['model'],r['seed'],r['decoder']):r
                for r in pl.read_parquet(decision_path).to_dicts()}
    decisions, ties = [], []
    variants, feasible = {}, {}
    for key, row in obs.items():
        for contract in ['B0','B1']:
            t = copy.deepcopy(tasks[key])
            for actor, budget in zip(t['actors'],row['budgets_'+contract]): actor['budget']=budget
            variants[key,contract] = t; feasible[key,contract] = prepare_plans(t)
    replay_checks = 0
    for score in pl.read_parquet(score_path).iter_rows(named=True):
        key = score['cohort'],score['state_id']
        if key not in obs: continue
        for contract in ['B0','B1']:
            task = variants[key,contract]; plans = feasible[key,contract]
            outcomes, tie = decode(task,np.array(score['logits']).reshape(-1,5),plans)
            identity = {k:score[k] for k in ['cohort','state_id','model','seed']} | {k:task[k] for k in ['demo_id','map_name']}
            ties.append(identity | {'contract':contract,**tie})
            for decoder,prediction in outcomes.items():
                if contract == 'B0':
                    assert archived[*key,score['model'],score['seed'],decoder]['payers'] == prediction
                    replay_checks += 1
                tight = obs[key]['budgets_B1']; prices=[u['price'] for u in task['units']]
                decisions.append(identity | {'contract':contract,'decoder':decoder,'payers':prediction,
                    'self_infeasible':obs[key][contract]['minimum_gifts']>0,
                    'invalid_with_observed_other': prediction is not None and not plan_valid(tight,prices,prediction),
                    **agreement(task,prediction)})
    for key in sorted(obs):
        for contract in ['B0','B1']:
            task=variants[key,contract]; plans=feasible[key,contract]
            for name,spare in [('rule/rich',False),('rule/spare',True)]:
                prediction=donor_rule(task,plans,spare)
                decisions.append({k:task[k] for k in ['cohort','state_id','demo_id','map_name']} |
                    {'contract':contract,'model':name,'seed':0,'decoder':'H','payers':prediction,
                     'self_infeasible':obs[key][contract]['minimum_gifts']>0,
                     'invalid_with_observed_other':not plan_valid(obs[key]['budgets_B1'],[u['price'] for u in task['units']],prediction),
                     **agreement(task,prediction)})
    groups=collections.defaultdict(list)
    for row in decisions:
        groups[tuple(row[k] for k in ['cohort','demo_id','model','seed','decoder','contract'])].append(row)
    series_seed=[]
    for key,rows in sorted(groups.items()):
        series_seed.append(dict(zip(['cohort','demo_id','model','seed','decoder','contract'],key),
            map_name=rows[0]['map_name'],**metric_rows(rows),
            invalid_with_observed_other=sum(r['invalid_with_observed_other'] for r in rows)/sum(r['selected'] for r in rows) if any(r['selected'] for r in rows) else None))
    groups=collections.defaultdict(list)
    metrics=list(METRICS)+['invalid_with_observed_other']
    for row in series_seed:
        groups[tuple(row[k] for k in ['cohort','demo_id','model','decoder','contract'])].append(row)
    def mean_defined(vals):
        x=[v for v in vals if v is not None]
        return float(np.mean(x)) if x else None
    series=[dict(zip(['cohort','demo_id','model','decoder','contract'],key),map_name=rr[0]['map_name'],
                 **{m:mean_defined(r[m] for r in rr) for m in metrics}) for key,rr in sorted(groups.items())]
    groups=collections.defaultdict(list)
    for row in series:
        groups[tuple(row[k] for k in ['cohort','model','decoder','contract'])].append(row)
    summaries=[dict(zip(['cohort','model','decoder','contract'],key),
                   **{m:bootstrap([r[m] for r in rr],[r['map_name'] for r in rr],key[0]) for m in metrics})
               for key,rr in sorted(groups.items())]
    index={(r['cohort'],r['demo_id'],r['model'],r['decoder'],r['contract']):r for r in series}
    pairs=collections.defaultdict(list)
    for row in series:
        if row['contract']=='B1':
            other=index[row['cohort'],row['demo_id'],row['model'],row['decoder'],'B0']
            pairs[row['cohort'],row['model'],row['decoder']].append((row,other))
    paired=[]
    for key,rr in sorted(pairs.items()):
        changes={m:bootstrap([a[m]-b[m] if a[m] is not None and b[m] is not None else None for a,b in rr],
                             [a['map_name'] for a,b in rr],key[0]) for m in metrics}
        paired.append(dict(zip(['cohort','model','decoder'],key),**changes))
    structural_series=[]
    for cohort in ['original','iem_rio']:
        for demo in sorted({r['demo_id'] for r in observed if r['cohort']==cohort}):
            rr=[r for r in observed if (r['cohort'],r['demo_id'])==(cohort,demo)]
            for contract in ['B0','B1']:
                n=len(rr); units=sum(r['units'] for r in rr)
                structural_series.append({'cohort':cohort,'demo_id':demo,'map_name':rr[0]['map_name'],'contract':contract,
                    'tasks':n,'units':units,'unique_plan_tasks':sum(r[contract]['unique_plan'] for r in rr)/n,
                    'self_funding_infeasible_tasks':sum(r[contract]['minimum_gifts']>0 for r in rr)/n,
                    'forced_payer_units':sum(r[contract]['forced_payer_units'] for r in rr)/units,
                    'forced_transfer_units':sum(r[contract]['forced_transfer_units'] for r in rr)/units,
                    'plan_retention':float(np.mean([r['feasible_plan_retention'] for r in rr])) if contract=='B1' else 1.,
                    'excess_reservation_per_task':sum(sum(a['other_cost']-a['minimum_private_cost'] for a in r['actors']) for r in rr)/n})
    structural=[]
    for cohort in ['original','iem_rio']:
        for contract in ['B0','B1']:
            rr=[r for r in structural_series if (r['cohort'],r['contract'])==(cohort,contract)]
            structural.append({'cohort':cohort,'contract':contract,**{m:bootstrap([r[m] for r in rr],[r['map_name'] for r in rr],cohort)
                for m in ['unique_plan_tasks','self_funding_infeasible_tasks','forced_payer_units','forced_transfer_units','plan_retention','excess_reservation_per_task']}})
    pl.DataFrame(decisions).write_parquet(output/'decisions.parquet',compression='zstd')
    write_json(output/'ties.json',ties)
    write_json(output/'results.json',{'summaries':summaries,'series':series,'series_seed':series_seed,
        'paired_B1_minus_B0':paired,'structural':structural,'structural_series':structural_series,
        'interpretation':'Post-input fixed-other-spending sensitivity. No refitting or prospective performance claim.',
        'interval_scope':'10,000 paired map-stratified source series draws, seed 20261027, fixed original scores; external descriptive'})
    validation={'status':'PASS','B0_archived_decisions_reproduced':replay_checks,'joint_DP_checks':len(ties),
                'decisions':len(decisions),'tasks':len(observed),'model_fits':0}
    write_json(output/'validation.json',validation)
    for path,expected in protected.items(): assert hashlib.sha256((root/path).read_bytes()).hexdigest()==expected
    write_json(output/'run_receipt.json',{'status':'COMPLETE','wall_seconds':time.perf_counter()-wall,
        'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == 'Darwin' else 1024),'source_sha256':inputs,
        'protected_manuscript_sha256':protected,'model_fits':0,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print(json.dumps(validation),flush=True)
    for row in summaries:
        if row['model'] in ['mlp/request_wallets','logistic/request_wallets','rule/spare'] and row['decoder'] in ['J','G','H']:
            print(json.dumps({k:row[k] for k in ['cohort','model','decoder','contract','unit_accuracy','coverage','invalid_with_observed_other']}),flush=True)
    return validation
