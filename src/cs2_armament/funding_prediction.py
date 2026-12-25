"""Shared payer-edge features and exact decoding for a conditional request."""
import collections

import numpy as np

from .funding_labels import iter_plans, plan_valid

FAMILIES = ('service', 'budget', 'awp', 'smg', 'scout', 'shotgun', 'lmg', 'auto')


def one_hot(value):
    return [int(value == k) for k in FAMILIES]


def edge_features(task, categories, mode):
    if mode not in ['request_pooled', 'request_wallets']:
        raise ValueError(mode)
    actors, units = task['actors'], task['units']
    weapon_family = {w: k for k, ws in categories.items() for w in ws}
    if set(categories) != set(FAMILIES):
        raise ValueError('Unexpected frozen family vocabulary.')
    own = {u['recipient']: u for u in units}
    if len(own) != len(units):
        raise ValueError('A player has more than one surviving primary request.')
    held = collections.Counter(weapon_family[p['primary']] for p in actors if p['primary'])
    requested = collections.Counter(u['family'] for u in units)
    global_features = [int(task['side'] == 'counter-terrorist'), task['round_num'] / 30,
        len(units) / 5, sum(p['cash'] for p in actors) / 80000,
        sum(u['price'] for u in units) / 25000, sum(p['private_cost'] for p in actors) / 7000,
        sum(p['armor'] > 0 for p in actors) / 5,
        sum(p['helmet'] for p in actors) / 5, sum(p['kit'] for p in actors) / 5,
        *[held[k] / 5 for k in FAMILIES], *[requested[k] / 5 for k in FAMILIES]]
    global_names = ['ct', 'round', 'requests', 'team_cash', 'request_cost', 'team_private_cost',
                    'team_body', 'team_helmet', 'team_kit',
                    *['held_' + k for k in FAMILIES], *['requested_' + k for k in FAMILIES]]
    def resource(p):
        return [p['cash'] / 16000, p['budget'] / 16000, p['armor'] / 100,
                int(p['helmet']), int(p['kit']), p['private_cost'] / 1400,
                int(p['primary'] is not None), *one_hot(weapon_family.get(p['primary']))]
    resource_names = ['cash', 'budget', 'armor', 'helmet', 'kit', 'private_cost', 'has_primary',
                      *['primary_' + k for k in FAMILIES]]
    result, names = [], None
    for unit in units:
        price, receiver = unit['price'], unit['recipient']
        row = []
        for candidate, payer in enumerate(actors):
            receiver_state = actors[receiver]
            buyer_request = own.get(candidate)
            own_price = buyer_request['price'] if buyer_request else 0
            request_features = [*one_hot(unit['family']), price / 5000, int(candidate == receiver),
                *receiver_state['private_goal'], *payer['private_goal'],
                *one_hot(buyer_request['family'] if buyer_request else None), own_price / 5000,
                sum(u['price'] >= price for u in units) / 5]
            request_names = [*['unit_' + k for k in FAMILIES], 'unit_price', 'self',
                'recipient_goal_body', 'recipient_goal_helmet', 'recipient_goal_kit',
                'payer_goal_body', 'payer_goal_helmet', 'payer_goal_kit',
                *['payer_request_' + k for k in FAMILIES], 'payer_request_price', 'expensive_request_count']
            individual = [*resource(payer), *resource(receiver_state),
                int(payer['budget'] >= price), int(receiver_state['budget'] >= price),
                int(payer['budget'] >= own_price),
                (payer['budget'] - price) / 16000,
                (payer['budget'] - own_price) / 16000,
                (payer['budget'] - own_price - price * (candidate != receiver)) / 16000,
                sum(p['budget'] >= price for p in actors) / 5]
            individual_names = [*['payer_' + k for k in resource_names],
                *['recipient_' + k for k in resource_names], 'payer_affords_unit', 'recipient_affords_unit',
                'payer_affords_own_request', 'payer_after_unit', 'payer_after_own', 'payer_after_own_and_gift',
                'affordable_payers']
            if mode == 'request_pooled':
                individual = [0.] * len(individual)
            row.append(global_features + request_features + individual)
            names = global_names + request_names + individual_names
        result.append(row)
    return np.array(result, dtype=float), names


def quantize_scores(scores):
    scores = np.asarray(scores)
    if not np.isfinite(scores).all() or np.abs(scores).max(initial=0) >= 1e6:
        raise ValueError('Nonfinite or unsupported logit magnitude.')
    return np.rint(scores * 1e12).astype(np.int64)


def exact_dp(budgets, prices, scores):
    """Independent buyer/subset maximum-score recurrence with integer logits."""
    n, buyers = len(prices), len(budgets)
    if any(b < 0 for b in budgets):
        return None
    costs = [sum(prices[j] for j in range(n) if mask >> j & 1) for mask in range(1 << n)]
    value = [None] * (1 << n)
    value[0] = 0
    for buyer in range(buyers):
        score = [sum(int(scores[j, buyer]) for j in range(n) if mask >> j & 1)
                 for mask in range(1 << n)]
        updated = [None] * (1 << n)
        for used, old in enumerate(value):
            if old is None:
                continue
            free = ((1 << n) - 1) ^ used
            subset = free
            while True:
                if costs[subset] <= budgets[buyer]:
                    proposal = old + score[subset]
                    key = used | subset
                    if updated[key] is None or proposal > updated[key]:
                        updated[key] = proposal
                if subset == 0:
                    break
                subset = (subset - 1) & free
        value = updated
    return value[-1]


def prepare_plans(task):
    return np.array(sorted(iter_plans([p['budget'] for p in task['actors']],
                                     [u['price'] for u in task['units']])), dtype=np.int8)


def agreement(task, predicted):
    truth = [u['payer'] for u in task['units']]
    receivers = [u['recipient'] for u in task['units']]
    correct = 0 if predicted is None else sum(a == b for a, b in zip(truth, predicted))
    binary_tp = binary_fp = binary_fn = edge_tp = edge_fp = edge_fn = 0
    for j, (actual, receiver) in enumerate(zip(truth, receivers)):
        inferred = None if predicted is None else predicted[j]
        gt, pr = actual != receiver, inferred is not None and inferred != receiver
        binary_tp += gt and pr
        binary_fp += pr and not gt
        binary_fn += gt and not pr
        edge_tp += gt and pr and inferred == actual
        edge_fp += pr and inferred != actual
        edge_fn += gt and inferred != actual
    budgets = [p['budget'] for p in task['actors']]
    prices = [u['price'] for u in task['units']]
    return {'selected': predicted is not None, 'valid': plan_valid(budgets, prices, predicted),
        'correct_units': int(correct), 'units': len(truth), 'whole_correct': predicted == truth,
        'gift_tp': int(binary_tp), 'gift_fp': int(binary_fp), 'gift_fn': int(binary_fn),
        'edge_tp': int(edge_tp), 'edge_fp': int(edge_fp), 'edge_fn': int(edge_fn),
        'correct_gift_payers': 0 if predicted is None else sum(a != r and a == b for a, b, r in zip(truth, predicted, receivers)),
        'true_gifts': sum(a != r for a, r in zip(truth, receivers)),
        'correct_replacements': 0 if predicted is None else sum(u['recipient_started_with_primary'] and predicted[j] == u['payer'] for j, u in enumerate(task['units'])),
        'replacement_units': sum(u['recipient_started_with_primary'] for u in task['units'])}


def decode(task, logits, feasible):
    budgets = [p['budget'] for p in task['actors']]
    prices = [u['price'] for u in task['units']]
    scores = quantize_scores(logits)
    if scores.shape != (len(prices), 5):
        raise ValueError('Payer scores must have one row per unit and five buyers.')
    U = scores.argmax(axis=1).tolist()
    A = [max([i for i in range(5) if budgets[i] >= p], key=lambda i: (int(scores[j, i]), -i))
         for j, p in enumerate(prices)]
    remaining, G = list(budgets), [-1] * len(prices)
    for j in sorted(range(len(prices)), key=lambda j: (-prices[j], j)):
        affordable = [i for i in range(5) if remaining[i] >= prices[j]]
        if not affordable:
            G = None
            break
        buyer = max(affordable, key=lambda i: (int(scores[j, i]), -i))
        G[j] = buyer
        remaining[buyer] -= prices[j]
    totals = scores[np.arange(len(prices))[None, :], feasible].sum(axis=1)
    best = int(totals.max())
    optimum = feasible[totals == best]
    J = optimum[0].astype(int).tolist()
    checked = exact_dp(budgets, prices, scores)
    if checked != best:
        raise ValueError('Enumeration and subset DP objectives differ.')
    truth = np.array([u['payer'] for u in task['units']])
    tied_agreement = (optimum == truth).sum(axis=1)
    outcomes = {'U': U, 'A': A, 'G': G, 'J': J}
    return outcomes, {'joint_optima': len(optimum), 'joint_best_score': best,
        'joint_tie_min_correct_units': int(tied_agreement.min()),
        'joint_tie_max_correct_units': int(tied_agreement.max()),
        'joint_tie_actual_plan_possible': bool((optimum == truth).all(axis=1).any()),
        'dp_agrees': True}
