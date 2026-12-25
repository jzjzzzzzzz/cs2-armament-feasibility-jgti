"""State-aware private-package costs and a cheap cumulative capacity bound.

The direct formula and private-action shortest path are separate checks of
the declared price model. Neither establishes all engine acquisition paths.
"""
from __future__ import annotations

import collections
import functools
import heapq
import itertools

LABELS = ("P", "M", "T", "O", "N")


def validate_private(current, target):
    if len(current) != 3 or len(target) != 3:
        raise ValueError("Private state and target must each have three components.")
    armor, helmet, kit = current
    if not 0 <= armor <= 100 or any(x not in (0, 1, False, True) for x in (helmet, kit, *target)):
        raise ValueError("Private states require armor 0–100 and binary ownership/requirements.")


def direct_private_cost(current, target, *, durability_aware=True):
    validate_private(current, target)
    armor, helmet, kit = current
    body_need, helmet_need, kit_need = target
    if helmet_need and not helmet:
        cost = 350 if (armor == 100 if durability_aware else armor > 0) else 1000
    else:
        cost = 650 if body_need and armor == 0 else 0
    return cost + 400 * bool(kit_need and not kit)


@functools.lru_cache(maxsize=4096)
def purchase_graph_minimum(current, target):
    """Independent Dijkstra over ordinary private purchase actions."""
    validate_private(current, target)
    initial = tuple(int(v) for v in current)
    queue, distance = [(0, initial)], {initial: 0}
    while queue:
        spent, state = heapq.heappop(queue)
        if spent != distance[state]:
            continue
        armor, helmet, kit = state
        if all(v >= wanted for v, wanted in zip((armor > 0, helmet, kit), target)):
            return spent
        edges = []
        if armor < 100:
            edges.append((650, (100, helmet, kit)))
        if not helmet:
            price = 350 if armor == 100 else 1000
            edges.append((price, (100, 1, kit)))
        if not kit:
            edges.append((400, (armor, helmet, 1)))
        for price, successor in edges:
            total = spent + price
            if total < distance.get(successor, float("inf")):
                distance[successor] = total
                heapq.heappush(queue, (total, successor))
    raise RuntimeError("Private goal unexpectedly unreachable.")


def private_signature(players):
    # Zero/partial/full is sufficient for this schedule; exact durability
    # within (0,100) never changes the minimum price of these binary goals.
    for p in players:
        validate_private((p["armor"], p["helmet"], p["kit"]), (0, 0, 0))
    return tuple((0 if p["armor"] == 0 else 100 if p["armor"] == 100 else 50,
                  int(p["helmet"]), int(p["kit"])) for p in players)


@functools.lru_cache(maxsize=8192)
def option_sets(initial, specification):
    lower, state_aware = set(), set()
    for assignment in set(itertools.permutations(specification)):
        low = tuple(direct_private_cost(p, t, durability_aware=False) for p, t in zip(initial, assignment))
        aware = tuple(direct_private_cost(p, t) for p, t in zip(initial, assignment))
        if any(d < l for d, l in zip(aware, low)):
            raise ValueError("State-aware costs violated pointwise lower-bound ordering.")
        lower.add(low)
        state_aware.add(aware)
    return tuple(sorted(lower)), tuple(sorted(state_aware))


@functools.lru_cache(maxsize=8192)
def independent_options(initial, specification):
    result = set()
    # Index permutations and shortest-path prices do not reuse option_sets or
    # the direct formula. Duplicate profiles are intentionally deduplicated late.
    for perm in itertools.permutations(range(5)):
        result.add(tuple(purchase_graph_minimum(initial[i], specification[j])
                         for i, j in enumerate(perm)))
    return tuple(sorted(result))


def threshold_capacity(budgets, item_prices):
    if any(b < 0 for b in budgets) or sum(budgets) < sum(item_prices):
        return False
    return all(sum(price >= threshold for price in item_prices) <=
               sum(b // threshold for b in budgets) for threshold in set(item_prices))


def verdict(players, side, weapons, vocabulary, options, *, independent=False):
    """P/M/T/O/N for a declared set of private-cost assignments.

    Separate private-cost and allocation recurrences are used for independent
    validation; measured inputs and weapon price semantics remain shared.
    """
    from allocation_model import catalogs, bag, dfs_allocate, no_gift
    from validate_all_queries import partition, matching_no_gift

    want = collections.Counter(weapons)
    unmet = want - bag(players, vocabulary)
    price = catalogs()[0][side][vocabulary]
    if any(w not in price for w in unmet):
        return (False,) * 5
    items = [price[w] for w, n in unmet.items() for _ in range(n)]
    cash = [p["cash"] for p in players]
    pooled = any(sum(cash) >= sum(a) + sum(items) for a in options)
    marginal = threshold = joint = nogift = False
    for private in options:
        residual = [c - a for c, a in zip(cash, private)]
        if min(residual) < 0:
            continue
        marginal |= sum(residual) >= sum(items) and all(
            sum(b // price[w] for b in residual) >= n for w, n in unmet.items())
        if independent:
            # Different aggregation ordering from threshold_capacity.
            capacities = {p: sum(divmod(b, p)[0] for b in residual) for p in sorted(set(items))}
            demand = {p: len([q for q in items if q >= p]) for p in capacities}
            threshold |= sum(residual) >= sum(items) and all(demand[p] <= capacities[p] for p in demand)
            if not joint:
                joint = partition(residual, items)
            if not nogift:
                nogift = matching_no_gift(players, residual, weapons, price, vocabulary)
        else:
            threshold |= threshold_capacity(residual, items)
            if not joint:
                joint = dfs_allocate(residual, items) is not None
            if not nogift:
                nogift = no_gift(players, residual, weapons, price, vocabulary)
        if marginal and threshold and joint and nogift:
            break
    result = pooled, marginal, threshold, joint, nogift
    if not (nogift <= joint <= threshold <= marginal <= pooled):
        raise ValueError("P/M/T/O/N hierarchy violated.")
    return result
