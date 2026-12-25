"""Reference-cluster reweighting, without changing any feasibility label.

The NumPy query calculation and the endpoint/Fraction check intentionally use
different representations and aggregation paths. Neither is a new solver.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from math import factorial

import numpy as np


def compositions(total: int, parts: int):
    """All weak compositions, including zero multiplicities."""
    if total < 0 or parts < 1:
        raise ValueError("Require a nonnegative total and at least one part.")
    if parts == 1:
        yield (total,)
    else:
        for first in range(total + 1):
            for tail in compositions(total - first, parts - 1):
                yield (first, *tail)


def resample_probability(counts) -> Fraction:
    """Multinomial mass for uniform draws of reference clusters."""
    total = sum(counts)
    if total < 1 or any(c < 0 or int(c) != c for c in counts):
        raise ValueError("Counts must be nonnegative integers with positive sum.")
    denominator = len(counts) ** total
    for count in counts:
        denominator *= factorial(count)
    return Fraction(factorial(total), denominator)


def target_key(row, *, donor=False):
    if donor:
        return (row["side"], row["band"], tuple(sorted(row["categories"])),
                (row["armor"], row["kits"]))
    import json
    return (row["side"], row["context"],
            tuple(sorted(json.loads(row["weapons"]))),
            tuple(json.loads(row["private_spec"])))


def state_key(row):
    return row["demo_id"], row["round_num"], row["side"]


def indicators(row):
    p, m, o, n = (row[k] for k in ("pooled", "per_type", "joint", "no_gifts"))
    if not all(isinstance(x, bool) for x in (p, m, o, n)) or not (n <= o <= m <= p):
        raise ValueError("Invalid P/M/O/N label hierarchy.")
    return int(p), int(p and not o), int(m), int(m and not o)


def series_rates(masses):
    """Return P and M rates, retaining undefined denominators as NaN."""
    denominator = masses[:, (0, 2)]
    return np.divide(masses[:, (1, 3)], denominator,
                     out=np.full_like(denominator, np.nan, dtype=float),
                     where=denominator > 0)


def macro(rates):
    """An estimand requires all retained series; never drop undefined rates."""
    return [float(rates[:, j].mean()) if len(rates) and np.isfinite(rates[:, j]).all()
            else None for j in range(2)]


class ReferenceDesign:
    def __init__(self, rows: list[dict], donors: list[dict]):
        if not rows or not donors:
            raise ValueError("Nonempty focal queries and donor endpoints required.")
        self.rows, self.donors = rows, donors
        self.series = sorted({r["demo_id"] for r in rows})
        self.donor_ids = sorted({d["demo_id"] for d in donors})
        self.contexts = sorted({target_key(r)[:2] for r in rows})
        si = {v: i for i, v in enumerate(self.series)}
        di = {v: i for i, v in enumerate(self.donor_ids)}
        ci = {v: i for i, v in enumerate(self.contexts)}
        count = defaultdict(lambda: np.zeros(len(di), dtype=np.int64))
        self.context_counts = np.zeros((len(ci), len(di)), dtype=np.int64)
        for donor in donors:
            key = target_key(donor, donor=True)
            count[key][di[donor["demo_id"]]] += 1
            if key[:2] in ci:
                self.context_counts[ci[key[:2]], di[donor["demo_id"]]] += 1
        expected_keys = defaultdict(set)
        for key in count:
            expected_keys[key[:2]].add(key)
        self.lookup = {}
        state_context = {}
        seen = defaultdict(set)
        for row in rows:
            key, state = target_key(row), state_key(row)
            indicators(row)
            if key not in count or row["band"] != row["context"]:
                raise ValueError("Query lacks a matching frozen donor/context.")
            if (state, key) in self.lookup:
                raise ValueError("Duplicate focal-state / target query.")
            self.lookup[state, key] = row
            if state in state_context and state_context[state] != ci[key[:2]]:
                raise ValueError("One focal state has inconsistent contexts.")
            state_context[state] = ci[key[:2]]
            seen[state].add(key)
        for state, keys in seen.items():
            if keys != expected_keys[self.contexts[state_context[state]]]:
                raise ValueError("Incomplete target support for a focal state.")
        self.state_context = state_context
        self.row_context = np.array([ci[target_key(r)[:2]] for r in rows])
        self.row_series = np.array([si[r["demo_id"]] for r in rows])
        self.counts = np.stack([count[target_key(r)] for r in rows])
        self.labels = np.array([indicators(r) for r in rows], dtype=np.int64)
        self.stable_contexts = np.all(self.context_counts > 0, axis=1)
        self.maps = []
        for name in self.series:
            maps = {r["map_name"] for r in rows if r["demo_id"] == name}
            if len(maps) != 1:
                raise ValueError("Expected one map per evaluation series.")
            self.maps.append(maps.pop())

    def weights(self, multiplicities):
        mult = np.asarray(multiplicities)
        if (mult.shape != (len(self.donor_ids),) or np.any(mult < 0)
                or np.any(mult != np.floor(mult)) or not mult.sum()):
            raise ValueError("Invalid reference-series multiplicities.")
        totals = self.context_counts @ mult
        row_totals = totals[self.row_context]
        return np.divide(self.counts @ mult, row_totals,
                         out=np.zeros(len(self.rows)), where=row_totals > 0)

    def masses(self, multiplicities, context_mask=None):
        weights = self.weights(multiplicities)
        if context_mask is not None:
            weights = weights * np.asarray(context_mask)[self.row_context]
        return np.column_stack([
            np.bincount(self.row_series, weights=weights * self.labels[:, j],
                        minlength=len(self.series)) for j in range(4)
        ])

    def describe(self, multiplicities, context_mask=None):
        mask = (np.ones(len(self.contexts), dtype=bool) if context_mask is None
                else np.asarray(context_mask, dtype=bool))
        context_totals = self.context_counts @ np.asarray(multiplicities)
        supported = mask & (context_totals > 0)
        rates = series_rates(self.masses(multiplicities, mask))
        full = bool(supported[mask].all())
        estimate = macro(rates)
        return {
            "full_context_support": full,
            "missing_contexts": ["/".join(c) for c, missing in
                                 zip(self.contexts, mask & ~supported) if missing],
            "supported_states": sum(bool(supported[c]) for c in self.state_context.values()),
            "positive_weight_queries": int(np.count_nonzero(
                self.weights(multiplicities) * mask[self.row_context])),
            "positive_denominator_series": np.isfinite(rates).sum(axis=0).tolist(),
            "available_support_macro": estimate,
            "full_support_macro": estimate if full else [None, None],
        }


class EndpointEnumeration:
    """Independent join over donor endpoints, with rational normalizations.

    This deliberately does not call ReferenceDesign.weights/masses or use its
    query-count matrix. Repeated donor endpoints remain separate join records.
    """
    def __init__(self, design: ReferenceDesign):
        self.series = design.series
        self.donor_ids = design.donor_ids
        self.contexts = design.contexts
        sidx = {name: i for i, name in enumerate(self.series)}
        didx = {name: i for i, name in enumerate(self.donor_ids)}
        cidx = {key: i for i, key in enumerate(self.contexts)}
        donors_by_context = defaultdict(list)
        self.denominators = Counter()
        for donor in design.donors:
            key = target_key(donor, donor=True)
            if key[:2] not in cidx:
                continue
            c, d = cidx[key[:2]], didx[donor["demo_id"]]
            donors_by_context[c].append((d, key))
            self.denominators[c, d] += 1
        counts = defaultdict(lambda: [0, 0, 0, 0])
        self.endpoint_joins = 0
        for state, context in design.state_context.items():
            for donor, key in donors_by_context[context]:
                row = design.lookup[state, key]
                # Explicit endpoint indicators: no query weighting is reused.
                values = (row["pooled"], row["pooled"] and not row["joint"],
                          row["per_type"], row["per_type"] and not row["joint"])
                bucket = counts[sidx[state[0]], context, donor]
                for j, value in enumerate(values):
                    bucket[j] += int(value)
                self.endpoint_joins += 1
        self.counts = dict(counts)

    def masses(self, multiplicities, context_mask=None):
        selected = ([True] * len(self.contexts) if context_mask is None
                    else list(context_mask))
        result = [[Fraction(0) for _ in range(4)] for _ in self.series]
        for context, keep in enumerate(selected):
            if not keep:
                continue
            denominator = sum(self.denominators[context, d] * int(m)
                              for d, m in enumerate(multiplicities))
            if not denominator:
                continue
            for s in range(len(self.series)):
                for j in range(4):
                    numerator = sum(self.counts.get((s, context, d), (0, 0, 0, 0))[j]
                                    * int(m) for d, m in enumerate(multiplicities))
                    result[s][j] += Fraction(numerator, denominator)
        return np.array([[float(v) for v in row] for row in result])


def weighted_quantile(values, probabilities, quantiles=(0.025, 0.5, 0.975)):
    """Left-continuous inverse CDF for a finite, unequally weighted design."""
    values, probabilities = np.asarray(values), np.asarray(probabilities)
    if (not len(values) or values.shape != probabilities.shape
            or np.any(probabilities < 0) or not np.isfinite(values).all()
            or not np.isfinite(probabilities).all() or probabilities.sum() <= 0):
        raise ValueError("Require finite values and nonnegative positive-total probabilities.")
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(probabilities[order] / probabilities.sum())
    indexes = np.minimum(np.searchsorted(cumulative, quantiles, side="left"), len(values) - 1)
    return values[order[indexes]].tolist()


def stratified_indices(maps, replicates, rng):
    """Resample series within map, preserving each original map quota."""
    columns = []
    for map_name in sorted(set(maps)):
        positions = np.flatnonzero(np.asarray(maps) == map_name)
        columns.append(positions[rng.integers(0, len(positions),
                                            size=(replicates, len(positions)))])
    return np.concatenate(columns, axis=1)
