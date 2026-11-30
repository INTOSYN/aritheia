# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Shapes as first-class test inputs.

Kernels change implementation with the sizes they are given (tiles, vector widths, split points, small-size and
matrix-vector paths), and a fault or a defect may affect only some sizes. So every operator declares its dimensions, and
its cases follow one plan:
  values  per numeric axis: the boundary table (1, 2, 3; powers of two and their +/-1 up to 4096; multiples 1, 2, 3, 5
          of the tile sizes 8..1024 and their +/-1; small primes and primes next to powers of two; frozen as
          aritheia-shape-table-v1, recorded soak seeds draw from it) and the powers of two with their neighbours up to
          the axis's cap, or the operator's own list for the axis; an axis without a base value is held at the middle
          one of these values;
  sweep   the base point; every categorical value; every value of every numeric axis, one axis at a time, the axes in
          turn and each in bisection order (both ends first), with seeded random points over the whole ranges spread
          among them; the first points of a greedy covering design of every pair (every triple in full) of thinned
          values; in standard and full the operator's dense grid; and every point of earlier builds
          (ops_runner.kept_points), spread evenly through the rest (interleave);
  random  seeded, replayable draws (half from the table, half log-uniform), like `soak`.
Failures are shrunk axis by axis to a minimal failing shape, and attributed to simple predicates on the shape
(thresholds, residues modulo tile sizes, equality to 1, categorical values).
"""
from __future__ import annotations

import hashlib
import itertools
import math

import numpy as np

SHAPE_TABLE = "aritheia-shape-table-v1"
PRIMES = (5, 7, 11, 13, 17, 31, 61, 127, 251, 509, 521, 1021, 2039, 4093)
TILES = (8, 16, 32, 64, 128, 256, 512, 1024)
THIN = (1, 2, 3, 7, 8, 9, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097)



def _order(v):
    """A sort key for axis values of mixed types (a user operator may mix numbers and names in one axis)."""
    return (0, v, "") if isinstance(v, (int, float)) and not isinstance(v, bool) else (1, 0, str(v))

def boundary_values(cap: int, lo: int = 1) -> list[int]:
    values = {1, 2, 3}
    for k in range(1, 13):
        p = 2 ** k
        values |= {p - 1, p, p + 1}
    for tile in TILES:
        for mult in (1, 2, 3, 5):
            v = tile * mult
            values |= {v - 1, v, v + 1}
    values |= set(PRIMES)
    if lo <= 0:  # an axis that starts at 0 (padding, a roll, a trip count) includes 0
        values.add(0)
    return sorted(v for v in values if lo <= v <= cap)


def thin_values(cap: int, lo: int = 1) -> list[int]:
    return sorted(v for v in set(THIN) | {lo, min(cap, 4)} if lo <= v <= cap)


def powers_and_neighbours(lo: int, hi: int) -> list[int]:
    """1, 2, 3 and every power of two 2^k with 2^k - 1 and 2^k + 1, within [lo, hi] (and 0 when lo <= 0)."""
    values = {0, 1, 2, 3}
    k = 1
    while 2 ** k - 1 <= hi:
        values |= {2 ** k - 1, 2 ** k, 2 ** k + 1}
        k += 1
    return sorted(v for v in values if lo <= v <= hi)


def block_values(block: int, qs, rs, lo: int = 1) -> list[int]:
    """block * q + r for every q in qs and r in rs (at least lo), in increasing order."""
    return sorted({block * q + r for q in qs for r in rs if block * q + r >= lo})


def spread(values) -> list:
    """The values in bisection order: smallest, largest, then the middle of every remaining interval, level by level, so
    that every prefix spans the whole range."""
    v = sorted(set(values), key=_order)
    if len(v) <= 2:
        return v
    out, used, level = [v[0], v[-1]], {0, len(v) - 1}, [(0, len(v) - 1)]
    while level:
        nxt = []
        for lo, hi in level:
            if hi - lo > 1:
                mid = (lo + hi) // 2
                if mid not in used:
                    used.add(mid)
                    out.append(v[mid])
                nxt += [(lo, mid), (mid, hi)]
        level = nxt
    return out


def seed_for(*parts) -> int:
    h = hashlib.sha256("\0".join(str(p) for p in (SHAPE_TABLE,) + parts).encode()).digest()
    return int.from_bytes(h[:4], "little")


class Axes:
    """numeric: name -> (lo, cap); categorical: name -> list of values; base: the point at which
    one-factor sweeps hold the other axes."""

    def __init__(self, numeric=None, categorical=None, base=None, values=None):
        self.numeric = dict(numeric or {})
        self.categorical = dict(categorical or {})
        self.values = dict(values or {})  # explicit value lists override the boundary table
        self.base = dict(base or {})
        for name in self.numeric:  # without a base value: the middle one of the axis's values
            if name not in self.base:
                vals = self.full(name)
                self.base[name] = vals[len(vals) // 2]
        for name, vals in self.categorical.items():
            self.base.setdefault(name, vals[0])

    def full(self, name):
        """The axis's own value list, else the boundary table and the powers of two with their neighbours up to its cap."""
        if name in self.values:
            return list(self.values[name])
        lo, cap = self.numeric[name]
        return sorted(set(boundary_values(cap, lo)) | set(powers_and_neighbours(lo, cap)))

    def thin(self, name):
        if name in self.values:
            vals = list(self.values[name])
            return vals if len(vals) <= 8 else sorted(set(vals[:: max(1, len(vals) // 8)]) | {vals[0], vals[-1]})
        lo, cap = self.numeric[name]
        return thin_values(cap, lo)


PLAN_RANDOM = {"quick": 4, "standard": 16, "full": 64}  # random points per operator
PLAN_COVERING = {"quick": 0, "standard": 16, "full": 64}  # covering-design points per operator


def _key(point):
    return tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in point.items()))


def sweep(axes: Axes, level: str = "standard", seed=None):
    """The case plan (module docstring): a deterministic list of parameter dicts, without duplicates."""
    seen, out = set(), []

    def add(point):
        key = _key(point)
        if key not in seen:
            seen.add(key)
            out.append(dict(point))
            return True
        return False

    if not axes.numeric and axes.categorical:  # small purely categorical spaces: every combination
        combos = list(itertools.product(*axes.categorical.values()))
        if len(combos) <= 256:
            for vals in combos:
                add(dict(zip(axes.categorical, vals)))
            return out
    add(axes.base)
    for name, vals in axes.categorical.items():  # every categorical value at the base point
        for v in vals:
            add({**axes.base, name: v})
    # every value of every numeric axis, one axis at a time, the axes in turn, each axis in bisection order; seeded
    # random points over the whole ranges spread evenly among them
    orders = [spread(axes.full(name) if level != "quick" else axes.thin(name)) for name in axes.numeric]
    one = [{**axes.base, name: order[i]} for i in range(max((len(o) for o in orders), default=0))
           for name, order in zip(axes.numeric, orders) if i < len(order)]
    rnd = [r["params"] for r in random_points(axes, seed_for("plan", *axes.numeric) if seed is None else seed,
                                                PLAN_RANDOM.get(level, 0))] if axes.numeric else []
    every = max(1, len(one) // (len(rnd) + 1))
    for i, p in enumerate(one):
        add(p)
        if rnd and (i + 1) % every == 0:
            add(rnd.pop(0))
    for p in rnd:
        add(p)
    limit = PLAN_COVERING.get(level, 0)
    # a greedy covering design of every pair (every triple in full) of thinned numeric values and categorical values,
    # its first `limit` points
    domains = {n: axes.thin(n) for n in axes.numeric}
    domains.update({n: list(v) for n, v in axes.categorical.items()})
    names = list(domains)
    t = min(3 if level == "full" else 2, len(names))
    if t < 2 or not limit:
        return out
    uncovered = set()
    for combo in itertools.combinations(names, t):
        for vals in itertools.product(*(domains[n] for n in combo)):
            uncovered.add(tuple(zip(combo, vals)))
    rng = np.random.RandomState(seed_for("sweep", level, *names))
    added = 0
    while uncovered and added < limit:
        target = min(uncovered, key=lambda tv: tuple((n, _order(v)) for n, v in tv))  # deterministic pick (mixed types)
        point = dict(axes.base)
        point.update(dict(target))
        for n in names:  # fill the rest greedily
            if n in dict(target):
                continue
            best, best_gain = point[n], -1
            for v in domains[n]:
                trial = {**point, n: v}
                gain = sum(1 for combo in itertools.combinations(names, t)
                           if tuple((c, trial[c]) for c in combo) in uncovered) if len(uncovered) < 20000 else int(rng.rand() * 10)
                if gain > best_gain:
                    best, best_gain = v, gain
            point[n] = best
        for combo in itertools.combinations(names, t):
            uncovered.discard(tuple((c, point[c]) for c in combo))
        added += add(point)
    return out


def interleave(first, second):
    """Both lists merged in proportion, starting with the first, without duplicates: the points of the second spread
    evenly through those of the first."""
    out, seen, i, j = [], set(), 0, 0
    while i < len(first) or j < len(second):
        if j >= len(second) or (i < len(first) and i * len(second) <= j * len(first)):
            p, i = first[i], i + 1
        else:
            p, j = second[j], j + 1
        k = _key(p)
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def rotate(points, *keys):
    """The points reordered so that consecutive points step through the groups of keys[0] in turn, within each of them
    through the groups of keys[1], and so on; inside the smallest groups the points keep their order."""
    if not keys or len(points) <= 1:
        return list(points)
    groups = {}
    for p in points:
        groups.setdefault(keys[0](p), []).append(p)
    lists = [rotate(groups[g], *keys[1:]) for g in sorted(groups)]
    return [lst[i] for i in range(max(len(lst) for lst in lists)) for lst in lists if i < len(lst)]


def grid(axes: Axes, spec):
    """Full product (others at the base point): the dense scan of an operator that declares a grid. spec is a dict
    axis -> values, or a sequence of axis names (each through its full value list)."""
    if isinstance(spec, dict):
        names, domains = list(spec), [list(v) for v in spec.values()]
    else:
        names = list(spec)
        domains = [axes.full(n) if n in axes.numeric else list(axes.categorical[n]) for n in names]
    return [{**axes.base, **dict(zip(names, vals))} for vals in itertools.product(*domains)]


def random_points(axes: Axes, seed: int, count: int, start: int = 0):
    """Seeded, replayable draws: point i depends only on (seed, i, axis names)."""
    out = []
    for i in range(start, start + count):
        rng = np.random.RandomState(seed_for("random", seed, i, *sorted(axes.numeric), *sorted(axes.categorical)))
        point = {}
        for name, (lo, cap) in axes.numeric.items():
            if name in axes.values or rng.rand() < 0.5:
                vals = axes.full(name)
                point[name] = int(vals[rng.randint(len(vals))])
            else:
                low = max(lo, 1)  # log-uniform from 1 (0, where the axis has it, comes from the table)
                point[name] = int(min(cap, max(lo, round(math.exp(rng.uniform(math.log(low), math.log(max(cap, low))))))))
        for name, vals in axes.categorical.items():
            point[name] = vals[rng.randint(len(vals))]
        out.append({"index": i, "params": point})
    return out


# --------------------------------------------------------------------- shrinking
def shrink(params: dict, axes: Axes, still_fails, max_passes: int = 3, budget=None):
    """Greedy, deterministic: for each numeric axis try boundary values below the current one,
    smallest first, and keep the first that still fails; repeat until nothing changes. Returns the
    minimal failing params and the trace. `still_fails(params) -> bool` re-runs the case."""
    current, trace = dict(params), []
    for _ in range(max_passes):
        changed = False
        for name in axes.numeric:
            candidates = [v for v in axes.full(name) if v < current[name]]
            for v in candidates:
                trial = {**current, name: v}
                if budget is not None and not budget(trial):
                    continue
                failed = still_fails(trial)
                trace.append({"params": trial, "fails": bool(failed)})
                if failed:
                    current, changed = trial, True
                    break
        if not changed:
            break
    return current, trace


# --------------------------------------------------------------------- attribution
def _specificity(axes: Axes, text: str, fn) -> float:
    """Fraction of the axis's value domain on which the predicate holds (smaller = more specific)."""
    name = text.split()[0] if not text.startswith("1 <=") else text.split()[2]
    if name in axes.numeric:
        lo, cap = axes.numeric[name]
        domain = boundary_values(max(cap, 4097), lo)  # the generic table, not an operator's short value list
        return sum(1 for v in domain if fn({name: v})) / max(1, len(domain))
    if name in axes.categorical:
        return 1 / max(1, len(axes.categorical[name]))
    return 1.0


def _predicates(axes: Axes, points):
    preds = []
    for name in axes.numeric:
        values = sorted({p[name] for p in points}, key=_order)
        if len(values) < 2:
            continue
        preds.append((f"{name} == 1", lambda p, n=name: p[n] == 1))
        for t in (1, 2, 3, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            preds.append((f"{name} > {t}", lambda p, n=name, t=t: p[n] > t))
            preds.append((f"{name} >= {t}", lambda p, n=name, t=t: p[n] >= t))
            preds.append((f"{name} <= {t}", lambda p, n=name, t=t: p[n] <= t))
        for b in TILES:
            preds.append((f"{name} % {b} == 0", lambda p, n=name, b=b: p[n] % b == 0))
            preds.append((f"{name} % {b} != 0", lambda p, n=name, b=b: p[n] % b != 0))
            if b >= 128:  # a small remainder: below an eighth, a quarter or a half of the tile, or below 64
                for r in sorted({b // 8 - 1, b // 4 - 1, b // 2 - 1, 63}):
                    preds.append((f"1 <= {name} % {b} <= {r}", lambda p, n=name, b=b, r=r: 1 <= p[n] % b <= r))
        preds.append((f"{name} is prime", lambda p, n=name: p[n] in PRIMES))
    for name, vals in axes.categorical.items():
        for v in vals:
            preds.append((f"{name} == {v}", lambda p, n=name, v=v: p[n] == v))
    return preds


def attribute(axes: Axes, results):
    """results: list of (params, failed: bool). Greedy conjunction of shape predicates that holds
    for every failing case and excludes as many passing cases as possible; plus per-axis tallies."""
    fails = [p for p, f in results if f]
    passes = [p for p, f in results if not f]
    if not fails:
        return {"failures": 0}
    preds = [(text, f) for text, f in _predicates(axes, [p for p, _ in results]) if all(f(p) for p in fails)]
    chosen, remaining = [], list(passes)
    while remaining and preds:
        # most passing cases excluded; ties go to the most specific predicate (narrowest claim consistent with the data)
        best = max(preds, key=lambda tf: (sum(1 for p in remaining if not tf[1](p)), -_specificity(axes, tf[0], tf[1])))
        removed = sum(1 for p in remaining if not best[1](p))
        if removed == 0:
            break
        chosen.append(best)
        remaining = [p for p in remaining if best[1](p)]
        preds = [x for x in preds if x[0] != best[0]]
    # drop predicates that became redundant
    for c in list(chosen):
        rest = [x for x in chosen if x is not c]
        if [p for p in passes if all(f(p) for _, f in rest)] == [p for p in passes if all(f(p) for _, f in chosen)]:
            chosen = rest
    tallies = {}
    for name in list(axes.numeric) + list(axes.categorical):
        by = {}
        for p, f in results:
            row = by.setdefault(str(p[name]), [0, 0])
            row[0 if f else 1] += 1
        tallies[name] = {v: {"failed": a, "passed": b} for v, (a, b) in sorted(by.items(), key=lambda kv: (-kv[1][0], _order(kv[0])))
                         if a}
    return {"failures": len(fails), "cases": len(results),
            "condition": " and ".join(t for t, _ in chosen) or "(no shape predicate separates the failures)",
            "passing_cases_also_matching": len(remaining), "exact_separation": not remaining,
            "values_seen_in_failures": tallies}
