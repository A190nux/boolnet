"""
recheck.py — earlier conclusions, tested again (README Step 43)
===============================================================

After Step 42, a look back over the project claimed that some conclusions
don't hold, that some details were missed, and that a few new ideas look
promising. This file tests those claims on seeds no earlier step used, each
against a rule fixed before its first run.

    python3 recheck.py A G          run parts A and G, save their rows, print the tables
    python3 recheck.py --show B     print part B's tables from its saved rows
    python3 recheck.py --try 6 B    run 6 of part B's jobs as a check, save nothing

Every run becomes one JSON row in results/step43/<part>.jsonl, and every
table is made from those rows. Parts B, E, F, H and J compare runs at equal time:
each job runs all its versions on one pinned core, and nothing else should
run on the machine meanwhile.

The library does not change. The variants of the search tried here are
switched in for one run at a time by variant():

  row masks       in place of the scoring weight w (Step 42). Where few rows
                  should be 1 and many should be 0, the many are ANDed with
                  random row masks, each keeping about half of them, and one
                  mask is dropped per stage. Every score is a plain count.
  removals        a random flip of a kick takes a literal out when `bits`
                  fresh random bits are all 1 (1 bit: half of the flips) and
                  adds one otherwise. The normal kick draws from all weight
                  slots, and most of those are empty, so it mostly adds.
  least gain      a rewrite counts only if it removes at least g errors.
  no reuse        every hidden neuron has one possible reader (NoReuse).

Parts A-G test the claims; their rules were committed before their first
run. Parts H, I and J test what those runs turned up, again on fresh data and
with their rules committed before their own first run.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from contextlib import contextmanager
from multiprocessing import Pool, Queue

import search
import tasks
from baselines import DecisionTree, MajorityLabel, NearestNeighbour, RuleList
from bool_net import (DEFAULT_DENSITY, BooleanNetwork, PackedData, all_inputs, compute_loss,
                      train, train_with_restarts)
from circuits import Circuit
from datasets import MONKS_ARITIES, MONKS_CONCEPTS, load_monks

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "step43")


# ─────────────────────────────────────────────────────────────────────────────
# The search variants
# ─────────────────────────────────────────────────────────────────────────────

LIBRARY = {name: getattr(search, name) for name in
           ("_weighted_climb", "_kick", "_step_update", "_neuron_job", "USE_NUMPY")}
_row_bits = random.Random(0)         # the row masks' random bits; reseeded for every run


def masked_climb(lits, P, N, full, forbid, arr=None, use_w=True, start=(), stages=None):
    """search._weighted_climb with random row masks in place of w: the climb
    starts on N & r1 & ... & rk (about |N| / 2^k rows, k the whole number of
    halvings that bring N down to P's size), drops one mask per stage and
    ends on all of N. Each stage is the library's plain climb. RuleList's
    tightening stages, where a wrong 1 costs 2, 4 or 8 right ones, thin P
    instead. Returns the best true gain at the end of a stage, as there."""
    def thinned(rows, k):
        out = [rows]
        for _ in range(k):
            out.append(out[-1] & _row_bits.getrandbits(full.bit_length()))
        return out

    if stages is None:
        k = max(1, N.bit_count() // P.bit_count()).bit_length() - 1 if use_w and P else 0
        stages = [(P, rows) for rows in reversed(thinned(N, k))]
    else:
        stages = [(thinned(P, cost.bit_length() - 1)[-1], N) for _, cost in stages]
    mask, best = tuple(start), None
    for ones, zeros in stages:
        mask, _ = LIBRARY["_weighted_climb"](lits, ones, zeros, full, forbid, arr, start=mask,
                                             stages=[(1, 1)])
        v = search._mask_value(lits, mask, full, True)
        gain = (P & v).bit_count() - (N & v).bit_count()
        if best is None or gain > best[1]:
            best = mask, gain
    return best


def set_weights(net):
    return ([('layer', k, i, j) for k, layer in enumerate(net.layers)
             for j, req in enumerate(layer.reqs()) for i in req]
            + [('out', j) for j, w in enumerate(net.out_w) if w])


def removal_kick(bits, silent_pd=None):
    """A kick whose flips remove a random set weight when `bits` random bits
    are all 1, and otherwise add a random safe one (nothing left to add: that
    flip is skipped). silent_pd: take out only weights whose removal changes
    no output row there (none left: add)."""
    def kick(net, rng, wids, n, draw='lazy'):
        on = set_weights(net)
        taken = set(on)              # not to be added again within this kick
        while n > 0:
            w = None
            if rng.getrandbits(bits) == (1 << bits) - 1:
                before = None if silent_pd is None else net.forward_packed(silent_pd)
                while on and w is None:
                    i = rng.randrange(len(on))
                    on[i], on[-1] = on[-1], on[i]
                    w = on.pop()
                    net.flip_weight(w)
                    if before is not None and net.forward_packed(silent_pd) != before:
                        net.flip_weight(w)
                        w = None
            tried = set()
            while w is None and len(tried) < len(wids):
                w = wids[rng.randrange(len(wids))]
                tried.add(w)
                if w in taken or not net.is_safe_flip(w):
                    w = None
                else:
                    net.flip_weight(w)
                    taken.add(w)
            n -= 1
    return kick


class NoReuse(Circuit):
    """An all-AND Circuit in which every hidden neuron has one possible
    reader: a layer's neurons are split into equal blocks, one per neuron of
    the next layer (as Step 28's trees do for BooleanNetwork)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        for w in set_weights(self):
            if not self.allowed(w):
                self.flip_weight(w)

    def allowed(self, wid):
        if wid[0] == 'out' or wid[1] == 0:
            return True
        _, k, i, j = wid
        m = self.layer_widths[k - 1]
        return (i % m) * self.layer_widths[k] // m == j

    def is_safe_flip(self, wid):
        return self.allowed(wid) and super().is_safe_flip(wid)


def _neuron_job_no_reuse(step_in, k, j):
    """A literal the neuron may not read becomes the constant that changes
    nothing, so the climb never adds it."""
    job = LIBRARY["_neuron_job"](step_in, k, j)
    if job is None or k in (0, 'out'):
        return job
    net = step_in.ctx.net
    return ([lit if net.allowed(('layer', k, i, j)) else step_in.full
             for i, lit in enumerate(job[0])],) + job[1:]


@contextmanager
def variant(climb='w', removals=0, silent_pd=None, gain=1, no_reuse=False):
    """The library's search with the named changes, for the time of the
    block. climb: 'w' or 'masks'; removals: bits of removal_kick (0: the
    normal kick); gain: least errors a rewrite must remove."""
    before = {name: getattr(search, name) for name in LIBRARY}
    if climb == 'masks':
        search._weighted_climb = masked_climb
    if removals:
        search._kick = removal_kick(removals, silent_pd)
    if gain > 1:
        search._step_update = lambda net, pd, loss, *a, **kw: LIBRARY["_step_update"](
            net, pd, loss - (gain - 1), *a, **kw)
    if no_reuse:
        search._neuron_job, search.USE_NUMPY = _neuron_job_no_reuse, False
    try:
        yield
    finally:
        for name, value in before.items():
            setattr(search, name, value)


# ─────────────────────────────────────────────────────────────────────────────
# One run, and what is measured on it
# ─────────────────────────────────────────────────────────────────────────────

def ands(widths):
    return [('and', w, False) for w in widths]


def pct(net, pd):
    """Accuracy in percent on packed rows."""
    return round(100 * (1 - (net.forward_packed(pd) ^ pd.y_mask).bit_count() / pd.n_rows), 4)


def rewrites(n, widths, pd, seed, steps=None, secs=None, density=DEFAULT_DENSITY, climb='w',
             removals=0, silent=False, gain=1, make=Circuit, **opts):
    """(net, row) of one rewrite_search run with the settings used since
    Step 36: kick 4, patience 100."""
    net = make(n, ands(widths), seed=seed, density=density)
    _row_bits.seed(seed)
    with variant(climb, removals, pd if silent else None, gain, make is NoReuse):
        r = search.rewrite_search(net, pd, max_steps=steps or 10 ** 9, max_time=secs, seed=seed,
                                  kick=4, patience=100, **opts)
    return net, {"widths": list(widths), "seed": seed, "fit": r["fit"], "steps": r["steps"],
                 "secs": round(r["fit_s"] or r["time_s"], 3), "errors": r["best"],
                 "train": pct(net, pd)}


def prune(net, pd):
    """Step 13's rule: while some set weight can go without adding a
    training error, take out the best one."""
    while True:
        deltas = search.flip_deltas(net, pd, search.errors_mask(net, pd))
        free = [(deltas.get(w, 0), i, w) for i, w in enumerate(set_weights(net))
                if deltas.get(w, 0) <= 0]
        if not free:
            return net.complexity()
        net.flip_weight(min(free)[2])


def flat_rules(net):
    """The AND rules a one- or two-layer all-AND net is an OR of, as sets of
    (input, value). Contradictions and rules covered by a shorter one are
    left out."""
    n = net.n_inputs
    first = [frozenset((i, 1) if i < n else (i - n, 0) for i in r) for r in net.layers[0].reqs()]
    contradicts = lambda t: any((i, 1 - v) in t for i, v in t)
    shortest = lambda ts: {t for t in ts if not any(o < t for o in ts)}
    out = set()
    if len(net.layers) == 1:
        out = {first[j] for j, w in enumerate(net.out_w) if w}
    for j, req in enumerate(net.layers[1].reqs() if len(net.layers) == 2 else ()):
        if not net.out_w[j]:
            continue
        terms = {frozenset()}
        for i in req:
            m = len(first)
            choices = ([first[i]] if i < m
                       else [frozenset([(a, 1 - v)]) for a, v in first[i - m]])
            terms = shortest({t | c for t in terms for c in choices if not contradicts(t | c)})
        out |= terms
    return sorted(shortest({t for t in out if not contradicts(t)}), key=sorted)


def rules_value(rules, pd):
    n, out = len(pd.x_masks), 0
    for r in rules:
        out |= search._mask_value(pd.aug_masks, [i if v else i + n for i, v in r], pd.full, True)
    return out


def make_task(spec, seed, n_test=5000):
    """(train, test) of a synthetic task: ('mux', k, rows), ('teacher' or
    'complement', inputs, widths, rows) or ('two-layer', terms, reads,
    literals, inputs, rows)."""
    if spec[0] == 'mux':
        _, k, rows = spec
        return tasks.multiplexer(k, rows, min(n_test, 2 ** (k + 2 ** k) - rows), seed=seed)
    if spec[0] == 'two-layer':
        _, terms, reads, literals, n, rows = spec
        return tasks.two_layer_task(rows, n_test, seed=seed, n=n, terms=terms, reads=reads,
                                    literals=literals)[:2]
    make = tasks.teacher_task if spec[0] == 'teacher' else tasks.complement_teacher_task
    _, n, widths, rows = spec
    return make(n, list(widths), rows, n_test, seed=seed)[:2]


def flipped(data):
    return {x: 1 - y for x, y in data.items()}


def monk(p):
    """(train, official test, unseen test rows) packed, plus the training dict."""
    tr, te = load_monks(p)
    unseen = {x: y for x, y in te.items() if x not in tr}
    return PackedData(tr), PackedData(te), PackedData(unseen), tr


def mislabelled(p):
    """The training rows of MONK's problem p whose label its rule contradicts."""
    starts = [sum(MONKS_ARITIES[:i]) for i in range(7)]
    raw = lambda x: [x[a:b].index(1) + 1 for a, b in zip(starts, starts[1:])]
    return {x: y for x, y in load_monks(p)[0].items() if MONKS_CONCEPTS[p](raw(x)) != y}


def monk_split(t, rule=None):
    """A random training set of 169 of the 432 MONK's inputs, and the rest,
    under MONK-2's rule or one of COUNT_RULES."""
    rows = sorted(load_monks(2)[1].items())
    random.Random(7000 + t).shuffle(rows)
    if rule:
        rows = [(x, int(COUNT_RULES[rule](first_values(x)))) for x, _ in rows]
    return dict(rows[:169]), dict(rows[169:])


def first_values(x):
    """How many of the six attributes take their first value."""
    pos = [sum(MONKS_ARITIES[:i]) for i in range(6)]
    return sum(x[p] for p in pos)


COUNT_RULES = {"exactly 1": lambda c: c == 1, "exactly 3": lambda c: c == 3,
               "at least 2": lambda c: c >= 2, "at least 3": lambda c: c >= 3,
               "odd": lambda c: c % 2 == 1}


# ─────────────────────────────────────────────────────────────────────────────
# Statistics and printing
# ─────────────────────────────────────────────────────────────────────────────

def mse(xs):
    """(mean, standard error)."""
    xs = list(xs)
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, float('nan')
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def pm(xs, digits=2):
    xs = list(xs)
    if not xs:
        return "—"
    m, se = mse(xs)
    return f"{m:.{digits}f} ± {se:.{digits}f}"


def clear(diffs):
    """+1 or -1 if the mean difference is at least 2 standard errors from 0."""
    m, se = mse(diffs)
    return 0 if m == 0 or not abs(m) >= 2 * se else 1 if m > 0 else -1


def fisher(a, n, b, m):
    """Two-sided Fisher exact p: a of n against b of m."""
    k = a + b
    p = [math.comb(n, x) * math.comb(m, k - x) / math.comb(n + m, k)
         for x in range(max(0, k - m), min(n, k) + 1)]
    p0 = p[a - max(0, k - m)]
    return min(1.0, sum(x for x in p if x <= p0 * (1 + 1e-9)))


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def groups(rows, *keys):
    out = {}
    for r in rows:
        key = tuple(tuple(r[k]) if isinstance(r[k], list) else r[k] for k in keys)
        out.setdefault(key if len(keys) > 1 else key[0], []).append(r)
    return out


def fits(rows):
    return sum(r["fit"] for r in rows)


def verdict(claim, ok, why=""):
    word = {True: "CONFIRMED", False: "NOT CONFIRMED"}.get(ok, str(ok))
    print(f"  => {claim}: {word}" + (f" ({why})" if why else ""))


# ─────────────────────────────────────────────────────────────────────────────
# A. Exact checks
# ─────────────────────────────────────────────────────────────────────────────

TEACHER_SEEDS = [*range(12), *range(100, 104), *range(200, 216)]     # all that Steps 36-42 used


def a_teacher(n, widths, seed):
    net = tasks.make_teacher(n, list(widths), seed=seed)
    m = net.layer_widths[0]
    rules = flat_rules(net)
    pd = PackedData(tasks.random_rows(n, 5000, seed=seed))
    return [{"claim": "A1", "inputs": n, "widths": list(widths), "seed": seed,
             "complemented": sum(i >= m for r in net.layers[1].reqs() for i in r),
             "rules": len(rules), "literals": [len(r) for r in rules],
             "wrong": (rules_value(rules, pd) ^ net.forward_packed(pd)).bit_count()}]


def a_parity(n, seed):
    data, out = {x: sum(x) % 2 for x in all_inputs(n)}, []
    for width in (2 ** (n - 1), 2 ** n):
        _, row = rewrites(n, [width], PackedData(data), seed, steps=20000)
        row.update(claim="A2", trainer="rewrites", inputs=n)
        out.append(row)
    if n <= 3:                      # and with the documented flip trainer
        net = train_with_restarts(n, [2 ** (n - 1)], data, max_steps=500, n_restarts=10,
                                  verbose=False, seed=seed)
        out.append({"claim": "A2", "trainer": "train_with_restarts", "inputs": n, "seed": seed,
                    "widths": [2 ** (n - 1)], "fit": compute_loss(net, data) == 0})
    return out


def a_parity_built(n):
    """The same layer set by hand: one neuron per odd row, reading all of it."""
    pd = PackedData({x: sum(x) % 2 for x in all_inputs(n)})
    odd = [x for x in all_inputs(n) if sum(x) % 2]
    net = Circuit(n, ands([len(odd)]))
    net.layers[0].W = ([[x[i] for x in odd] for i in range(n)]
                       + [[1 - x[i] for x in odd] for i in range(n)])
    net.out_w = [1] * len(odd)
    return [{"claim": "A2", "trainer": "by hand", "inputs": n, "widths": [2 ** (n - 1)],
             "fit": net.forward_packed(pd) == pd.y_mask}]


def a_density(seed):
    net = Circuit(512, ands([32, 16]), seed=seed)
    counts = [len(r) for r in net.layers[0].reqs()]
    pd = PackedData(tasks.random_rows(512, 4000, seed=seed))
    alive = sum(search._mask_value(pd.aug_masks, r, pd.full, True) != 0
                for r in net.layers[0].reqs())
    return [{"claim": "A3", "seed": seed, "literals": sum(counts) / len(counts), "ever 1": alive}]


def a_overlap(p):
    tr, te = load_monks(p)
    return [{"claim": "A4", "problem": p, "train": len(tr), "test": len(te),
             "shared": sum(x in tr for x in te)}]


def _random_net(seed, kinds=None, depth=None):
    rng = random.Random(seed)
    n = rng.randint(4, 7)
    depth = depth or rng.randint(1, 4)
    kinds = kinds or [rng.choice(('and', 'and', 'or')) for _ in range(depth)]
    net = tasks.sparse_net(n, [rng.randint(2, 7) for _ in range(depth)], fanin=rng.randint(1, 3),
                           seed=seed, kinds=kinds)
    net.out_w = [int(rng.random() < 0.8) for _ in net.out_w]
    return net, PackedData({x: rng.getrandbits(1) for x in all_inputs(n)})


def a_backward(seed):
    net, pd = _random_net(seed)
    sens = net.neuron_sensitivities(pd)[0] != search.brute_sensitivities(net, pd)
    got = {w: d for w, d in net.backward_packed(pd).items() if d}
    return [{"claim": "A5", "seed": seed, "depth": len(net.layers), "neurons wrong": int(sens),
             "weights wrong": int(got != net.backward_packed_bruteforce(pd)),
             "weights": len(list(net.all_weight_ids()))}]


def a_demorgan(seed):
    """An interior OR layer against its AND twin: swap the polarity the layer
    reads, and the polarity in which the next layer reads it."""
    net, pd = _random_net(seed, ['and', 'or', 'and'], 3)
    twin = Circuit(net.n_inputs, ands(net.layer_widths), seed=0)
    for k, layer in enumerate(net.layers):
        half = layer.input_width // 2
        rows = [list(r) for r in layer.W]
        twin.layers[k].W = rows if k == 0 else rows[half:] + rows[:half]
    twin.out_w = list(net.out_w)
    same = (net.forward_packed(pd) == twin.forward_packed(pd)
            and net.neuron_sensitivities(pd)[0] == twin.neuron_sensitivities(pd)[0])
    return [{"claim": "A6", "seed": seed, "check": "or = and twin", "wrong": int(not same)}]


def a_positive(seed):
    """A second layer that reads the first only positively, against one layer."""
    net, pd = _random_net(seed, ['and', 'and'], 2)
    m = net.layer_widths[0]
    rows = [list(r) for r in net.layers[1].W]
    net.layers[1].W = [[a | b for a, b in zip(rows[i], rows[i + m])] for i in range(m)] + \
                      [[0] * net.layer_widths[1] for _ in range(m)]
    rules = flat_rules(net)
    return [{"claim": "A6", "seed": seed, "check": "positive reads = one layer",
             "wrong": int(rules_value(rules, pd) != net.forward_packed(pd)
                          or len(rules) > sum(net.out_w))}]


def a_lazy(seed):
    """Which pairs of weights 20,000 kicks of 2 flips hit, drawn both ways
    from one fixed state."""
    net = Circuit(4, ands([3, 2]), seed=1, density=0.3)
    wids, state, out = list(net.all_weight_ids()), net.get_state(), []
    for draw in ("lazy", "shuffle"):
        rng, pairs, base = random.Random(f"{draw}{seed}"), Counter(), set(set_weights(net))
        t = time.perf_counter()
        for _ in range(20000):
            LIBRARY["_kick"](net, rng, wids, 2, draw)
            pairs[tuple(sorted(wids.index(w) for w in base ^ set(set_weights(net))))] += 1
            net.set_state(state)
        out.append({"claim": "A7", "draw": draw, "seed": seed, "secs": time.perf_counter() - t,
                    "pairs": [[*k, v] for k, v in sorted(pairs.items())]})
    return out


def jobs_a():
    return ([(a_teacher, n, w, s) for n in (64, 128, 256) for w in ((16, 8), (32, 16))
             for s in TEACHER_SEEDS]
            + [(a_parity, n, s) for n in range(6, 1, -1) for s in range(400, 420)]
            + [(a_parity_built, n) for n in range(2, 9)]
            + [(a_density, s) for s in range(400, 420)] + [(a_overlap, p) for p in (1, 2, 3)]
            + [(f, s) for f in (a_backward, a_demorgan, a_positive) for s in range(400, 700)]
            + [(a_lazy, s) for s in range(10)]), []


def show_a(rows):
    by = groups(rows, "claim")
    print("\n  A1. The teachers of Steps 36-42 as flat lists of AND rules")
    counted = {}
    for (n, w), g in sorted(groups(by["A1"], "inputs", "widths").items()):
        lits = [x for r in g for x in r["literals"]]
        counts = [r["rules"] for r in g]
        counted.setdefault(w, []).extend(counts)
        print(f"    {n:4d} inputs {str(list(w)):9s} {len(g)} teachers: {min(counts)}-{max(counts)}"
              f" rules of {min(lits)}-{max(lits)} literals; complemented reads"
              f" {sum(r['complemented'] for r in g)}; rows where the list differs"
              f" {sum(r['wrong'] for r in g)} of {5000 * len(g)}")
    verdict("A1 the teachers are one-layer rule lists",
            not any(r["wrong"] or r["complemented"] for r in by["A1"]))
    spans = {w: (min(c), max(c)) for w, c in counted.items()}
    verdict("A1 of 7-8 rules ([16,8]) and 13-16 rules ([32,16])",
            all(lo <= spans[w][0] and spans[w][1] <= hi
                for w, lo, hi in (((16, 8), 7, 8), ((32, 16), 13, 16))),
            "found {}-{} and {}-{}".format(*spans[16, 8], *spans[32, 16]))
    print("\n  A2. Parity with one layer of 2^(n-1) neurons or twice that, all 2^n rows, 20 seeds")
    fit = {}
    for (trainer, n, w), g in sorted(groups(by["A2"], "trainer", "inputs", "widths").items()):
        if trainer == "by hand":
            fit[n] = fits(g)
            continue
        fit[trainer, n, w[0]] = fits(g)
        steps = [r["steps"] for r in g if r["fit"] and "steps" in r]
        print(f"    n = {n}, {str(list(w)):5s} {trainer:20s} exact in {fits(g)}/{len(g)}"
              + (f", median {median(steps)} steps" if steps else ""))
    print(f"    built by hand, [2^(n-1)]: exact for n = {', '.join(str(n) for n in range(2, 9) if fit[n])}")
    least = {n: fit["rewrites", n, 2 ** (n - 1)] for n in range(2, 7)}
    verdict("A2 one layer learns XOR", least[2] >= 19)
    verdict("A2 and parity up to 6 bits, with the fewest neurons it needs", all(least.values()))
    m, se = mse(r["literals"] for r in by["A3"])
    print(f"\n  A3. 512 inputs, density 0.05: {m:.2f} ± {se:.2f} literals per first-layer neuron;"
          f" {sum(r['ever 1'] for r in by['A3'])} of {32 * len(by['A3'])} neurons are ever 1")
    verdict("A3 about 26 literals, not 51", abs(m - 25.6) <= 0.5)
    print("\n  A4. MONK's test rows that are also training rows: "
          + ", ".join(f"MONK-{r['problem']} {r['shared']}/{r['test']} ="
                      f" {100 * r['shared'] / r['test']:.0f}%"
                      for r in sorted(by["A4"], key=lambda r: r["problem"])))
    verdict("A4 39% on MONK-2", [round(100 * r["shared"] / r["test"]) for r in by["A4"]
                                if r["problem"] == 2] == [39])
    bad = sum(r["neurons wrong"] + r["weights wrong"] for r in by["A5"])
    print(f"\n  A5. Backward pass against brute force: {bad} of {len(by['A5'])} random circuits"
          f" differ ({sum(r['weights'] for r in by['A5'])} weights, 1-4 layers, AND and OR)")
    verdict("A5 the backward pass is exact", bad == 0)
    print()
    ok = True
    for check, g in groups(by["A6"], "check").items():
        ok &= not any(r["wrong"] for r in g)
        print(f"  A6. {check}: {sum(r['wrong'] for r in g)} of {len(g)} random circuits differ")
    verdict("A6 the De Morgan theorem, and positive reads collapse", ok)
    count = {d: Counter() for d in ("lazy", "shuffle")}
    for r in by["A7"]:
        for a, b, v in r["pairs"]:
            count[r["draw"]][a, b] += v
    keys = set(count["lazy"]) | set(count["shuffle"])
    chi = sum((count["lazy"][k] - count["shuffle"][k]) ** 2
              / (count["lazy"][k] + count["shuffle"][k]) for k in keys)
    df = len(keys) - 1
    z = ((chi / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    p = 0.5 * math.erfc(z / math.sqrt(2))
    print(f"\n  A7. Lazy against shuffled kicks: chi-square {chi:.0f} on {df} degrees of freedom,"
          f" p = {p:.2f} ({sum(count['lazy'].values())} kicks each, {len(keys)} pairs of weights)")
    verdict("A7 lazy kicks draw from the same distribution", p > 0.01)


# ─────────────────────────────────────────────────────────────────────────────
# B. One layer against two, on every task used since Step 36
# ─────────────────────────────────────────────────────────────────────────────

B_SECS, B_SEEDS, B_MUX_SECS = 60, range(400, 408), 120
B_TASKS = {                  # name: (task, the two layers used so far, one layer)
    "11-mux, 256 rows": (("mux", 3, 256), [16, 8], [16]),
    "20-mux, 2,000 rows": (("mux", 4, 2000), [32, 16], [32]),
    "20-mux, 8,000 rows": (("mux", 4, 8000), [32, 16], [32]),
    "37-mux, 8,000 rows": (("mux", 5, 8000), [64, 32], [64]),
    "37-mux, 32,000 rows": (("mux", 5, 32000), [64, 32], [64]),
    "teacher 64 [16,8], 1,000 rows": (("teacher", 64, (16, 8), 1000), [32, 16], [32]),
    "teacher 64 [16,8]": (("teacher", 64, (16, 8), 4000), [32, 16], [32]),
    "teacher 64 [32,16]": (("teacher", 64, (32, 16), 4000), [32, 16], [32]),
    "teacher 128 [16,8]": (("teacher", 128, (16, 8), 4000), [32, 16], [32]),
    "teacher 128 [32,16]": (("teacher", 128, (32, 16), 4000), [32, 16], [32]),
    "teacher 256 [16,8]": (("teacher", 256, (16, 8), 4000), [32, 16], [32]),
    "teacher 256 [32,16]": (("teacher", 256, (32, 16), 4000), [32, 16], [32]),
    "complement 128 [32,16]": (("complement", 128, (32, 16), 4000), [32, 16], [64]),
    "two-layer 64": (("two-layer", 4, 6, 2, 64, 4000), [32, 16], [256]),
}
B_PAST_128 = ("teacher 128 [32,16]", "teacher 256 [16,8]", "teacher 256 [32,16]")


def rotated(xs, by):
    xs = list(xs)
    return xs[by % len(xs):] + xs[:by % len(xs)]


def b_shapes(claim, name, shapes, secs, seed):
    """All shapes of one task and seed, one after the other on one core."""
    tr, te = make_task(B_TASKS[name][0], seed)
    pd, pt, out = PackedData(tr), PackedData(te), []
    for widths in rotated(shapes, seed):
        net, row = rewrites(len(pd.x_masks), widths, pd, seed, secs=secs)
        row.update(claim=claim, task=name, test=pct(net, pt))
        out.append(row)
    return out


def jobs_b():
    grid = [[32], [64], [32, 16], [64, 32]]
    return [], ([(b_shapes, "B3", "37-mux, 8,000 rows", grid, B_MUX_SECS, s) for s in B_SEEDS]
                + [(b_shapes, "B1", name, list(shapes), B_SECS, s)
                   for name, (_, *shapes) in reversed(B_TASKS.items()) for s in B_SEEDS])


def show_b(rows):
    by = groups(rows, "claim")
    print(f"\n  B1. {B_SECS} s a run, {len(B_SEEDS)} seeds, plain rewrites")
    print(f"    {'task':31s} {'two layers':>10s} {'fit':>5s} {'test %':>13s} {'s to fit':>8s}"
          f"   {'one layer':>9s} {'fit':>5s} {'test %':>13s} {'s to fit':>8s}   one - two, paired")
    enough, better = [], {}
    for name, (_, two, one) in B_TASKS.items():
        g = groups([r for r in by["B1"] if r["task"] == name], "widths")
        a, b = (sorted(g[tuple(w)], key=lambda r: r["seed"]) for w in (two, one))
        diff = [y["test"] - x["test"] for x, y in zip(a, b)]
        cell = lambda w, rs: (f"{str(w):>10s} {fits(rs)}/{len(rs)} {pm([r['test'] for r in rs]):>14s}"
                              f" {median([r['secs'] for r in rs if r['fit']]) or '—':>8}")
        print(f"    {name:31s} {cell(two, a)}   {cell(one, b)}   {pm(diff)}")
        if fits(b) >= fits(a) and clear(diff) >= 0:
            enough.append(name)
        better[name] = clear(diff) > 0
    verdict("B1 most tasks since Step 36 don't need a second layer", len(enough) > len(B_TASKS) / 2,
            f"one layer is enough on {len(enough)} of {len(B_TASKS)}")
    verdict("B2 one layer is clearly better on all three teachers past 128 inputs",
            all(better[t] for t in B_PAST_128))
    print(f"\n  B3. 37-mux, 8,000 rows: width against depth, {B_MUX_SECS} s a run")
    g = groups(by["B3"], "widths")
    mid = {}
    for w in ((32,), (64,), (32, 16), (64, 32)):
        rs = g[w]
        mid[w] = median([r["secs"] for r in rs if r["fit"]])
        print(f"    {str(list(w)):9s} fit {fits(rs)}/{len(rs)}  test {pm([r['test'] for r in rs]):>14s}"
              f"  median seconds to fit {mid[w] or '—'}")
    a, b = g[64,], g[64, 32]
    verdict("B3 on 37-mux the width helped, not the second layer",
            fits(a) >= fits(b) and mid[64,] is not None
            and (mid[64, 32] is None or mid[64,] < mid[64, 32]))


# ─────────────────────────────────────────────────────────────────────────────
# C. MONK's problems
# ─────────────────────────────────────────────────────────────────────────────

C_STEPS = 12000
C_SPLITS = range(40)
C_SHAPES = [[16], [32], [64], [128], [8, 8], [16, 8], [32, 16], [64, 32],
            [8, 4, 4], [8, 8, 8], [16, 8, 8], [32, 16, 16]]
C_FLIP_SHAPES = [[8, 4], [16, 8], [32, 16], [8, 4, 4], [16, 8, 8]]
C_SEEDS = range(3000, 3040)
FLIP = {"max_stuck": 50, "max_steps": 3000}         # Step 25's "[8,4] stuck50"


def c_split_references(t):
    """Everything that isn't a network, on one random split."""
    tr, te = monk_split(t)
    pt, out = PackedData(te), []
    call = lambda model: round(100 * sum(model(x) == y for x, y in te.items()) / len(te), 4)
    for name, make in (("majority", MajorityLabel), ("nearest", NearestNeighbour),
                       ("tree", DecisionTree)):
        out.append({"claim": "C2", "split": t, "model": name, "unseen": call(make(tr))})
    for climb in ("w", "masks"):
        _row_bits.seed(t)
        with variant(climb):
            rl = RuleList(tr)
        out.append({"claim": "C2", "split": t, "model": f"rules, {climb}", "unseen": pct(rl, pt),
                    "size": len(rl.rules)})
    return out


def c_split_flip(t):
    tr, te = monk_split(t)
    net = train_with_restarts(17, [8, 4], tr, n_restarts=3, verbose=False, seed=t, **FLIP)
    return [{"claim": "C2", "split": t, "model": "train() [8,4]", "unseen": pct(net, PackedData(te)),
             "train": pct(net, PackedData(tr))}]


def with_pruning(row, net, pd, pu):
    """Adds unseen accuracy, and for exact fits the pruned size and accuracy."""
    row.update(unseen=pct(net, pu), size=net.complexity())
    if row["fit"]:
        row["pruned"] = prune(net, pd)
        row["unseen pruned"] = pct(net, pu)
    return row


def c_split_net(widths, t, start):
    tr, te = monk_split(t)
    pd, pu = PackedData(tr), PackedData(te)
    net, row = rewrites(17, widths, pd, 1000 * t + start, steps=C_STEPS)
    row.update(claim="C2", split=t, start=start, model=str(list(widths)))
    return [with_pruning(row, net, pd, pu)]


def c_shape(widths, seed):
    pd, pt, pu, _ = monk(2)
    net, row = rewrites(17, widths, pd, seed, steps=C_STEPS)
    row.update(claim="C3", trainer="rewrites", official=pct(net, pt))
    return [with_pruning(row, net, pd, pu)]


def c_shape_flip(widths, seed):
    pd, pt, pu, tr = monk(2)
    net = BooleanNetwork(17, list(widths), seed=seed)
    t = time.perf_counter()
    train(net, tr, verbose=False, seed=seed, **FLIP)
    return [{"claim": "C3", "trainer": "train()", "widths": list(widths), "seed": seed,
             "fit": pct(net, pd) == 100, "train": pct(net, pd), "official": pct(net, pt),
             "unseen": pct(net, pu), "secs": round(time.perf_counter() - t, 3)}]


def c_count(rule, widths, seed):
    tr, te = monk_split(500 + seed, rule)
    pd, pu = PackedData(tr), PackedData(te)
    net, row = rewrites(17, widths, pd, seed, steps=C_STEPS)
    ones = sum(te.values()) / len(te)
    row.update(claim="C5", rule=rule, majority=round(100 * max(ones, 1 - ones), 4))
    return [with_pruning(row, net, pd, pu)]


def c_monk(claim, p, widths, gain, steps, seed):
    """MONK-1 and MONK-3 (C6), and the least gain (C7)."""
    pd, pt, pu, _ = monk(p)
    net, row = rewrites(17, widths, pd, seed, steps=steps, gain=gain)
    noisy = mislabelled(p)
    row.update(claim=claim, problem=p, gain=gain, official=pct(net, pt), mislabelled=len(noisy),
               learned=sum(net(x) == y for x, y in noisy.items()))
    return [with_pruning(row, net, pd, pu)]


def c_noise(name, spec, widths, weighted, noise, seed):
    """`noise` percent of the training labels flipped; the test rows are clean."""
    tr, te = make_task(spec, seed)
    wrong = random.Random(seed).sample(sorted(tr), len(tr) * noise // 100)
    for x in wrong:
        tr[x] = 1 - tr[x]
    pd = PackedData(tr)
    net, row = rewrites(len(pd.x_masks), widths, pd, seed, steps=2500,
                        weighted='stuck' if weighted else None)
    pw = PackedData({x: tr[x] for x in wrong}) if wrong else None
    row.update(claim="C8", task=name, noise=noise, weighted=weighted, test=pct(net, PackedData(te)),
               learned=pct(net, pw) if wrong else None)
    return [row]


def c_reuse(widths, reuse, seed):
    pd, pt, pu, _ = monk(2)
    net, row = rewrites(17, widths, pd, seed, steps=C_STEPS, make=Circuit if reuse else NoReuse)
    row.update(claim="C9", reuse=reuse)
    return [with_pruning(row, net, pd, pu)]


def jobs_c():
    gains = [(c_monk, "C7", p, w, g, 4000 if p == 3 else C_STEPS, s) for p in (3, 2)
             for w in ([8, 4, 4], [16, 8, 8]) for g in (1, 2, 3) for s in C_SEEDS]
    noise = [(c_noise, name, spec, w, k, z, s)
             for name, spec, w in (("20-mux", ("mux", 4, 2000), [32]),
                                   ("teacher 64 [16,8]", ("teacher", 64, (16, 8), 4000), [32]),
                                   ("teacher 64 [16,8]", ("teacher", 64, (16, 8), 4000), [32, 16]))
             for k in (False, True) for z in (0, 5) for s in B_SEEDS]
    reuse = [(c_reuse, w, u, s) for w in ([32, 16], [64, 16], [32, 16, 8], [64, 32, 16])
             for u in (True, False) for s in C_SEEDS]
    return (noise + [(c_split_flip, t) for t in C_SPLITS] + reuse
            + [(c_split_net, [16, 8, 8], t, k) for t in C_SPLITS for k in range(10)]
            + [(c_split_net, w, t, k) for w in ([8, 4, 4], [64], [128]) for t in C_SPLITS
               for k in range(3)]
            + [(c_split_references, t) for t in C_SPLITS]
            + [(c_shape_flip, w, s) for w in C_FLIP_SHAPES for s in list(C_SEEDS)[:20]]
            + [(c_shape, w, s) for w in C_SHAPES for s in C_SEEDS]
            + [(c_count, rule, w, s) for rule in COUNT_RULES for w in ([64], [16, 8, 8])
               for s in range(30)]
            + [(c_monk, "C6", p, w, 1, 4000, s) for p in (1, 3)
               for w in ([16], [16, 8], [8, 4, 4], [16, 8, 8]) for s in C_SEEDS]
            + gains), []


def per_split(rows, key="unseen"):
    """{split: mean over its rows}."""
    return {t: mse(r[key] for r in g)[0] for t, g in groups(rows, "split").items()}


def split_diff(a, b):
    return [a[t] - b[t] for t in sorted(a) if t in b]


def show_c(rows):
    by = groups(rows, "claim")
    print("\n  C2. MONK-2's rule on 40 random splits (169 training rows, 263 unseen)")
    models = groups(by["C2"], "model")
    acc = {name: per_split(g) for name, g in models.items()}
    for name in ("majority", "nearest", "tree", "rules, w", "rules, masks", "train() [8,4]", "[64]",
                 "[128]", "[8, 4, 4]", "[16, 8, 8]"):
        g = models[name]
        print(f"    {name:14s} unseen {pm(acc[name].values()):>14s}   minus the tree"
              f" {pm(split_diff(acc[name], acc['tree'])):>14s}"
              + (f"   exact fits {fits(g)}/{len(g)}" if "fit" in g[0] else ""))
    d = split_diff(acc["train() [8,4]"], acc["tree"])
    verdict("C2 Step 25's network and the tree tie on unseen rows", clear(d) == 0, pm(d))
    verdict("C2 rewrites beat the tree on unseen rows",
            all(clear(split_diff(acc[m], acc["tree"])) > 0 for m in ("[8, 4, 4]", "[16, 8, 8]")))

    print(f"\n  C3. MONK-2, official split, {C_STEPS} steps, {len(C_SEEDS)} seeds (train(): 20)")
    print(f"    {'':22s} {'exact fits':>10s} {'train %':>8s} {'official %':>13s} {'unseen %':>13s}"
          f"   exact fits only: unseen %")
    g3 = groups(by["C3"], "trainer", "widths")
    for (trainer, w), g in g3.items():
        f = [r["unseen"] for r in g if r["fit"]]
        print(f"    {trainer:8s} {str(list(w)):13s} {fits(g):4d}/{len(g):2d}   {mse(r['train'] for r in g)[0]:8.2f}"
              f" {pm([r['official'] for r in g]):>13s} {pm([r['unseen'] for r in g]):>13s}   {pm(f)}")
    a, b = g3["rewrites", (16, 8, 8)], g3["rewrites", (8, 4, 4)]
    d = mse(r["unseen"] for r in a)[0] - mse(r["unseen"] for r in b)[0]
    se = math.hypot(mse(r["unseen"] for r in a)[1], mse(r["unseen"] for r in b)[1])
    verdict("C3 with rewrites, the wider [16,8,8] fits more often at no loss",
            fits(a) > fits(b) and fisher(fits(a), len(a), fits(b), len(b)) < 0.05 and d > -2 * se,
            f"unseen {d:+.2f} ± {se:.2f}")

    print("\n  C4. Depth at equal training fit: exact fits only, unseen %")
    one = [r for (t, w), g in g3.items() for r in g if t == "rewrites" and len(w) == 1 and r["fit"]]
    three = [r for (t, w), g in g3.items() for r in g if t == "rewrites" and len(w) == 3 and r["fit"]]
    ok = []
    if one and three:
        d = mse(r["unseen"] for r in three)[0] - mse(r["unseen"] for r in one)[0]
        se = math.hypot(mse(r["unseen"] for r in three)[1], mse(r["unseen"] for r in one)[1])
        ok.append(d > 2 * se)
        print(f"    official split: one layer {pm([r['unseen'] for r in one])} ({len(one)} fits),"
              f" three layers {pm([r['unseen'] for r in three])} ({len(three)} fits)")
    flat = per_split([r for m in ("[64]", "[128]") for r in models[m] if r["fit"]])
    deep = per_split([r for r in models["[16, 8, 8]"] if r["fit"]])
    d = split_diff(deep, flat)
    if len(d) > 1:
        ok.append(clear(d) > 0)
        print(f"    random splits with fits of both: three layers minus one {pm(d)}"
              f" ({len(d)} splits, better on {sum(x > 0 for x in d)})")
    verdict("C4 depth generalizes better at equal training fit", len(ok) == 2 and all(ok))

    print("\n  C5. Other counting rules on the same inputs, 30 random splits, unseen %")
    wins = 0
    for rule, g in groups(by["C5"], "rule").items():
        s = groups(g, "widths")
        a, b = ({r["seed"]: r for r in s[w]} for w in ((64,), (16, 8, 8)))
        diff = [b[k]["unseen"] - a[k]["unseen"] for k in a]
        both = [b[k]["unseen"] - a[k]["unseen"] for k in a if a[k]["fit"] and b[k]["fit"]]
        wins += clear(diff) > 0
        print(f"    {rule:11s} majority {mse(r['majority'] for r in g)[0]:5.1f} | [64]"
              f" {fits(a.values()):2d}/{len(a)} fits {pm([r['unseen'] for r in a.values()]):>13s}"
              f" | [16,8,8] {fits(b.values()):2d}/{len(b)} fits"
              f" {pm([r['unseen'] for r in b.values()]):>13s} | deep - flat {pm(diff):>13s};"
              f" where both fit {pm(both)} ({len(both)})")
    verdict("C5 depth helps on most other counting rules too", wins >= 3, f"clear on {wins} of 5")

    print("\n  C6. MONK-1 and noisy MONK-3 with rewrites, 4,000 steps")
    show_monk(by["C6"], "widths")
    g = [r for r in by["C6"] if r["problem"] == 3 and r["widths"] == [16, 8, 8]]
    m, se = mse(r["official"] for r in g)
    learned = mse(r["learned"] for r in g)[0] / g[0]["mislabelled"]
    verdict("C6 rewrites learn MONK-3's wrong labels", learned > 0.5 and 96.9 - m > 2 * math.hypot(se, 0.5),
            f"{100 * learned:.0f}% of them; official {m:.1f} against Step 25's 96.9 ± 0.5")

    print("\n  C7. Accept only rewrites that remove at least g errors")
    show_monk(by["C7"], "widths", "gain")
    good = []
    for w in ([8, 4, 4], [16, 8, 8]):
        g = {(r["problem"], r["gain"], r["seed"]): r for r in by["C7"] if r["widths"] == w}
        for gain in (2, 3):
            d = [g[3, gain, s]["unseen"] - g[3, 1, s]["unseen"] for s in C_SEEDS]
            kept = [sum(g[2, x, s]["fit"] for s in C_SEEDS) for x in (1, gain)]
            good.append(clear(d) > 0 and kept[1] >= 0.75 * kept[0])
            print(f"    {str(w):11s} g = {gain}: MONK-3 unseen {pm(d)} against g = 1;"
                  f" MONK-2 fits {kept[0]} -> {kept[1]}")
    verdict("C7 a least gain of 2 or 3 brings back noise resistance", any(good))

    print("\n  C8. Flipped training labels on larger tasks, 2,500 steps, clean test rows")
    for (task, w, k), g in groups(by["C8"], "task", "widths", "weighted").items():
        z = groups(g, "noise")
        print(f"    {task:18s} {str(list(w)):9s} {'weighted' if k else 'plain':8s} clean labels:"
              f" test {pm([r['test'] for r in z[0]]):>14s} | 5% flipped: train"
              f" {mse(r['train'] for r in z[5])[0]:5.1f}, test {pm([r['test'] for r in z[5]]):>14s},"
              f" flipped rows learned {mse(r['learned'] for r in z[5])[0]:4.1f}%")

    print("\n  C9. One reader per hidden neuron (no reuse) against normal nets, MONK-2")
    ok = []
    for w, g in groups(by["C9"], "widths").items():
        u = groups(g, "reuse")
        f = {k: [r["unseen"] for r in u[k] if r["fit"]] for k in (True, False)}
        line = "; ".join(f"{'normal' if k else 'no reuse'} {fits(u[k]):2d}/{len(u[k])} fits, unseen"
                         f" {pm([r['unseen'] for r in u[k]])}, fits only {pm(f[k])}"
                         for k in (True, False))
        print(f"    {str(list(w)):13s} {line}")
        if min(map(len, f.values())) > 1:
            d = mse(f[True])[0] - mse(f[False])[0]
            ok.append(d > 2 * math.hypot(mse(f[True])[1], mse(f[False])[1]))
    verdict("C9 depth helps because parts are reused", bool(ok) and all(ok),
            f"clear for {sum(ok)} of {len(ok)} shapes with fits on both sides")

    print("\n  C10. The smallest exact fit of 10 starts against the average one, 40 splits")
    show_smallest([r for r in models["[16, 8, 8]"]], "split", "unseen pruned")


def show_monk(rows, *keys):
    for key, g in groups(rows, "problem", *keys).items():
        p, w = key[0], key[1]
        print(f"    MONK-{p} {str(list(w)):11s}" + (f" g = {key[2]}" if len(key) > 2 else "")
              + f" {fits(g):2d}/{len(g)} fits  train {mse(r['train'] for r in g)[0]:6.2f}  official"
              f" {pm([r['official'] for r in g]):>13s}  unseen {pm([r['unseen'] for r in g]):>13s}"
              + (f"  mislabelled rows learned {mse(r['learned'] for r in g)[0]:.1f} of"
                 f" {g[0]['mislabelled']}" if g[0]["mislabelled"] else ""))


def show_smallest(rows, key, value):
    """Per task: the smallest pruned exact fit against the mean of its exact fits."""
    gain, small, mean, best = [], [], [], []
    for _, g in groups([r for r in rows if r["fit"]], key).items():
        if len(g) < 2:
            continue
        s = min(g, key=lambda r: (r["pruned"], r["seed"]))[value]
        a = mse(r[value] for r in g)[0]
        gain.append(s - a), small.append(s), mean.append(a), best.append(max(r[value] for r in g))
    if len(gain) < 2:
        return None
    print(f"    {len(gain)} tasks with 2 or more exact fits ({fits(rows)}/{len(rows)} runs fit):"
          f" average fit {mse(mean)[0]:.2f}, smallest {mse(small)[0]:.2f}, best {mse(best)[0]:.2f};"
          f" smallest - average {pm(gain)}, better on {sum(x > 0 for x in gain)}, worse on"
          f" {sum(x < 0 for x in gain)}")
    verdict("keeping the smallest exact fit helps", clear(gain) > 0)
    return gain


# ─────────────────────────────────────────────────────────────────────────────
# CV. Step 25's protocol on unseen rows, and with rewrites
# ─────────────────────────────────────────────────────────────────────────────

CV_FLIP = {"[8,4]": ([8, 4], {}), "[8,4] stuck50": ([8, 4], FLIP), "[15] stuck50": ([15], FLIP),
           "[20] stuck50": ([20], FLIP)}                                  # cheapest first
CV_REWRITES = {"[8,4]": [8, 4], "[16]": [16], "[8,4,4]": [8, 4, 4], "[16,8,8]": [16, 8, 8]}
MARKS = (10, 20, 40, 80, 160, 320, 1000, 4000)      # steps after which a run is looked at


def at_marks(widths, train, seed, *tests):
    """One run's best net so far after each of MARKS steps: its accuracy on
    the training rows and on each of `tests`, as one list per data set. (The
    run starts over for every mark; the same seed takes the same steps.)"""
    pd, out = PackedData(train), []
    packed = [pd] + [PackedData(t) for t in tests]
    for m in MARKS:
        if not out or out[-1][0] < 100:                  # an exact fit stays as it is
            net, _ = rewrites(17, widths, pd, seed, steps=m)
            now = [100 * (1 - (net.forward_packed(t) ^ t.y_mask).bit_count() / t.n_rows)
                   for t in packed]
        out.append(now)
    return [list(x) for x in zip(*out)]


def cv_run(trainer, p, seed, cfg, fold):
    """Step 25's job (same folds, same seeds). fold 0-4: accuracy on that
    fold; None: trained on the full training set, official and unseen."""
    tr, te = load_monks(p)
    unseen = {x: y for x, y in te.items() if x not in tr}
    if fold is not None:
        rows = list(tr.items())
        random.Random(2000 + seed).shuffle(rows)
        folds = [dict(rows[i::5]) for i in range(5)]
        te = unseen = folds[fold]
        tr = {x: y for i, f in enumerate(folds) if i != fold for x, y in f.items()}
    net_seed = seed * 10 + (9 if fold is None else fold)
    if trainer == "train()":
        widths, kw = CV_FLIP[cfg]
        net = train_with_restarts(17, widths, tr, n_restarts=3, verbose=False, seed=net_seed, **kw)
        acc = [100 * sum(net(x) == y for x, y in data.items()) / len(data)
               for data in (tr, te, unseen)]
    else:
        acc = at_marks(CV_REWRITES[cfg], tr, 5000 + net_seed, te, unseen)
    return [{"claim": "C1", "trainer": trainer, "problem": p, "seed": seed, "config": cfg,
             "fold": fold, "train": acc[0], "official": acc[1], "unseen": acc[2]}]


def jobs_cv():
    flip = [(cv_run, "train()", p, s, c, f) for p in (3, 2, 1) for c in reversed(CV_FLIP)
            for s in range(10) for f in (None, 0, 1, 2, 3, 4)]
    return ([(cv_run, "rewrites", p, s, c, f) for p in (1, 2, 3) for c in CV_REWRITES
             for s in range(10) for f in (None, 0, 1, 2, 3, 4)] + flip), []


def show_cv(rows):
    print("\n  C1. Step 25's protocol: configuration by 5-fold CV, 10 seeds; official and unseen rows")
    flat = []                          # one row per configuration, a step count being part of it
    for r in rows:
        if r["trainer"] == "train()":
            flat.append(r)
            continue
        for i, m in enumerate(MARKS):
            row = {**r, "config": f"{r['config']} {m} steps",
                   **{k: r[k][i] for k in ("train", "official", "unseen")}}
            flat.append({**row, "trainer": "rewrites, steps by CV too"})
            if m == MARKS[-1]:
                flat.append({**row, "trainer": "rewrites, 4,000 steps"})
    tie = None
    for trainer, configs in (
            ("train()", list(CV_FLIP)),
            ("rewrites, 4,000 steps", [f"{c} 4000 steps" for c in CV_REWRITES]),
            ("rewrites, steps by CV too", [f"{c} {m} steps" for m in MARKS for c in CV_REWRITES])):
        for p in (1, 2, 3):
            g = [r for r in flat if r["trainer"] == trainer and r["problem"] == p]
            at = {(r["seed"], r["config"], r["fold"]): r for r in g}
            chosen = []
            for s in range(10):
                score = lambda c: sum(at[s, c, f]["unseen"] for f in range(5)) / 5
                best = max(configs, key=lambda c: (score(c), -configs.index(c)))
                chosen.append(at[s, best, None])
            tr, te = load_monks(p)
            tree = DecisionTree(tr)
            t_off = 100 * sum(tree(x) == y for x, y in te.items()) / len(te)
            new = [x for x in te if x not in tr]
            t_new = 100 * sum(tree(x) == te[x] for x in new) / len(new)
            m, se = mse(r["unseen"] for r in chosen)
            print(f"    MONK-{p} {trainer:25s} official {pm([r['official'] for r in chosen], 1):>11s}"
                  f" (tree {t_off:.1f})   unseen {pm([r['unseen'] for r in chosen], 1):>11s}"
                  f" (tree {t_new:.1f})   chosen: "
                  + ", ".join(f"{c} x{n}" for c, n in Counter(r["config"] for r in chosen).items()))
            for c in configs if len(configs) < 5 else ():
                f = [at[s, c, None] for s in range(10)]
                print(f"        {c:19s} CV {mse(at[s, c, k]['unseen'] for s in range(10) for k in range(5))[0]:5.1f}"
                      f"   train {mse(r['train'] for r in f)[0]:5.1f}   official"
                      f" {pm([r['official'] for r in f], 1):>11s}   unseen {pm([r['unseen'] for r in f], 1):>11s}")
            if trainer == "train()" and p == 2:
                tie = abs(m - t_new) < 2 * se, f"{m - t_new:+.1f} ± {se:.1f} against the tree"
    if tie:
        verdict("C1 MONK-2 is a tie with the tree on unseen rows", *tie)


# ─────────────────────────────────────────────────────────────────────────────
# D. Stuck networks
# ─────────────────────────────────────────────────────────────────────────────

D_TASKS = [(64, (32, 16)), (128, (32, 16)), (256, (16, 8)), (256, (32, 16))]   # Steps 39-42
D_STUCK = {       # name: (task or None for MONK-2, student, steps, probe every, probes, seeds)
    "MONK-2": (None, [8, 4, 4], C_STEPS, 40, 40, 16),
    "teacher 128 [32,16]": (("teacher", 128, (32, 16), 4000), [32, 16], 3000, 60, 8, 8),
    "two-layer 64": (("two-layer", 4, 6, 2, 64, 4000), [64, 16], 2000, 40, 8, 8),
}
MOVES = ("multi-start", "swaps", "pairs", "weighted", "masks", "linked")


def d_missing(n, widths, seed):
    """An 8,000-step end state: Step 39 B's test (any first-layer neuron set
    to any of the teacher's first-layer terms) against adding one whole
    rule of the teacher."""
    tr, _, teacher = tasks.teacher_task(n, list(widths), 4000, 10, seed=seed)
    pd = PackedData(tr)
    net, row = rewrites(n, [32, 16], pd, seed, steps=8000)
    c = search.rewrite_cache(net, pd)
    wrong = c.base ^ c.y
    loss = wrong.bit_count()
    terms = [search._mask_value(c.lits[0], r, c.full, True) for r in teacher.layers[0].reqs()]
    half = min((wrong ^ (sens & (t ^ now))).bit_count()
               for sens, now in zip(c.sens[0], c.vals[0]) for t in terms)
    whole = min(((c.base | rules_value([r], pd)) ^ c.y).bit_count() for r in flat_rules(teacher))
    link = search.linked_step(c, loss) if loss else None
    row.update(claim="D1", inputs=n, teacher=list(widths), errors=loss,
               stuck=loss == 0 or search.best_update(c, loss) is None,
               term=min(half, loss), rule=min(whole, loss),
               linked=loss if link is None else link.new_loss,
               kind=None if link is None else search._linked_kind(c, link))
    return [row]


def probe(net, pd, all_pairs):
    """What each move would make of a stuck state (None: finds nothing), and
    how many rows to keep off there are per row to switch on."""
    c = search.rewrite_cache(net, pd)
    wrong = c.base ^ c.y
    loss = wrong.bit_count()
    if loss == 0 or search.best_update(c, loss) is not None:
        return None
    opts = search.JointOpts(10 ** 6, 10 ** 6, 4) if all_pairs else search.JointOpts(6, 8, 4)
    found = {"multi-start": search.best_update(c, loss, multistart=True),
             "swaps": search.best_update(c, loss, swaps=True),
             "pairs": search._pair_step(c, loss, opts),
             "weighted": search.weighted_step(c, loss),
             "linked": search.linked_step(c, loss) if len(net.layers) > 1 else None}
    with variant("masks"):
        found["masks"] = search.weighted_step(c, loss)
    ratios = []
    for k, layer in enumerate(c.sens):
        for j, sens in enumerate(layer):
            want = c.vals[k][j] ^ wrong
            on, off = (sens & want).bit_count(), (sens & ~want).bit_count()
            if on:
                ratios.append(off / on)
    pair = found["pairs"]
    return {"loss": loss, "ratio": round(median(ratios), 3) if ratios else None,
            "both": pair is not None and len(pair.edits) > 1,
            **{m: None if r is None else r.new_loss for m, r in found.items()}}


def d_stuck(name, seed):
    spec, widths, steps, every, most, _ = D_STUCK[name]
    if spec is None:
        pd = monk(2)[0]
    else:
        pd = PackedData(make_task(spec, seed, 10)[0])
    out, calls = [], [0]

    def kick(net, rng, wids, n, draw='lazy'):
        calls[0] += 1
        if calls[0] % every == 0 and len(out) < most:
            p = probe(net, pd, spec is None)
            if p:
                out.append({"claim": "D2", "task": name, "seed": seed, "when": "mid-run", **p})
        LIBRARY["_kick"](net, rng, wids, n, draw)

    net = Circuit(len(pd.x_masks), ands(widths), seed=seed)
    search._kick = kick
    try:
        r = search.rewrite_search(net, pd, max_steps=steps, seed=seed, kick=4, patience=100)
    finally:
        search._kick = LIBRARY["_kick"]
    p = None if r["fit"] else probe(net, pd, spec is None)
    if p:
        out.append({"claim": "D2", "task": name, "seed": seed, "when": "end", **p})
    return out


def d_pairs(widths, joint, seed):
    pd, pt, pu, _ = monk(2)
    net, row = rewrites(17, widths, pd, seed, steps=C_STEPS, joint=joint)
    row.update(claim="D3", joint=joint, official=pct(net, pt), unseen=pct(net, pu))
    return [row]


def jobs_d():
    return ([(d_missing, n, w, s) for n, w in reversed(D_TASKS) for s in range(12, 16)]
            + [(d_stuck, name, s) for name in reversed(D_STUCK)
               for s in range(400, 400 + D_STUCK[name][5])]
            + [(d_pairs, w, j, s) for w in ([8, 4, 4], [16, 8, 8]) for j in (None, "stuck")
               for s in C_SEEDS]), []


def show_d(rows):
    by = groups(rows, "claim")
    print("\n  D1. Is a whole rule missing? 16 end states of 8,000-step runs, student [32,16]")
    print(f"    {'inputs':>6s} {'teacher':>8s} {'seed':>4s} {'errors':>6s} {'Step 39 test':>12s}"
          f" {'one whole rule':>14s} {'linked':>6s} kind")
    d1 = sorted(by["D1"], key=lambda r: (r["inputs"], r["teacher"], r["seed"]))
    for r in d1:
        print(f"    {r['inputs']:6d} {str(r['teacher']):>8s} {r['seed']:4d} {r['errors']:6d}"
              f" {r['term']:12d} {r['rule']:14d} {r['linked']:6d} {r['kind'] or '—'}")
    open_ = [r for r in d1 if r["errors"]]
    a, b = (sum(r[k] < r["errors"] for r in open_) for k in ("term", "rule"))
    kinds = Counter(r["kind"] for r in open_ if r["kind"])
    print(f"    improved: {a} by Step 39's test, {b} by a whole rule, of {len(open_)}; removed"
          f" {sum(r['errors'] - r['rule'] for r in open_)} of {sum(r['errors'] for r in open_)}"
          f" errors with one rule each; linked rewrites found: {dict(kinds)}")
    verdict("D1 Step 39 B's test could not see missing rules", a <= 4 and b > 8)

    print("\n  D2. What each move finds at steps where the plain step finds nothing")
    print(f"    {'task':20s} {'when':7s} {'states':>6s} {'off:on':>6s} "
          + " ".join(f"{m:>11s}" for m in MOVES) + "   pairs changing both")
    for (task, when), g in groups(by["D2"], "task", "when").items():
        print(f"    {task:20s} {when:7s} {len(g):6d} {median([r['ratio'] for r in g if r['ratio'] is not None]):6.1f} "
              + " ".join(f"{sum(r[m] is not None for r in g):4d} ({100 * sum(r[m] is not None for r in g) / len(g):3.0f}%)"
                         for m in MOVES) + f"   {sum(r['both'] for r in g)}")
    three = ("multi-start", "swaps", "pairs")
    for task, g in list(groups(by["D2"], "task").items()) + [("all", by["D2"])]:
        some = [r for r in g if any(r[m] is not None for m in three)]
        miss = [r for r in g if r["weighted"] is None]
        x = sum(r["weighted"] is not None for r in some), len(some)
        y = sum(any(r[m] is not None for m in three) for r in miss), len(miss)
        print(f"    {task:20s} one of the three succeeds: the weighted climb does too in {x[0]}/{x[1]};"
              f" the weighted climb fails: one of the three succeeds in {y[0]}/{y[1]}")
    verdict("D2 multi-start, pairs and swaps treat the imbalance",
            x[0] >= 0.75 * x[1] and y[0] <= 0.25 * y[1])

    print("\n  D3. Pairs on MONK-2: single steps, then whole runs at equal steps")
    for when in ("mid-run", "end"):
        g = [r for r in by["D2"] if r["task"] == "MONK-2" and r["when"] == when]
        hit = [r["loss"] - r["pairs"] for r in g if r["pairs"] is not None]
        print(f"    {when}: pairs improve {len(hit)} of {len(g)} stuck states"
              + (f", by up to {max(hit)} errors" if hit else ""))
    ok = []
    for w, g in groups(by["D3"], "widths").items():
        j = groups(g, "joint")
        a, b = j[None], j["stuck"]
        p = fisher(fits(a), len(a), fits(b), len(b))
        ok.append(fits(b) > fits(a) and p < 0.05)
        print(f"    {str(list(w)):10s} plain {fits(a)}/{len(a)} fits, unseen"
              f" {pm([r['unseen'] for r in a])}, {mse(r['secs'] for r in a)[0]:.1f} s | with pairs"
              f" {fits(b)}/{len(b)}, {pm([r['unseen'] for r in b])}, {mse(r['secs'] for r in b)[0]:.1f} s"
              f" | Fisher p = {p:.2f}")
    verdict("D3 judging on end states cost a useful move (pairs in whole runs)", any(ok))


# ─────────────────────────────────────────────────────────────────────────────
# E. The weight w, row masks, kicks, selection, flipped labels
# ─────────────────────────────────────────────────────────────────────────────

BASE = ("two-layer", 4, 6, 2, 64, 4000)
E_SECS = 8
E_RULES = {**{k: v[0] for k, v in B_TASKS.items()
              if k in ("11-mux, 256 rows", "20-mux, 2,000 rows", "37-mux, 8,000 rows",
                       "teacher 64 [16,8]", "teacher 128 [32,16]", "teacher 256 [32,16]",
                       "complement 128 [32,16]", "two-layer 64")},
           "two-layer 3x4x2": ("two-layer", 3, 4, 2, 64, 4000)}
E_TASKS = {                  # name: (task, student, seeds)
    "two-layer 4x6x2": (BASE, [64, 16], 16),
    "two-layer 3x4x2": (("two-layer", 3, 4, 2, 64, 4000), [64, 16], 16),
    "two-layer 4x8x2": (("two-layer", 4, 8, 2, 64, 4000), [64, 16], 16),
    "two-layer 2x6x3": (("two-layer", 2, 6, 3, 64, 4000), [64, 16], 16),
    "two-layer 6x6x2": (("two-layer", 6, 6, 2, 64, 4000), [64, 16], 16),
    "two-layer 4x6x2, 128 in": (("two-layer", 4, 6, 2, 128, 4000), [64, 16], 16),
    "teacher 64 [16,8]": (("teacher", 64, (16, 8), 4000), [32, 16], 8),
    "teacher 256 [32,16]": (("teacher", 256, (32, 16), 4000), [32], 8),
    "complement 128 [32,16]": (("complement", 128, (32, 16), 4000), [64, 16], 8),
    "37-mux, 8,000 rows": (("mux", 5, 8000), [64], 8),
}
E_LARGER = ("two-layer 4x6x2, 128 in", "teacher 256 [32,16]", "complement 128 [32,16]",
            "37-mux, 8,000 rows")
E_SIX = {(c, k): {**({} if c == "plain" else {"weighted": "stuck", "climb": c}), "removals": k}
         for c in ("plain", "w", "masks") for k in (0, 1)}
E_SHORT = {"w": E_SIX["w", 0], "masks, half removals": E_SIX["masks", 1],
           "w, linked": {"weighted": "stuck", "linked": "stuck"},
           "masks, linked": {"weighted": "stuck", "linked": "stuck", "climb": "masks"}}
E_FLIPS = ("complement 128 [32,16]", "two-layer 64", "teacher 128 [32,16]", "20-mux, 2,000 rows")
E_SHARES = {"normal": {}, "1/8": {"removals": 3}, "1/4": {"removals": 2}, "1/2": {"removals": 1},
            "1/2, silent only": {"removals": 1, "silent": True}}


def e_rules(name, seed):
    tr, te = make_task(E_RULES[name], seed)
    pt, out = PackedData(te), []
    for climb in ("w", "masks", "none"):
        _row_bits.seed(seed)
        with variant("masks" if climb == "masks" else "w"):
            rl = RuleList(tr, use_w=climb != "none")
        out.append({"claim": "E1", "task": name, "seed": seed, "climb": climb,
                    "rules": len(rl.rules), "train": pct(rl, PackedData(tr)), "test": pct(rl, pt)})
    return out


def e_six(name, seed):
    spec, widths, _ = E_TASKS[name]
    tr, te = make_task(spec, seed)
    pd, pt, out = PackedData(tr), PackedData(te), []
    for climb, removals in rotated(E_SIX, seed):
        net, row = rewrites(len(pd.x_masks), widths, pd, seed, secs=E_SECS, **E_SIX[climb, removals])
        row.update(claim="E2", task=name, climb=climb, removals=removals, test=pct(net, pt))
        out.append(row)
    return out


def e_short(seed, start):
    """Four versions from one start on a new two-layer task."""
    tr, te = make_task(BASE, seed)
    pd, pt, out = PackedData(tr), PackedData(te), []
    for name in rotated(E_SHORT, seed + start):
        net, row = rewrites(64, [64, 16], pd, start, secs=E_SECS, **E_SHORT[name])
        row.update(claim="E3", task=seed, version=name, test=pct(net, pt))
        if row["fit"]:
            row["pruned"] = prune(net, pd)
            row["test pruned"] = pct(net, pt)
        out.append(row)
    return out


def e_small(name, seed, start):
    spec, widths = {"11-mux, 256 rows": (("mux", 3, 256), [16, 8]),
                    "teacher 64 [16,8], 1,000 rows": (("teacher", 64, (16, 8), 1000), [32])}[name]
    tr, te = make_task(spec, seed)
    pd, pt = PackedData(tr), PackedData(te)
    net, row = rewrites(len(pd.x_masks), widths, pd, 100 * seed + start, secs=E_SECS)
    row.update(claim="E4", task=name, data=seed, test=pct(net, pt))
    if row["fit"]:
        row["pruned"] = prune(net, pd)
        row["test pruned"] = pct(net, pt)
    return [row]


def e_flip(name, seed):
    tr, te = make_task(B_TASKS[name][0], seed)
    out = []
    for way, a, b in rotated([("as is", tr, te), ("flipped", flipped(tr), flipped(te))], seed):
        pd, pt = PackedData(a), PackedData(b)
        rl = RuleList(a)
        out.append({"claim": "E5", "task": name, "seed": seed, "way": way, "model": "rule list",
                    "test": pct(rl, pt), "rules": len(rl.rules)})
        for model, opts in (("plain", {}), ("weighted", {"weighted": "stuck"})):
            net, row = rewrites(len(pd.x_masks), [64, 16], pd, seed, secs=2 * E_SECS, **opts)
            row.update(claim="E5", task=name, way=way, model=model, test=pct(net, pt))
            out.append(row)
    return out


def e_share(kicks, seed):
    pd, _, pu, _ = monk(2)
    net, row = rewrites(17, [16, 8, 8], pd, seed, steps=C_STEPS, **E_SHARES[kicks])
    row.update(claim="E7", kicks=kicks)
    return [with_pruning(row, net, pd, pu)]


def jobs_e():
    return ([(e_rules, name, s) for name in E_RULES for s in range(400, 416)]
            + [(e_share, k, s) for k in E_SHARES for s in range(3100, 3160)],
            [(e_flip, name, s) for name in E_FLIPS for s in B_SEEDS]
            + [(e_six, name, s) for name, (_, _, n) in E_TASKS.items()
               for s in range(400, 400 + n)]
            + [(e_short, s, k) for s in range(416, 456) for k in range(4)]
            + [(e_small, name, s, k) for name in ("teacher 64 [16,8], 1,000 rows", "11-mux, 256 rows")
               for s in range(400, 416) for k in range(8)])


def show_e(rows):
    by = groups(rows, "claim")
    print("\n  E1. Rule lists: test % (rules), 16 seeds")
    ok = True
    for name, g in groups(by["E1"], "task").items():
        c = groups(g, "climb")
        gap = mse(r["test"] for r in c["masks"])[0] - mse(r["test"] for r in c["w"])[0]
        ok &= abs(gap) <= 2
        print(f"    {name:23s} " + " | ".join(
            f"{k} {mse(r['test'] for r in c[k])[0]:6.2f} ({mse(r['rules'] for r in c[k])[0]:5.1f})"
            for k in ("w", "masks", "none")) + f" | masks - w {gap:+.2f}")
    verdict("E1 row masks within 2 points of w for rule lists", ok)

    print(f"\n  E2. Networks: exact fits (mean test %), {E_SECS} s a run")
    head = [f"{c}{', half' if k else ''}" for c, k in E_SIX]
    print(f"    {'task':24s} {'student':>8s} " + " ".join(f"{h:>14s}" for h in head))
    runs = {(r["task"], r["climb"], r["removals"], r["seed"]): r for r in by["E2"]}
    pick = lambda task, c, k: [runs[task, c, k, s] for s in range(400, 400 + E_TASKS[task][2])]
    for task, (_, w, n) in E_TASKS.items():
        print(f"    {task:24s} {str(w):>8s} " + " ".join(
            f"{fits(pick(task, c, k)):2d}/{n:2d} ({mse(r['test'] for r in pick(task, c, k))[0]:5.1f})"
            for c, k in E_SIX))
    all_ = lambda names, c, k: [r for t in names for r in pick(t, c, k)]
    ok = True
    for label, names in [("all tasks", list(E_TASKS))] + [(t, [t]) for t in E_LARGER]:
        w, m = (all_(names, c, 0) + all_(names, c, 1) for c in ("w", "masks"))
        d = [y["test"] - x["test"] for x, y in zip(w, m)]
        p = fisher(fits(w), len(w), fits(m), len(m))
        ok &= p >= 0.05 or fits(m) > fits(w)
        print(f"    masks against w, {label:24s} fits {fits(m)} against {fits(w)} of {len(w)}"
              f" (p = {p:.2f}); test {pm(d)}")
    verdict("E2 row masks do w's job in networks", ok)
    new = [t for t in E_TASKS if t.startswith("two-layer") and t != "two-layer 4x6x2"]
    for label, names in [("two-layer, new shapes", new)] + [(t, [t]) for t in E_TASKS]:
        line = []
        for c in ("plain", "w", "masks"):
            a, b = all_(names, c, 0), all_(names, c, 1)
            d = [y["test"] - x["test"] for x, y in zip(a, b)]
            p = fisher(fits(a), len(a), fits(b), len(b))
            line.append(f"{c} {fits(a)}->{fits(b)} (p {p:.2f}), test {pm(d)}")
            if label == "two-layer, new shapes" and c == "w":
                gains = fits(b) > fits(a) and p < 0.05
        print(f"    half removals, {label:24s} " + "; ".join(line))
    verdict("E2 half removals help on two-layer tasks of other shapes too", gains)

    print("\n  E3. 40 new two-layer tasks x 4 starts, [64,16]")
    v = groups(by["E3"], "version")
    for name, g in v.items():
        f = [r["test"] for r in g if r["fit"]]
        solved = {r["task"] for r in g if r["fit"]}
        print(f"    {name:21s} fits {fits(g):3d}/{len(g)}, tasks with a fit {len(solved)}/40, test of all"
              f" runs {pm([r['test'] for r in g])}, of the fits {pm(f)}, exact {sum(x == 100 for x in f)}")
    for a, b in (("w", "masks, half removals"), ("w, linked", "masks, linked")):
        p = fisher(fits(v[a]), len(v[a]), fits(v[b]), len(v[b]))
        verdict(f"E3 {b} against {a}",
                "no clear difference" if p >= 0.05 else "more fits" if fits(v[b]) > fits(v[a])
                else "fewer fits", f"{fits(v[b])} against {fits(v[a])}, p = {p:.4f}")

    print("\n  E4. The smallest exact fit against the average one, elsewhere")
    for name, g in v.items():
        print(f"   two-layer, {name}")
        show_smallest(g, "task", "test pruned")
    for name, g in groups(by["E4"], "task").items():
        print(f"   {name}")
        show_smallest(g, "data", "test pruned")

    print(f"\n  E5. Labels as they are and flipped, [64,16], {2 * E_SECS} s a run, 8 seeds")
    rules_differ, nets_differ = [], []
    for task, g in groups(by["E5"], "task").items():
        for model, h in groups(g, "model").items():
            a, b = ({r["seed"]: r for r in h if r["way"] == way} for way in ("as is", "flipped"))
            d = [b[s]["test"] - a[s]["test"] for s in a]
            extra = (f"rules {mse(r['rules'] for r in a.values())[0]:.0f} and"
                     f" {mse(r['rules'] for r in b.values())[0]:.0f}" if model == "rule list" else
                     f"fits {fits(a.values())}/{len(a)} and {fits(b.values())}/{len(b)}")
            (rules_differ if model == "rule list" else nets_differ).append((task, model, clear(d)))
            print(f"    {task:23s} {model:9s} as is {pm([r['test'] for r in a.values()]):>14s}  flipped"
                  f" {pm([r['test'] for r in b.values()]):>14s}  difference {pm(d):>14s}  {extra}")
    verdict("E5 a task can be the wrong way up for a rule list", any(c for *_, c in rules_differ))
    verdict("E5 and for a two-layer network", sum(c != 0 for *_, c in nets_differ) > len(nets_differ) / 2,
            f"clear in {sum(c != 0 for *_, c in nets_differ)} of {len(nets_differ)} comparisons")

    print("\n  E6. Where plain and weighted runs of one task and seed both fit (E2, normal kicks)")
    pairs = [(runs[t, "plain", 0, s], runs[t, c, 0, s]) for t in E_TASKS
             for s in range(400, 400 + E_TASKS[t][2]) for c in ("w", "masks")
             if runs[t, "plain", 0, s]["fit"] and runs[t, c, 0, s]["fit"]]
    d = [b["test"] - a["test"] for a, b in pairs]
    if len(d) > 1:
        print(f"    {len(d)} pairs: plain {mse(a['test'] for a, _ in pairs)[0]:.2f}, weighted"
              f" {mse(b['test'] for _, b in pairs)[0]:.2f}, difference {pm(d)}; plain not exact"
              f" {sum(a['test'] < 100 for a, _ in pairs)}, weighted not exact"
              f" {sum(b['test'] < 100 for _, b in pairs)}")
        verdict("E6 weighted fits are less exact than plain fits", clear(d) < 0)

    print(f"\n  E7. MONK-2 [16,8,8], {C_STEPS} steps, 60 seeds: how often a kick removes")
    k = groups(by["E7"], "kicks")
    for name in E_SHARES:
        g = k[name]
        print(f"    {name:17s} fits {fits(g):2d}/{len(g)}  train {mse(r['train'] for r in g)[0]:6.2f}"
              f"  unseen {pm([r['unseen'] for r in g]):>13s}  weights at the end"
              f" {mse(r['size'] for r in g)[0]:.0f}")
    a, b = k["1/2"], k["1/2, silent only"]
    p = fisher(fits(a), len(a), fits(b), len(b))
    verdict("E7 half removals hurt MONK-2 because they hit needed literals",
            fits(b) > fits(a) and p < 0.05, f"{fits(a)} against {fits(b)} fits, p = {p:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# F. train() at 128 inputs
# ─────────────────────────────────────────────────────────────────────────────

def f_train(start, seed):
    """Step 36's run, with its 240 s."""
    tr, te = tasks.teacher_task(128, [32, 16], 4000, 10000, seed=seed)[:2]
    pd, pt = PackedData(tr), PackedData(te)
    net = BooleanNetwork(128, [32, 16], seed=seed,
                         density=DEFAULT_DENSITY if start == "default" else 3 / 128)
    before = pct(net, pd)
    train(net, tr, max_steps=10 ** 9, max_stuck=50, verbose=False, seed=seed, max_time=240)
    out = net.forward_packed(pt)
    ones = pt.y_mask.bit_count() / pt.n_rows
    return [{"claim": "F", "start": start, "seed": seed, "before": before, "train": pct(net, pd),
             "test": pct(net, pt), "majority": round(100 * max(ones, 1 - ones), 4),
             "says 1": round(100 * out.bit_count() / pt.n_rows, 4)}]


def jobs_f():
    return [], [(f_train, start, s) for start in ("default", "live") for s in range(5)]


def show_f(rows):
    print("\n  F. train() on the 128-input teacher, [32,16], 240 s, Step 36's seeds")
    ok = {}
    for start, g in groups(rows, "start").items():
        d = [r["test"] - r["majority"] for r in g]
        ok[start] = not clear(d) > 0
        ones = ", ".join(f"{r['says 1']:.1f}%" for r in g)
        print(f"    {start:8s} start: train {pm([r['train'] for r in g])}, test"
              f" {pm([r['test'] for r in g])}, always the common label"
              f" {mse(r['majority'] for r in g)[0]:.2f}; test minus that {pm(d)}; rows it calls 1"
              f" {ones}")
    verdict("F train() learned nothing at 128 inputs", ok["default"])
    verdict("F a live start doesn't help", ok["live"])


# ─────────────────────────────────────────────────────────────────────────────
# G. What kicks do
# ─────────────────────────────────────────────────────────────────────────────

G_TASKS = {                  # name: (task or None for MONK-2, student, steps)
    "MONK-2 [8,4,4]": (None, [8, 4, 4], 3000),
    "MONK-2 [16,8,8]": (None, [16, 8, 8], 3000),
    "teacher 64 [32,16]": (("teacher", 64, (32, 16), 4000), [32, 16], 1500),
    "teacher 128 [32,16]": (("teacher", 128, (32, 16), 4000), [32, 16], 1000),
    "teacher 256 [32,16]": (("teacher", 256, (32, 16), 4000), [32, 16], 700),
    "two-layer 64": (BASE, [64, 16], 800),
    "37-mux, one layer": (("mux", 5, 8000), [64], 400),
}


def g_kicks(name, removals, seed):
    spec, widths, steps = G_TASKS[name]
    pd = monk(2)[0] if spec is None else PackedData(make_task(spec, seed, 10)[0])
    inner = removal_kick(removals) if removals else LIBRARY["_kick"]
    n = Counter()

    def kick(net, rng, wids, k, draw='lazy'):
        base, was = net.forward_packed(pd), set(set_weights(net))
        inner(net, rng, wids, k, draw)
        now = set(set_weights(net))
        n["kicks"] += 1
        n["silent"] += net.forward_packed(pd) == base
        n["added"] += len(now - was)
        n["removed"] += len(was - now)
        if removals:                         # each removal on its own
            state = net.get_state()
            for w in now ^ was:
                net.flip_weight(w)
            for w in was - now:
                net.flip_weight(w)
                n["removals that matter"] += net.forward_packed(pd) != base
                net.flip_weight(w)
            net.set_state(state)

    net = Circuit(len(pd.x_masks), ands(widths), seed=seed)
    start = net.complexity()
    search._kick = kick
    try:
        search.rewrite_search(net, pd, max_steps=steps, seed=seed, kick=4, patience=100)
    finally:
        search._kick = LIBRARY["_kick"]
    return [{"claim": "G", "task": name, "removals": removals, "seed": seed, "start": start,
             "end": net.complexity(), **{k: n[k] for k in ("kicks", "silent", "added", "removed",
                                                           "removals that matter")}}]


def jobs_g():
    return [(g_kicks, name, k, s) for name in reversed(G_TASKS) for k in (0, 1) for s in B_SEEDS], []


def show_g(rows):
    print("\n  G. What a kick's 4 random flips do")
    ok, silent, by = True, None, groups(rows, "task", "removals")
    for task, k in ((task, k) for task in G_TASKS for k in (0, 1)):
        g = by[task, k]
        t = lambda key: sum(r[key] for r in g)
        share = t("added") / max(1, t("added") + t("removed"))
        if not k:
            ok &= 0.8 <= share <= 0.96
        if (task, k) == ("teacher 256 [32,16]", 0):
            silent = t("silent") / t("kicks")
        print(f"    {task:20s} {'half removals' if k else 'normal':13s} {t('kicks'):6d} kicks, flips that"
              f" add {100 * share:3.0f}%, kicks that change no row {100 * t('silent') / max(1, t('kicks')):3.0f}%,"
              f" weights {mse(r['start'] for r in g)[0]:.0f} -> {mse(r['end'] for r in g)[0]:.0f}"
              + (f", removals that change some row {100 * t('removals that matter') / max(1, t('removed')):.0f}%"
                 if k else ""))
    verdict("G 80-96% of a kick's flips add a literal", ok)
    verdict("G about 23% of kicks change nothing at 256 inputs", abs(silent - 0.23) <= 0.05,
            f"{100 * silent:.0f}%")


# ─────────────────────────────────────────────────────────────────────────────
# H. What the first runs turned up, on fresh data
# ─────────────────────────────────────────────────────────────────────────────

H_SHAPES = ([16], [8, 4, 4], [16, 8, 8])
H_ROWS = {1: 124, 2: 169, 3: 122}                   # training rows, as in the official sets
H_SPLITS = range(24)
H_SECS = 8
H_MOVES = {"plain": {}, "multi-start": {"multistart": True}, "swaps": {"swaps": "stuck"},
           "pairs": {"joint": "stuck"}, "weighted": {"weighted": "stuck"},
           "masks": {"weighted": "stuck", "climb": "masks"}, "linked": {"linked": "stuck"},
           "all three": {"weighted": "stuck", "linked": "stuck", "joint": "stuck"}}


def h_split(p, noise, t):
    """(train, test): random training rows under MONK's rule p, `noise`
    percent of their labels flipped, and all other rows with clean labels."""
    rows, rng = sorted(load_monks(p)[1].items()), random.Random(9000 + t)
    rng.shuffle(rows)
    tr, te = dict(rows[:H_ROWS[p]]), dict(rows[H_ROWS[p]:])
    for x in rng.sample(list(tr), round(len(tr) * noise / 100)):
        tr[x] = 1 - tr[x]
    return tr, te


def h_steps(p, noise, t, widths):
    """5-fold CV accuracy after each of MARKS steps, and the unseen accuracy
    of the same shape trained on all the training rows."""
    tr, te = h_split(p, noise, t)
    rows, cv = list(tr.items()), []
    for i in range(5):
        fold = dict(rows[i::5])
        cv.append(at_marks(widths, {x: y for x, y in rows if x not in fold}, 10 * t + i, fold)[1])
    train_acc, unseen = at_marks(widths, tr, 10 * t + 9, te)
    return [{"claim": "H1", "problem": p, "noise": noise, "split": t, "widths": widths,
             "cv": [sum(c) / 5 for c in zip(*cv)], "train": train_acc, "unseen": unseen}]


def h_references(p, noise, t):
    tr, te = h_split(p, noise, t)
    share = lambda m: 100 * sum(m(x) == y for x, y in te.items()) / len(te)
    return [{"claim": "H1 references", "problem": p, "noise": noise, "split": t,
             **{name: share(make(tr)) for name, make in
                (("majority", MajorityLabel), ("nearest", NearestNeighbour), ("tree", DecisionTree),
                 ("rules", RuleList))}}]


def h_prune(data, widths, t):
    """Unseen accuracy before and after pruning, on noisy labels: MONK-3's
    official split (t: the seed) or a fresh split of its rule."""
    if data == "official":
        pd, _, pu, _ = monk(3)
    else:
        pd, pu = map(PackedData, h_split(3, 5, t))
    net, row = rewrites(17, widths, pd, t, steps=4000)
    row.update(claim="H4", data=data, unseen=pct(net, pu), size=net.complexity(),
               pruned=prune(net, pd))
    return [{**row, "train pruned": pct(net, pd), "unseen pruned": pct(net, pu)}]


def h_moves(widths, t):
    """MONK-2's rule on a fresh split, every move for the same time."""
    tr, te = monk_split(100 + t)
    pd, pu, out = PackedData(tr), PackedData(te), []
    for move in rotated(H_MOVES, t):
        net, row = rewrites(17, widths, pd, t, secs=H_SECS, **H_MOVES[move])
        row.update(claim="H2", move=move, unseen=pct(net, pu))
        out.append(row)
    return out


def h_swaps(n, widths, seed):
    """Whole runs with swaps on Step 41's kind of task, for the same time."""
    tr, te = make_task(("teacher", n, widths, 4000), seed)
    pd, pt, out = PackedData(tr), PackedData(te), []
    for move in rotated(("plain", "swaps", "weighted"), seed):
        net, row = rewrites(n, [32, 16], pd, seed, secs=30, **H_MOVES[move])
        row.update(claim="H3", inputs=n, teacher=list(widths), move=move, test=pct(net, pt))
        out.append(row)
    return out


def jobs_h():
    return ([(h_steps, p, z, t, w) for p in (2, 1, 3) for z in (0, 5) for w in reversed(H_SHAPES)
             for t in H_SPLITS]
            + [(h_references, p, z, t) for p in (1, 2, 3) for z in (0, 5) for t in H_SPLITS]
            + [(h_prune, d, w, t) for w in ([8, 4, 4], [16, 8, 8])
               for d, ts in (("official", C_SEEDS), ("fresh splits", H_SPLITS)) for t in ts],
            [(h_swaps, n, w, s) for n, w in D_TASKS for s in B_SEEDS]
            + [(h_moves, w, t) for w in ([8, 4, 4], [16, 8, 8]) for t in range(40)])


def show_h(rows):
    by = groups(rows, "claim")
    print(f"\n  H1. Choosing the number of steps by 5-fold CV, {len(H_SPLITS)} fresh splits per line,"
          " unseen %")
    print(f"    {'':22s} {'tree':>13s} {'rule list':>13s} | shape by CV, {MARKS[-1]:,} steps |"
          f" shape and steps by CV | difference | against the tree | steps chosen (median)")
    cost = [(i, w) for i in range(len(MARKS)) for w in H_SHAPES]        # cheapest first
    signs = {}
    for (p, z), g in sorted(groups(by["H1"], "problem", "noise").items()):
        ref = {r["split"]: r for r in by["H1 references"] if (r["problem"], r["noise"]) == (p, z)}
        at = {(r["split"], tuple(r["widths"])): r for r in g}
        last, both, steps = [], [], []
        for t in H_SPLITS:
            score = lambda c: at[t, tuple(c[1])]["cv"][c[0]]
            i, w = max(cost, key=score)
            both.append(at[t, tuple(w)]["unseen"][i])
            steps.append(MARKS[i])
            i, w = max(cost[-len(H_SHAPES):], key=score)
            last.append(at[t, tuple(w)]["unseen"][i])
        tree = [ref[t]["tree"] for t in H_SPLITS]
        diff, over = ([a - b for a, b in zip(both, xs)] for xs in (last, tree))
        signs[p, z] = clear(diff), clear(over)
        print(f"    MONK-{p}, {z}% flipped    {pm(tree):>13s} {pm([ref[t]['rules'] for t in H_SPLITS]):>13s} |"
              f" {pm(last):>13s} | {pm(both):>13s} | {pm(diff):>13s} | {pm(over):>13s} | {median(steps)}")
    print("    unseen % after each number of steps, " + ", ".join(map(str, MARKS)))
    for (p, z, w), g in sorted(groups(by["H1"], "problem", "noise", "widths").items()):
        print(f"      MONK-{p}, {z}% flipped, {str(list(w)):10s} "
              + " ".join(f"{mse(r['unseen'][i] for r in g)[0]:5.1f}" for i in range(len(MARKS))))
    verdict("H1 steps chosen by CV pay on noisy labels and cost nothing on clean ones",
            sum(signs[p, 5][0] > 0 for p in (1, 2, 3)) >= 2 and all(d >= 0 for d, _ in signs.values()))
    verdict("H1 rewrites with both chosen by CV beat the tree",
            all(o > 0 for _, o in signs.values()),
            f"clearly better on {sum(o > 0 for _, o in signs.values())} of 6,"
            f" clearly worse on {sum(o < 0 for _, o in signs.values())}")

    print(f"\n  H2. MONK-2's rule, 40 fresh random splits, {H_SECS} s a run: every move in whole runs"
          " (all three: weighted, linked and pairs)")
    better = []
    for move in H_MOVES:
        line, a_all, b_all = [], [], []
        for w in ((8, 4, 4), (16, 8, 8)):
            g = {(r["move"], r["seed"]): r for r in by["H2"] if tuple(r["widths"]) == w}
            a, b = ([g[m, t] for t in range(40)] for m in ("plain", move))
            a_all, b_all = a_all + a, b_all + b
            line.append(f"{str(list(w)):10s} fits {fits(b):2d}/40, unseen {pm([r['unseen'] for r in b])}")
        d = [y["unseen"] - x["unseen"] for x, y in zip(a_all, b_all)]
        p = fisher(fits(a_all), 80, fits(b_all), 80)
        print(f"    {move:12s} " + " | ".join(line)
              + ("" if move == "plain" else f" | fits against plain p = {p:.4f}, unseen {pm(d)}"))
        if move != "plain" and fits(b_all) > fits(a_all) and p < 0.01 and clear(d) >= 0:
            better.append(move)
    verdict("H2 pairs help MONK-2 on other training sets too", "pairs" in better,
            f"moves that clearly help: {', '.join(better) or 'none'}")

    print("\n  H3. Swaps in whole runs on Step 41's kind of task, student [32,16], 30 s a run")
    diffs = []
    for (n, w), g in groups(by["H3"], "inputs", "teacher").items():
        m = {k: sorted(v, key=lambda r: r["seed"]) for k, v in groups(g, "move").items()}
        d = [b["test"] - a["test"] for a, b in zip(m["plain"], m["swaps"])]
        diffs += d
        print(f"    {n:3d} inputs {str(list(w)):8s} " + " | ".join(
            f"{k} {fits(v)}/{len(v)}, test {pm([r['test'] for r in v])}" for k, v in m.items())
            + f" | swaps - plain {pm(d)}")
    verdict("H3 swaps help in whole runs, though they failed Step 41's test on end states",
            clear(diffs) > 0, pm(diffs))

    print("\n  H4. Pruning nets trained on noisy labels (MONK-3's rule, 4,000 steps)")
    signs = []
    for (data, w), g in groups(by["H4"], "data", "widths").items():
        d = [r["unseen pruned"] - r["unseen"] for r in g]
        signs.append(clear(d))
        print(f"    {data:12s} {str(list(w)):10s} weights {mse(r['size'] for r in g)[0]:.0f} ->"
              f" {mse(r['pruned'] for r in g)[0]:.0f}, unseen {pm([r['unseen'] for r in g])} ->"
              f" {pm([r['unseen pruned'] for r in g])}, change {pm(d)}")
    verdict("H4 pruning makes nets trained on noisy labels worse", all(x < 0 for x in signs))


# ─────────────────────────────────────────────────────────────────────────────
# I. Depth, the first layer's width, or just the size? (after part C)
# ─────────────────────────────────────────────────────────────────────────────

I_SHAPES = ([32], [64], [8, 8], [16, 8], [32, 8], [8, 16], [8, 8, 8], [16, 8, 8], [32, 8, 8],
            [8, 16, 16])
I_SPLITS = range(40)
I_SIZES = (40, 50, 60, 80, 100, 10 ** 6)            # weights after pruning, up to


def i_shape(widths, t, start):
    """MONK-2's rule on a fresh random split."""
    tr, te = monk_split(200 + t)
    pd, pu = PackedData(tr), PackedData(te)
    net, row = rewrites(17, widths, pd, 1000 * (100 + t) + start, steps=C_STEPS)
    row.update(claim="I1", split=t, start=start)
    return [with_pruning(row, net, pd, pu)]


def jobs_i():
    return ([(i_shape, w, t, k) for w in I_SHAPES for t in I_SPLITS for k in range(2)]
            + [(c_count, rule, w, s) for rule in COUNT_RULES for w in ([8, 8, 8], [32, 8, 8])
               for s in range(30)]), []


def show_i(rows):
    by = groups(rows, "claim")
    print(f"\n  I1. MONK-2's rule, 40 fresh random splits x 2 starts, {C_STEPS} steps, unseen %")
    print(f"    {'':11s} {'fits':>6s} {'all runs':>13s} | exact fits only: {'as trained':>13s}"
          f" {'pruned':>13s}  weights after pruning")
    g = groups(by["I1"], "widths")
    mean = {w: per_split(rs) for w, rs in g.items()}
    for w, rs in g.items():
        f = [r for r in rs if r["fit"]]
        print(f"    {str(list(w)):11s} {fits(rs):3d}/{len(rs)} {pm(mean[w].values()):>13s} |"
              f" {'':17s}{pm([r['unseen'] for r in f]):>13s} {pm([r['unseen pruned'] for r in f]):>13s}"
              + (f"  {mse(r['pruned'] for r in f)[0]:.0f}" if f else ""))
    def test(claim, pairs):
        d = [split_diff(mean[a], mean[b]) for a, b in pairs]
        verdict(claim, all(clear(x) > 0 for x in d), "; ".join(
            f"{list(a)} - {list(b)} {pm(x)}" for (a, b), x in zip(pairs, d)))
    test("I1 a narrow first layer generalizes better under the same upper layers",
         [((8, 8), (32, 8)), ((8, 8, 8), (32, 8, 8))])
    test("I2 depth helps at the same first-layer width", [((32, 8), (32,)), ((32, 8, 8), (32,))])

    print("\n  I3. Exact fits by number of layers and weights left after pruning: unseen % (fits)")
    exact = [r for r in by["I1"] if r["fit"]]
    low = 0
    for top in I_SIZES:
        cells = []
        for depth in (1, 2, 3):
            f = [r["unseen pruned"] for r in exact
                 if low < r["pruned"] <= top and len(r["widths"]) == depth]
            cells.append(f"{pm(f) if len(f) > 1 else '—':>13s} ({len(f):3d})")
        print(f"    {f'{low + 1}-{top}' if top < 10 ** 6 else f'over {low}':>9s} weights   "
              + "   ".join(f"{d} layer{'s' if d > 1 else ''} {c}" for d, c in zip((1, 2, 3), cells)))
        low = top
    pick, diffs = {}, {w: [] for w in g}
    for t, f in groups(exact, "split").items():
        pick[t] = min(f, key=lambda r: (r["pruned"], sum(r["widths"]), r["start"]))
    for w in g:
        diffs[w] = [pick[t]["unseen pruned"] - mean[w][t] for t in sorted(pick)]
    print(f"    the smallest exact fit of all {2 * len(I_SHAPES)} runs of a split:"
          f" {pm([r['unseen pruned'] for r in pick.values()])} ({len(pick)} splits); minus the average run"
          " of " + ", ".join(f"{list(w)} {pm(d)}" for w, d in diffs.items()))
    verdict("I3 size alone picks a better network than any fixed shape",
            all(clear(d) > 0 for d in diffs.values()))

    print("\n  I4. The other counting rules, 30 splits, unseen %, by first-layer width")
    other = [r for r in load("C") if r["claim"] == "C5"] + by["C5"]
    wins = 0
    for rule, h in groups(other, "rule").items():
        s = {w: {r["seed"]: r for r in rs} for w, rs in groups(h, "widths").items()}
        d = [s[8, 8, 8][k]["unseen"] - s[32, 8, 8][k]["unseen"] for k in range(30)]
        wins += clear(d) > 0
        print(f"    {rule:11s} " + " | ".join(
            f"{list(w)} {fits(s[w].values()):2d}/30 fits {pm([r['unseen'] for r in s[w].values()])}"
            for w in ((64,), (8, 8, 8), (16, 8, 8), (32, 8, 8))) + f" | 8 - 32: {pm(d)}")
    verdict("I4 a narrow first layer helps on most other counting rules too", wins >= 3,
            f"clear on {wins} of 5")


# ─────────────────────────────────────────────────────────────────────────────
# J. Which way up a task is trained (after part E)
# ─────────────────────────────────────────────────────────────────────────────

J_SECS, J_SEEDS = 30, range(500, 508)
J_TEACHERS = ("teacher 64 [32,16]", "teacher 128 [16,8]", "teacher 128 [32,16]",
              "teacher 256 [16,8]", "teacher 256 [32,16]")
J_OTHERS = ("complement 128 [32,16]", "37-mux, 8,000 rows", "two-layer 64")
J_VERSIONS = {f"{layers}, {climb}{', either way' if both else ''}": (layers, climb, both)
              for climb in ("plain", "weighted")
              for layers, both in (("two layers", False), ("two layers", True), ("one layer", False))}
J_MONK_SECS = 8


def either_way(n, widths, train, test, seed, **opts):
    """One run on the labels as they are and one on the flipped labels, each
    with the steps or seconds given. The one with fewer training errors is
    kept (a tie: as is). A net trained on flipped labels answers with the
    complement of its output."""
    runs = []
    for way, a, b in (("as is", train, test), ("flipped", flipped(train), flipped(test))):
        net, row = rewrites(n, widths, PackedData(a), seed, **opts)
        runs.append((net, {**row, "kept": way, "test": pct(net, PackedData(b))}))
    net, row = min(runs, key=lambda run: run[1]["errors"])
    return net, {**row, "secs": round(sum(r["secs"] for _, r in runs), 3)}


def how_it_answers(net, pd):
    """After pruning a two-layer net: how many second-layer neurons the
    output reads, and how many first-layer neurons those read as they are
    and complemented."""
    prune(net, pd)
    m = net.layer_widths[0]
    reads = [net.layers[1].reqs()[j] for j, w in enumerate(net.out_w) if w]
    return {"top": len(reads), "read as is": sum(i < m for r in reads for i in r),
            "read complemented": sum(i >= m for r in reads for i in r)}


def j_run(n, widths, tr, te, seed, secs, climb, both):
    """`secs` on the labels as they are, or half of it on each way up."""
    opts = {"weighted": "stuck"} if climb == "weighted" else {}
    if both:
        net, row = either_way(n, widths, tr, te, seed, secs=secs / 2, **opts)
        if row["fit"] and row["kept"] == "flipped" and len(widths) == 2:
            row.update(how_it_answers(net, PackedData(flipped(tr))))
        return row
    net, row = rewrites(n, widths, PackedData(tr), seed, secs=secs, **opts)
    return {**row, "test": pct(net, PackedData(te))}


def j_task(name, seed):
    spec, two, one = B_TASKS[name]
    tr, te = make_task(spec, seed)
    n = len(next(iter(tr)))
    return [{"claim": "J1", "task": name, "version": v,
             **j_run(n, two if layers == "two layers" else one, tr, te, seed, J_SECS, climb, both)}
            for v, (layers, climb, both) in rotated(J_VERSIONS.items(), seed)]


def j_monk(t):
    tr, te = monk_split(300 + t)
    return [{"claim": "J3", "climb": climb, "both": both,
             **j_run(17, [16, 8, 8], tr, te, t, J_MONK_SECS, climb, both)}
            for climb, both in rotated([(c, b) for c in ("plain", "weighted") for b in (False, True)], t)]


def jobs_j():
    return [], ([(j_task, name, s) for name in J_TEACHERS + J_OTHERS for s in J_SEEDS]
                + [(j_monk, t) for t in range(40)])


def show_j(rows):
    by = groups(rows, "claim")
    print(f"\n  J1. {J_SECS} s a run on the labels as they are, or {J_SECS / 2:.0f} s each way up and"
          f" fewer training errors kept; {len(J_SEEDS)} seeds, fits and test %")
    at = {(r["task"], r["version"], r["seed"]): r for r in by["J1"]}
    pick = lambda task, v: [at[task, v, s] for s in J_SEEDS]
    minus = lambda task, a, b: [x["test"] - y["test"] for x, y in zip(pick(task, a), pick(task, b))]
    for climb in ("plain", "weighted"):
        one_way, both, flat = (f"two layers, {climb}", f"two layers, {climb}, either way",
                               f"one layer, {climb}")
        print(f"    {climb} search")
        gain, gap = {}, {}
        for task in J_TEACHERS + J_OTHERS:
            gain[task], gap[task] = minus(task, both, one_way), minus(task, both, flat)
            cell = lambda v: f"{fits(pick(task, v))}/{len(J_SEEDS)} {pm([r['test'] for r in pick(task, v)]):>14s}"
            print(f"      {task:23s} as is {cell(one_way)} | either way {cell(both)}, flipped kept"
                  f" {sum(r['kept'] == 'flipped' for r in pick(task, both))}/{len(J_SEEDS)} | one layer"
                  f" {cell(flat)} | either way minus as is {pm(gain[task]):>13s}, minus one layer"
                  f" {pm(gap[task]):>13s}")
        verdict(f"J1 training either way up helps two layers on the teacher tasks and costs nothing"
                f" elsewhere, {climb} search",
                sum(clear(gain[t]) > 0 for t in J_TEACHERS) >= 4
                and all(clear(gain[t]) >= 0 for t in J_OTHERS),
                f"clear on {sum(clear(gain[t]) > 0 for t in J_TEACHERS)} of {len(J_TEACHERS)}")
        verdict(f"J2 and makes two layers as good as one there, {climb} search",
                all(clear(gap[t]) >= 0 for t in J_TEACHERS),
                f"clearly worse on {sum(clear(gap[t]) < 0 for t in J_TEACHERS)} of {len(J_TEACHERS)}")
    f = [r for r in by["J1"] if "top" in r and r["task"] in J_TEACHERS]
    if f:
        print(f"    {len(f)} exact fits of teachers on flipped labels, after pruning: the output reads"
              f" one second-layer neuron in {sum(r['top'] == 1 for r in f)}; first-layer neurons read"
              f" complemented {sum(r['read complemented'] for r in f)}, as they are"
              f" {sum(r['read as is'] for r in f)}")
    print(f"\n  J3. MONK-2's rule, 40 fresh random splits, [16,8,8], {J_MONK_SECS} s, or"
          f" {J_MONK_SECS / 2:.0f} s each way up")
    ok = True
    for climb in ("plain", "weighted"):
        a, b = (sorted((r for r in by["J3"] if (r["climb"], r["both"]) == (climb, k)),
                       key=lambda r: r["seed"]) for k in (False, True))
        d, p = [y["test"] - x["test"] for x, y in zip(a, b)], fisher(fits(a), 40, fits(b), 40)
        ok &= clear(d) >= 0 and (p >= 0.05 or fits(b) > fits(a))
        print(f"    {climb:8s} as is {fits(a)}/40 fits, unseen {pm([r['test'] for r in a])} | either way"
              f" {fits(b)}/40, {pm([r['test'] for r in b])} (flipped kept"
              f" {sum(r['kept'] == 'flipped' for r in b)}) | difference {pm(d)}, fits p = {p:.2f}")
    verdict("J3 it costs nothing on MONK-2", ok)


# ─────────────────────────────────────────────────────────────────────────────
# Running and showing
# ─────────────────────────────────────────────────────────────────────────────

PARTS = {"A": (jobs_a, show_a), "B": (jobs_b, show_b), "C": (jobs_c, show_c),
         "CV": (jobs_cv, show_cv), "D": (jobs_d, show_d), "E": (jobs_e, show_e),
         "F": (jobs_f, show_f), "G": (jobs_g, show_g), "H": (jobs_h, show_h),
         "I": (jobs_i, show_i), "J": (jobs_j, show_j)}
UNTIMED_PROCESSES, TIMED_PROCESSES = 12, 10


def physical_cores():
    """One logical CPU per physical core, the fastest cores first."""
    cores = {}
    for c in sorted(os.sched_getaffinity(0)):
        d = f"/sys/devices/system/cpu/cpu{c}/"
        siblings = open(d + "topology/thread_siblings_list").read()
        cores.setdefault(siblings, (-int(open(d + "cpufreq/cpuinfo_max_freq").read()), c))
    return [c for _, c in sorted(cores.values())]


def _pin(cpus):
    os.sched_setaffinity(0, {cpus.get()})


def _do(job):
    i, (fn, *args) = job
    return i, fn(*args)


def run_jobs(jobs, timed, done):
    """Adds each finished job's rows to `done`, under the job's number.
    Timed jobs: one process per physical core."""
    cpus = Queue()
    for c in physical_cores()[:TIMED_PROCESSES]:
        cpus.put(c)
    t0, kind = time.perf_counter(), "timed jobs" if timed else "jobs"
    with Pool(*((TIMED_PROCESSES, _pin, (cpus,)) if timed else (UNTIMED_PROCESSES,))) as pool:
        for n, (i, rows) in enumerate(pool.imap_unordered(_do, enumerate(jobs)), 1):
            done[timed, i] = rows
            print(f"\r    [{n}/{len(jobs)} {kind}, {time.perf_counter() - t0:5.0f}s]", end="",
                  file=sys.stderr, flush=True)
    print(file=sys.stderr)


def save(part, done):
    """The rows in the order of their jobs, whichever finished first."""
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, part + ".jsonl"), "w") as f:
        for i in sorted(done):
            f.writelines(json.dumps(row, default=lambda v: v.item()) + "\n" for row in done[i])


def load(part):
    with open(os.path.join(OUT, part + ".jsonl")) as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser(description="Step 43: earlier conclusions, tested again")
    ap.add_argument("parts", nargs="+", choices=PARTS)
    ap.add_argument("--show", action="store_true", help="tables from the saved rows only")
    ap.add_argument("--try", type=int, dest="few", metavar="N",
                    help="run only N jobs of each kind of part, save nothing")
    args = ap.parse_args()
    for part in args.parts:
        jobs, show = PARTS[part]
        print("=" * 78 + f"\n{part}. {jobs.__name__}: README Step 43\n" + "=" * 78, flush=True)
        if not args.show:
            done, t0 = {}, time.perf_counter()
            try:
                for todo, timed in zip(jobs(), (False, True)):
                    if args.few:
                        todo = todo[::max(1, len(todo) // args.few)][:args.few]
                    if todo:
                        run_jobs(todo, timed, done)
            finally:                     # a job that fails late loses nothing
                if not args.few:
                    save(part, done)
            if args.few:
                print(*(row for i in sorted(done) for row in done[i]), sep="\n")
                continue
            print(f"  {sum(map(len, done.values()))} rows in {time.perf_counter() - t0:.0f} s")
        show(load(part))
        print(flush=True)


if __name__ == "__main__":
    main()
