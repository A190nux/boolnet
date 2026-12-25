"""
search.py — searches beyond the greedy flip trainer (README Step 35)

Everything here works on a Circuit (an all-AND Circuit is a BooleanNetwork)
and keeps the network Boolean: the state is the weight bits, moves flip
weights or rewrite a neuron's mask, and moves are scored by integer error
counts. The searches are:

  tabu_search   best non-tabu single flip each step, including worsening
                ones; flipped weights stay tabu for a few steps.
  anneal        Metropolis on single flips, with an integer-only acceptance
                rule: a move that adds Δ errors is accepted when
                ⌈Δ·c/4⌉ fresh random bits are all 0, i.e. with probability
                2^(−Δ·c/4) (rounded). The schedule raises the integer c.
  rewrite_search
                Boolean target propagation: for one neuron, the rows where
                flipping its value would change the output say what value it
                *should* take there (the label decides); a greedy cover then
                picks the mask (an AND or OR of its input literals) that
                agrees with the most of them. The change in loss is exact,
                since only that neuron's value changes. Optionally (joint=,
                README Step 40) two neurons of one layer are rewritten
                together, scored exactly from their joint flip sensitivity.
                Optionally (swaps=, README Step 41) the greedy cover also
                swaps one literal for another where it would stop.
                Optionally (linked=, README Step 42) a stuck step rewrites
                an idle neuron together with one that reads it.

All three use one fact about the exact backward pass: called on all rows,
it gives for every weight the exact rows where flipping it changes the
output, so the change in error count of every single flip comes out of one
backward pass (flip_deltas).

Budgets are counted in moves, not seconds, so runs are reproducible from
their seed. Each search keeps and restores the best state it saw.
"""

import itertools
import random
import time
from typing import NamedTuple

try:                                     # optional: vectorized mask search
    import numpy as _np
    if not hasattr(_np, 'bitwise_count'):           # NumPy < 2.0
        _np = None
except ImportError:
    _np = None

# Score candidate literals with NumPy when a layer has at least this many
# literal-words (literals × 64-row words); below it the Python loop is as
# fast. Both give identical results (README Step 37). Set USE_NUMPY = False
# to force the Python loop.
USE_NUMPY = True
NUMPY_MIN_WORDS = 256

from bool_net import PackedData, train


# ─────────────────────────────────────────────────────────────────────────────
# Shared pieces
# ─────────────────────────────────────────────────────────────────────────────

def errors_mask(net, pd):
    return net.forward_packed(pd) ^ pd.y_mask


def flip_deltas(net, pd, err):
    """{wid: change in error count if that weight alone is flipped}, for
    every weight whose flip changes the output on some row (all others: 0).
    Exact: one backward pass over all rows."""
    out = {}
    for wid, d in net.backward_packed(pd).items():
        out[wid] = (d & ~err).bit_count() - (d & err).bit_count()
    return out


def _safe(net, wids):
    return [w for w in wids if net.is_safe_flip(w)]


class Result:
    def __init__(self):
        self.fit_step = None        # move count at the first exact fit
        self.fit_s = None
        self.steps = 0
        self.best = None
        self.t0 = time.perf_counter()

    def note(self, loss, step):
        if self.best is None or loss < self.best:
            self.best = loss
        if loss == 0 and self.fit_step is None:
            self.fit_step = step
            self.fit_s = time.perf_counter() - self.t0

    def as_dict(self):
        return {"fit": self.fit_step is not None, "fit_step": self.fit_step,
                "fit_s": self.fit_s, "steps": self.steps, "best": self.best,
                "time_s": time.perf_counter() - self.t0}


# ─────────────────────────────────────────────────────────────────────────────
# Diagnosis: plateau or local optimum?
# ─────────────────────────────────────────────────────────────────────────────

def diagnose(net, pd, walks=10, walk_len=200, seed=0):
    """Classify the net's current state. Returns a dict:
      loss              errors now
      improving         safe single flips that lower the loss
      neutral_changing  safe flips with Δ = 0 that change the output on some
                        rows (they fix as many rows as they break)
      neutral_silent    safe flips that change no output at all
      improving_pairs   safe pairs whose joint flip lowers the loss (exact
                        and exhaustive: flip w1, then one backward pass scores
                        every w2)
      exits             of `walks` random walks over Δ = 0 flips (up to
                        walk_len steps each), how many reached a state with
                        an improving single flip
      exit_steps        their mean length when they did
    A state with no improving flip but reachable exits sits on a plateau; one
    whose walks find no exit is (as far as the walks can tell) a true local
    optimum for single flips. The net is left unchanged."""
    rng = random.Random(seed)
    start = net.get_state()
    wids = list(net.all_weight_ids())
    err = errors_mask(net, pd)
    loss = err.bit_count()
    deltas = flip_deltas(net, pd, err)
    safe = _safe(net, wids)
    res = {"loss": loss,
           "improving": sum(1 for w in safe if deltas.get(w, 0) < 0),
           "neutral_changing": sum(1 for w in safe if w in deltas and deltas[w] == 0),
           "neutral_silent": sum(1 for w in safe if w not in deltas)}

    pairs = 0
    for w1 in safe:
        net.flip_weight(w1)
        e1 = errors_mask(net, pd)
        l1 = e1.bit_count()
        d1 = flip_deltas(net, pd, e1)
        for w2 in safe:
            if w2 <= w1 or not net.is_safe_flip(w2):
                continue
            if l1 + d1.get(w2, 0) < loss:
                pairs += 1
        net.flip_weight(w1)
    res["improving_pairs"] = pairs

    exits, lengths = 0, []
    for _ in range(walks):
        net.set_state(start)
        for t in range(walk_len + 1):
            e = errors_mask(net, pd)
            d = flip_deltas(net, pd, e)
            safe_now = _safe(net, wids)
            if any(d.get(w, 0) < 0 for w in safe_now):
                exits += 1
                lengths.append(t)
                break
            flat = [w for w in safe_now if d.get(w, 0) == 0]
            if not flat or t == walk_len:
                break
            net.flip_weight(flat[rng.randrange(len(flat))])
    res["exits"] = exits
    res["exit_steps"] = sum(lengths) / len(lengths) if lengths else None
    net.set_state(start)
    return res


# ─────────────────────────────────────────────────────────────────────────────
# 1. Tabu search
# ─────────────────────────────────────────────────────────────────────────────

def tabu_search(net, pd, max_steps=20000, seed=0, tenure=(5, 15),
                patience=2000, kick=8, kick_draw='lazy'):
    """Each step flips the best non-tabu safe weight — the one giving the
    lowest error count, ties broken at random — even if that is worse than
    now. A flipped weight stays tabu for a random tenure. Aspiration: a tabu
    flip is allowed if it beats the best loss so far. After `patience` steps
    without a new best, restart from the best state with `kick` random safe
    flips. kick_draw: as in rewrite_search ('lazy' by default since Step
    38)."""
    rng = random.Random(seed)
    r = Result()
    wids = list(net.all_weight_ids())
    err = errors_mask(net, pd)
    loss = err.bit_count()
    best, best_state, since = loss, net.get_state(), 0
    tabu_until = {}
    r.note(loss, 0)
    for step in range(1, max_steps + 1):
        if loss == 0:
            break
        r.steps = step
        deltas = flip_deltas(net, pd, err)
        best_delta, choice, n_tied = None, None, 0
        for w in wids:
            if not net.is_safe_flip(w):
                continue
            d = deltas.get(w, 0)
            if tabu_until.get(w, 0) > step and loss + d >= best:
                continue
            if best_delta is None or d < best_delta:
                best_delta, choice, n_tied = d, w, 1
            elif d == best_delta:
                n_tied += 1
                if rng.randrange(n_tied) == 0:
                    choice = w
        if choice is None:
            break
        net.flip_weight(choice)
        tabu_until[choice] = step + rng.randint(*tenure)
        err = errors_mask(net, pd)
        loss = err.bit_count()
        r.note(loss, step)
        if loss < best:
            best, best_state, since = loss, net.get_state(), 0
        else:
            since += 1
            if since >= patience:
                net.set_state(best_state)
                _kick(net, rng, wids, kick, kick_draw)
                err = errors_mask(net, pd)
                loss = err.bit_count()
                tabu_until.clear()
                since = 0
    if loss > best:
        net.set_state(best_state)
    return r.as_dict()


def _kick(net, rng, wids, n, draw='lazy'):
    """Flip n safe weights, the first n safe ones of a uniformly random
    order of all weights. draw='shuffle' (the original) shuffles the whole
    list — one random draw per weight; draw='lazy' (README Step 38) draws
    distinct weights one at a time until n safe ones are found. Both pick
    from the same distribution; for a given seed they pick different
    weights."""
    if draw == 'shuffle':
        for w in rng.sample(wids, len(wids)):
            if n == 0:
                break
            if net.is_safe_flip(w):
                net.flip_weight(w)
                n -= 1
        return
    N = len(wids)
    seen = set()
    while n > 0 and len(seen) < N:
        i = rng.randrange(N)
        if i in seen:
            continue
        seen.add(i)
        w = wids[i]
        if net.is_safe_flip(w):
            net.flip_weight(w)
            n -= 1


# ─────────────────────────────────────────────────────────────────────────────
# 2. Simulated annealing with an integer acceptance rule
# ─────────────────────────────────────────────────────────────────────────────

def anneal(net, pd, max_steps=200000, seed=0, c_start=2, c_end=40, cycles=4):
    """Metropolis on single safe flips. A proposal adding Δ > 0 errors is
    accepted iff ⌈Δ·c/4⌉ random bits are all 0 (probability 2^(−Δc/4),
    rounded up to whole bits); Δ ≤ 0 is always accepted. c rises linearly
    from c_start to c_end within each of `cycles` equal cycles; each cycle
    after the first starts from the best state so far. Only integers and
    random bits are involved — no real-valued temperature."""
    rng = random.Random(seed)
    r = Result()
    wids = list(net.all_weight_ids())
    err = errors_mask(net, pd)
    loss = err.bit_count()
    best, best_state = loss, net.get_state()
    deltas = None
    per_cycle = max(1, max_steps // cycles)
    r.note(loss, 0)
    for step in range(1, max_steps + 1):
        if loss == 0:
            break
        r.steps = step
        pos = (step - 1) % per_cycle
        if pos == 0 and step > 1:
            net.set_state(best_state)
            err = errors_mask(net, pd)
            loss, deltas = err.bit_count(), None
        c = c_start + (c_end - c_start) * pos // per_cycle
        w = wids[rng.randrange(len(wids))]
        if not net.is_safe_flip(w):
            continue
        if deltas is None:
            deltas = flip_deltas(net, pd, err)
        d = deltas.get(w, 0)
        if d > 0:
            bits = (d * c + 3) // 4
            if rng.getrandbits(bits) != 0:
                continue
        net.flip_weight(w)
        err = errors_mask(net, pd)
        loss, deltas = err.bit_count(), None
        r.note(loss, step)
        if loss < best:
            best, best_state = loss, net.get_state()
    if loss > best:
        net.set_state(best_state)
    return r.as_dict()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Neuron mask rewrites (Boolean target propagation)
# ─────────────────────────────────────────────────────────────────────────────

def _neurons(net):
    out = [(k, j) for k, w in enumerate(net.layer_widths) for j in range(w)]
    return out + [('out', None)]


_BLOCKED = -(1 << 60)            # add gain of a literal a swap may not bring in


def _best_mask(lits, req1, req0, full, is_and, current, forbid_pairs, arr=None,
               extra_starts=(), swaps=False, only_from=None):
    """Greedy: the set of literal indices whose AND (or OR) agrees with the
    most rows of req1 (want 1) and req0 (want 0). Hill-climbs by single
    literal additions and removals (the best strict gain each time, first in
    literal order on ties) from the empty mask and from `current`; returns
    the better (mask, score). Additions are scored incrementally: one AND /
    OR with the literal and two popcounts. `arr`: the literals as a NumPy
    (literals × words) uint64 array; if given, every addition of one climb
    step is scored in one vectorized pass (same result).

    swaps (README Step 41): when no addition or removal gains, apply the
    best swap (literal p out, q in) if one gains, and climb on; ties go to
    the lowest p, then the lowest q. only_from: climb from these masks
    instead of from the empty and the current one."""
    req0 = req0 & full
    if arr is not None:
        nbytes = arr.shape[1] * 8

        def words(x):
            return _np.frombuffer(x.to_bytes(nbytes, 'little'), dtype=_np.uint64)

        def add_gains(v):
            if is_and:
                a, b = req0 & v, req1 & v
                ca = _np.bitwise_count(arr & words(a)).sum(axis=1, dtype=_np.int64)
                cb = _np.bitwise_count(arr & words(b)).sum(axis=1, dtype=_np.int64)
                return (a.bit_count() - b.bit_count()) - ca + cb
            off = ~v & full
            c1 = _np.bitwise_count(arr & words(req1 & off)).sum(axis=1, dtype=_np.int64)
            c0 = _np.bitwise_count(arr & words(req0 & off)).sum(axis=1, dtype=_np.int64)
            return c1 - c0

    def value(mask):
        if is_and:
            v = full
            for i in mask:
                v &= lits[i]
        else:
            v = 0
            for i in mask:
                v |= lits[i]
        return v

    def best_swap(mask, v, without, add):
        """(gain, p, q, new value) of the best swap, or None if none gains.
        Without p the value changes on the rows D that only p decides, and
        q's effect splits into its add gain (off D) and a part on D:
        AND: add(q) + |req1 & D & q| - |req0 & D & q|
        OR:  add(q) + |req0 & D & ~q| - |req1 & D & ~q|
        `add`: every literal's add gain at v (Python path: None for those in
        the mask or whose complement is; NumPy path: raw, blocked here)."""
        top, found = 0, None
        if arr is not None:
            raw, add = add, add.copy()
            blocked = list(mask) + [forbid_pairs[i] for i in mask if i in forbid_pairs]
            add[blocked] = _BLOCKED
        for p in sorted(mask):
            w = without[p]
            D = (w & ~v) if is_and else (v & ~w)
            up, down = (req1 & D, req0 & D) if is_and else (req0 & D, req1 & D)
            n_up = up.bit_count()
            np_ = forbid_pairs.get(p)            # p -> its complement: allowed
            if np_ in mask:                      # (unless a start mask held both)
                np_ = None
            if arr is not None:
                if np_ is not None:
                    add[np_] = raw[np_]
                qs = _np.flatnonzero(add > top - n_up)
                a = add[qs]
                if np_ is not None:
                    add[np_] = _BLOCKED
                if not len(qs):
                    continue
                # the rows q loses first: the removal of p alone doesn't gain,
                # so they are the larger set and rule out most literals
                x = words(down)
                sub = arr & x if 2 * len(qs) > len(arr) else arr[qs] & x
                c = _np.bitwise_count(sub).sum(axis=1, dtype=_np.int64)
                if len(c) > len(qs):
                    c = c[qs]
                a = a - c if is_and else a - down.bit_count() + c
                keep = _np.flatnonzero(a > top - n_up)
                if not len(keep):
                    continue
                qs, a = qs[keep], a[keep]
                c = _np.bitwise_count(arr[qs] & words(up)).sum(axis=1, dtype=_np.int64)
                g = a + c if is_and else a + n_up - c
                t = int(_np.argmax(g))
                if g[t] > top:
                    top, found = int(g[t]), (p, int(qs[t]))
                continue
            for q, a in enumerate(add):
                if q == np_:
                    a = ((req0 & v).bit_count() - (req1 & v).bit_count() if is_and else
                         (req1 & ~v).bit_count() - (req0 & ~v).bit_count())
                if a is None or a + n_up <= top:
                    continue
                x = lits[q] if is_and else ~lits[q]
                g = a + (up & x).bit_count() - (down & x).bit_count()
                if g > top:
                    top, found = g, (p, q)
        if found is None:
            return None
        p, q = found
        w = without[p]
        return top, p, q, (w & lits[q]) if is_and else (w | lits[q])

    def climb(mask):
        mask = set(mask)
        v = value(mask)
        s = (req1 & v).bit_count() + (req0 & ~v).bit_count()
        while True:
            best_gain, best_i = 0, None
            # removals: the value without literal i, via prefix/suffix
            order = sorted(mask)
            without = {}
            if order:
                pre = [full if is_and else 0]
                for i in order:
                    pre.append((pre[-1] & lits[i]) if is_and else (pre[-1] | lits[i]))
                suf = full if is_and else 0
                for t in range(len(order) - 1, -1, -1):
                    without[order[t]] = (pre[t] & suf) if is_and else (pre[t] | suf)
                    suf = (suf & lits[order[t]]) if is_and else (suf | lits[order[t]])
            if arr is not None:
                g = add_gains(v)
                if swaps:
                    add = g.copy()              # before members are overwritten
                for i in mask:
                    w = without[i]
                    g[i] = ((req1 & w).bit_count() + (req0 & ~w).bit_count()) - s
                for p in mask:                  # pairs are symmetric
                    i = forbid_pairs.get(p)
                    if i is not None and i not in mask:
                        g[i] = 0
                i = int(_np.argmax(g))
                if g[i] > 0:
                    best_gain, best_i = int(g[i]), i
                lits_loop = ()
            else:
                lits_loop = range(len(lits))
                if swaps:
                    add = [None] * len(lits)
            for i in lits_loop:
                if i in mask:
                    w = without[i]
                    g = ((req1 & w).bit_count() + (req0 & ~w).bit_count()) - s
                else:
                    p = forbid_pairs.get(i)
                    if p is not None and p in mask:
                        continue
                    if is_and:
                        lost = v & ~lits[i]             # rows switched off
                        g = (req0 & lost).bit_count() - (req1 & lost).bit_count()
                    else:
                        won = lits[i] & ~v              # rows switched on
                        g = (req1 & won).bit_count() - (req0 & won).bit_count()
                    if swaps:
                        add[i] = g
                if g > best_gain:
                    best_gain, best_i = g, i
            if best_i is None:
                swap = best_swap(mask, v, without, add) if swaps and mask else None
                if swap is None:
                    return mask, s
                gain, p, q, v = swap
                mask.discard(p)
                mask.add(q)
                s += gain
                continue
            if best_i in mask:
                mask.discard(best_i)
                v = without[best_i]
            else:
                mask.add(best_i)
                v = (v & lits[best_i]) if is_and else (v | lits[best_i])
            s += best_gain

    if only_from is not None:
        return max((climb(set(m)) for m in only_from), key=lambda t: t[1])
    a = climb(set())
    b = climb(set(current))
    best = max(a, b, key=lambda t: t[1])
    for start in extra_starts:              # README Step 39: multi-start climbs
        c = climb(set(start))
        if c[1] > best[1]:
            best = c
    return best


_FORBID = {}


def _top_single_literals(lits, req1, req0, full, is_and, n):
    """The n literals whose one-literal mask agrees with the most target
    rows (ties to the lower index)."""
    req0 = req0 & full
    scores = []
    for i, l in enumerate(lits):
        v = l if is_and else l
        scores.append(((req1 & v).bit_count() + (req0 & ~v).bit_count(), -i))
    top = sorted(range(len(lits)), key=lambda i: scores[i], reverse=True)[:n]
    return top


def _forbid_map(width):
    """{literal: its complement} for a layer with `width` literals."""
    f = _FORBID.get(width)
    if f is None:
        m = width // 2
        f = _FORBID[width] = {i: (i + m if i < m else i - m) for i in range(2 * m)}
    return f


# Row restriction (README Step 38): a neuron's climb only ever counts rows
# where it decides the output, so it can run on those rows alone. Used when
# they are at most this share of all rows (and NumPy is in use).
ROWS_MAX_SHARE = 0.5


class _LazyLits:
    """Literals of a row-restricted climb, as Python ints, made on demand
    (the climb only needs the few in its mask)."""
    __slots__ = ('packed', 'cache')

    def __init__(self, packed):
        self.packed, self.cache = packed, {}

    def __len__(self):
        return self.packed.shape[0]

    def __getitem__(self, i):
        v = self.cache.get(i)
        if v is None:
            v = self.cache[i] = int.from_bytes(self.packed[i].tobytes(), 'little')
        return v


def _unpack_int(x, nbytes):
    return _np.unpackbits(_np.frombuffer(x.to_bytes(nbytes, 'little'), dtype=_np.uint8),
                          bitorder='little')


def _restrict(cache, k, arr, sens, ints):
    """The layer's literals and the given row masks restricted to the rows
    of `sens`, renumbered 0..S-1 in row order."""
    nbytes = arr.shape[1] * 8
    bits = cache[4].get(('bits', k))
    if bits is None:
        bits = cache[4][('bits', k)] = _np.unpackbits(arr.view(_np.uint8), axis=1,
                                                       bitorder='little')
    idx = _np.flatnonzero(_unpack_int(sens, nbytes))
    S = len(idx)
    nw = (S + 63) // 64
    sub = bits[:, idx]
    packed = _np.packbits(sub, axis=1, bitorder='little')
    if packed.shape[1] < nw * 8:
        packed = _np.pad(packed, ((0, 0), (0, nw * 8 - packed.shape[1])))
    arr_r = _np.ascontiguousarray(packed).view(_np.uint64)
    out = []
    for x in ints:
        b = _np.packbits(_unpack_int(x, nbytes)[idx], bitorder='little')
        out.append(int.from_bytes(b.tobytes(), 'little'))
    return _LazyLits(packed), arr_r, out, (1 << S) - 1


def _mask_value(lits, mask, full, is_and):
    """The value (row mask) of the AND (or OR) of the literals in `mask`."""
    if is_and:
        v = full
        for i in mask:
            v &= lits[i]
    else:
        v = 0
        for i in mask:
            v |= lits[i]
    return v


def _rewrite_given(lits, cur_val, sens, wrong, full, is_and, current, forbid, arr=None,
                   starts=(), climb_on=None, swaps=False):
    """The best greedy mask for one neuron whose say over the output is
    `sens` (rows where flipping its value flips the output), with `wrong`
    the rows the output currently gets wrong (README Steps 35, 40). On its
    say rows it should take the value that makes the output right; the
    climb picks the mask agreeing with most of them. Returns (new loss,
    sorted mask, the neuron's new value, the new wrong rows) — exact, since
    only this neuron's value changes. climb_on: (lits, arr, req1, req0,
    full) to climb on instead (the row-restricted climb of Step 38). swaps:
    let the climb swap literals too (Step 41)."""
    want = (cur_val ^ wrong) & full
    req1 = sens & want
    req0 = sens & ~want & full
    if climb_on is None:
        mask, sc = _best_mask(lits, req1, req0, full, is_and, current, forbid, arr, starts,
                              swaps)
    else:
        lr, ar, r1, r0, fr = climb_on(req1, req0)
        mask, sc = _best_mask(lr, r1, r0, fr, is_and, current, forbid, ar, starts,
                              swaps)
    new_loss = (wrong & ~sens).bit_count() + sens.bit_count() - sc
    v = _mask_value(lits, mask, full, is_and)
    return new_loss, tuple(sorted(mask)), v, wrong ^ (sens & (v ^ cur_val))


def _neuron_job(step_in, k, j):
    """(lits, current value, say, is_and, current mask, forbid map) of one
    neuron of a StepInput, or None if it has no say on any row."""
    if k == 'out':
        return (list(step_in.vals[-1]), step_in.base, step_in.full, False,
                set(step_in.masks['out']), {})
    sens = step_in.sens[k][j]
    if not sens:
        return None
    lits = step_in.lits[k]
    return (lits, step_in.vals[k][j], sens, step_in.kinds[k] == 'and',
            set(step_in.masks[k][j]), _forbid_map(len(lits)))


def _single(step_in, loss_wrong, k, j, rows=False, multistart=False, swaps=False):
    """(new loss, sorted mask, new wrong rows) for neuron (k, j)'s best
    rewrite, or None if it has no say. Pure: reads only the StepInput."""
    job = _neuron_job(step_in, k, j)
    if job is None:
        return None
    lits, cur_val, sens, is_and, current, forbid = job
    full = step_in.full
    n_rows = full.bit_length()
    arr = _literal_array(step_in, k, lits, n_rows)
    starts, climb_on = (), None
    if multistart and k != 'out':
        # README Step 39: also climb from single literals — all of them
        # (multistart=True) or the `multistart` best-scoring ones alone
        if multistart is True:
            starts = [(i,) for i in range(len(lits))]
        else:
            want = (cur_val ^ loss_wrong) & full
            starts = [(i,) for i in _top_single_literals(lits, sens & want, sens & ~want & full,
                                                         full, is_and, int(multistart))]
    elif (rows and arr is not None and k != 'out'
            and sens.bit_count() <= ROWS_MAX_SHARE * n_rows):
        def climb_on(req1, req0):
            lits_r, arr_r, (r1, r0), full_r = _restrict(step_in, k, arr, sens, (req1, req0))
            return lits_r, arr_r, r1, r0, full_r
    nl, mask, _, new_wrong = _rewrite_given(lits, cur_val, sens, loss_wrong, full, is_and,
                                            current, forbid, arr, starts, climb_on, swaps)
    return nl, mask, new_wrong


def best_rewrite(net, pd, k, j, cache=None, rows=False, multistart=False, swaps=False):
    """(new loss, mask) for the best greedy rewrite of one neuron's mask
    (k = 'out': the output OR's selection out_w), or None if the neuron has
    no say on any row. `cache`: a StepInput from rewrite_cache(); computed
    here if not given. rows=True runs the climb on the neuron's decided
    rows only (Step 38; same result). swaps=True lets the climb swap
    literals (Step 41)."""
    if cache is None:
        cache = rewrite_cache(net, pd)
    res = _single(cache, cache.base ^ cache.y, k, j, rows, multistart, swaps)
    if res is None:
        return None
    return res[0], set(res[1])


class StepInput(NamedTuple):
    """Everything an update step reads (README Step 40, Design §4). The
    first five fields keep the positional layout of the Step 36-39 cache
    tuple. Masks are over cells — output o's rows in its own word-aligned
    block — which for the single output (n_out = 1) are just the rows."""
    sens: list          # sens[k][j]: cells where flipping neuron j of layer k flips the output
    lits: list          # lits[k]: layer k's augmented literals (signals, then complements)
    vals: list          # vals[k][j]: neuron values (rows)
    base: int           # network output (cells)
    arrays: dict        # per-step NumPy literal arrays, made on first use
    ctx: object         # circuits.SensContext, for joint requests
    masks: dict         # masks[k][j]: current literal tuple; masks['out']: selected last-layer neurons
    kinds: list         # kinds[k]: 'and' / 'or'
    y: int              # labels (cells)
    full: int           # all cells
    n_out: int          # outputs (1)


class Edit(NamedTuple):
    k: object           # layer index, or 'out' (the output OR's selection)
    j: int              # neuron; for 'out', the output index (0)
    mask: tuple         # sorted literal indices (for 'out': last-layer neurons)


class Rewrite(NamedTuple):
    new_loss: int
    edits: tuple        # one Edit (single rewrite), several in one layer (joint) or
                        # in neighbouring layers (linked, Step 42)
    new_wrong: int      # predicted wrong cells after all edits


def rewrite_cache(net, pd, stats=None):
    """The StepInput of a rewrite step, from one exact backward pass (which
    includes the forward pass): every neuron's sensitivity, every layer's
    augmented inputs and outputs, the network output, a dict that collects
    each layer's literals as a NumPy array when first needed, the backward
    context for joint requests, and a snapshot of every neuron's mask."""
    ctx = net.sensitivity_context(pd, stats)
    masks = {k: [tuple(r) for r in layer.reqs()] for k, layer in enumerate(net.layers)}
    masks['out'] = tuple(j for j, w in enumerate(net.out_w) if w)
    return StepInput(ctx.sens, ctx.aug, ctx.outs, ctx.final_out, {}, ctx, masks,
                     list(net.kinds), pd.y_mask, pd.full, 1)


def _rewrite_of(step_in, k, j, nl, mask, new_wrong):
    return Rewrite(nl, (Edit(k, 0 if k == 'out' else j, tuple(sorted(mask))),), new_wrong)


def best_update(step_in, loss, joint=None, mode='plain', multistart=False, profile=None,
                swaps=False):
    """The best improving update from one StepInput (README Step 40): a
    Rewrite with the lowest new loss, or None if nothing lowers `loss`.
    Pure: reads only step_in. With joint=None, the single-neuron rewrite
    search of best_rewrite_step (same choice). mode: 'plain' or 'rows'
    (Step 38); multistart as in Step 39; swaps: single rewrites climb with
    swaps (Step 41), pairs don't."""
    if step_in.n_out != 1:
        raise NotImplementedError("one output only (README Step 40, Design §4)")
    sens_all = step_in.sens
    wrong = step_in.base ^ step_in.y
    order = []
    idx = 0                           # position in _neurons order (ties)
    for k, sk in enumerate(sens_all):
        for j, sens in enumerate(sk):
            if sens:
                if profile is not None:
                    profile['scored'] = profile.get('scored', 0) + 1
                lb = (wrong & ~sens).bit_count()
                if lb < loss:
                    order.append((lb, idx, k, j))
            idx += 1
    if profile is not None:
        profile['scored'] = profile.get('scored', 0) + 1
    if 0 < loss:
        order.append((0, idx, 'out', None))
    order.sort(key=lambda t: (t[0], t[1]))
    best = None                       # (new loss, idx, k, j, mask, new wrong)
    for lb, idx, k, j in order:
        if best is not None and (lb > best[0] or (lb == best[0] and idx > best[1])):
            if lb > best[0]:
                break
            continue
        res = _single(step_in, wrong, k, j, rows=(mode == 'rows'), multistart=multistart,
                      swaps=swaps)
        if profile is not None:
            profile['searched'] = profile.get('searched', 0) + 1
        if res is None:
            continue
        nl, mask, nw = res
        if nl < loss and (best is None or (nl, idx) < (best[0], best[1])):
            best = (nl, idx, k, j, mask, nw)
    single = None if best is None else _rewrite_of(step_in, best[2], best[3], best[0],
                                                   best[4], best[5])
    if joint is None:
        return single
    # pairs must beat the best single strictly: at equal loss, fewer edits
    pair = _pair_step(step_in, loss if single is None else single.new_loss, joint, profile)
    return single if pair is None else pair


def apply_rewrite(net, rw):
    """Apply every edit of a Rewrite to the net."""
    for e in rw.edits:
        _apply_mask(net, e.k, None if e.k == 'out' else e.j, e.mask)


def _literal_array(cache, k, lits, n_rows):
    """The layer's literals as a (literals × words) uint64 array, or None
    when the Python loop is used (no NumPy, USE_NUMPY off, or too small)."""
    if _np is None or not USE_NUMPY or len(cache) < 5 or not lits:
        return None
    nw = (n_rows + 63) // 64
    if len(lits) * nw < NUMPY_MIN_WORDS:
        return None
    arrays = cache[4]
    arr = arrays.get(k)
    if arr is None:
        nb = nw * 8
        arr = _np.frombuffer(b''.join(x.to_bytes(nb, 'little') for x in lits),
                             dtype=_np.uint64).reshape(len(lits), nw)
        arrays[k] = arr
    return arr


def best_rewrite_step(net, pd, loss, cache, profile=None, mode='plain', multistart=False):
    """The best improving rewrite over all neurons: (new loss, k, j, mask)
    with the lowest new loss, ties to the first neuron in _neurons order —
    or None if no rewrite lowers the loss. A neuron's rewrite can't end
    below its lower bound |wrong rows where it has no say| (it can at best
    get every row it decides right), so neurons are searched in order of
    that bound and skipped once it can't beat the best found (README Step
    37). Same answer as searching every neuron.

    mode (README Step 38): 'plain' climbs neuron by neuron; 'rows' climbs
    each on its decided rows only; 'batch' climbs all of a layer's
    candidate neurons together in one array pass per climb step (no
    bound-ordered early stop, only the lb < loss filter). Same answer."""
    if mode == 'batch' and _np is not None and USE_NUMPY:
        return _best_rewrite_step_batch(net, pd, loss, cache, profile)
    rw = best_update(cache, loss, mode=mode, multistart=multistart, profile=profile)
    if rw is None:
        return None
    (e,) = rw.edits
    return rw.new_loss, e.k, (None if e.k == 'out' else e.j), set(e.mask)


def brute_sensitivities(net, pd):
    """The definition of neuron sensitivity, computed the slow way: flip
    each hidden neuron on every row and re-simulate the layers after it
    (README Step 36). Same result as net.neuron_sensitivities(); used to
    check it and to time it against the one-pass backward."""
    full = pd.full
    raw = pd.aug_masks[:net.n_inputs]
    aug, outs = net._forward_cache(pd)

    def final(outputs):
        y = 0
        for j, w in enumerate(net.out_w):
            if w:
                y |= outputs[-1][j]
        return y

    base = final(outs)
    last = len(net.layers) - 1
    sens = []
    for k in range(last + 1):
        sk = []
        for j in range(net.layer_widths[k]):
            o = [list(x) for x in outs[:k + 1]]
            o[k][j] = ~o[k][j] & full
            for k2 in range(k + 1, last + 1):
                sig = net._signals(k2, o, raw)
                o.append(net._eval_layer(k2, sig + [~x & full for x in sig], full))
            sk.append((final(o) ^ base) & full)
        sens.append(sk)
    return sens


def brute_joint_sensitivity(net, pd, k, T):
    """Rows where flipping the neurons T of layer k together changes the
    output, by re-simulating the layers after k (README Step 40); the
    reference for Circuit.joint_sensitivities()."""
    full = pd.full
    raw = pd.aug_masks[:net.n_inputs]
    aug, outs = net._forward_cache(pd)

    def final(outputs):
        y = 0
        for j, w in enumerate(net.out_w):
            if w:
                y |= outputs[-1][j]
        return y

    o = [list(x) for x in outs[:k + 1]]
    for j in T:
        o[k][j] = ~o[k][j] & full
    for k2 in range(k + 1, len(net.layers)):
        sig = net._signals(k2, o, raw)
        o.append(net._eval_layer(k2, sig + [~x & full for x in sig], full))
    return (final(o) ^ final(outs)) & full


def _apply_mask(net, k, j, mask):
    if k == 'out':
        net.out_w = [int(i in mask) for i in range(len(net.out_w))]
        return
    layer = net.layers[k]
    for i in range(layer.input_width):
        layer.W[i][j] = int(i in mask)


def _step_update(net, pd, loss, cache, profile, mode, joint=None, swaps=False):
    """One step's best update as a Rewrite: the best single rewrite, and
    with `joint` (JointOpts) a pair rewrite if strictly better. Step 38's
    'batch' mode keeps its own single path, which reads the net and has no
    swaps (rewrite_search refuses the combination)."""
    if mode == 'batch' and _np is not None and USE_NUMPY:
        c = _best_rewrite_step_batch(net, pd, loss, cache, profile)
        single = None
        if c is not None:
            nl, k, j, mask = c
            lits, cur_val, sens, is_and = _neuron_job(cache, k, j)[:4]
            v = _mask_value(lits, mask, cache.full, is_and)
            new_wrong = (cache.base ^ cache.y) ^ (sens & (v ^ cur_val))
            single = _rewrite_of(cache, k, j, nl, mask, new_wrong)
        if joint is None:
            return single
        pair = _pair_step(cache, loss if single is None else single.new_loss, joint, profile)
        return single if pair is None else pair
    return best_update(cache, loss, joint=joint, mode=mode, profile=profile, swaps=swaps)


def _apply_checked(net, pd, rw):
    """Apply a Rewrite; the forward pass must give exactly the predicted
    wrong rows (README Step 40). Returns the new loss."""
    apply_rewrite(net, rw)
    err = errors_mask(net, pd)
    loss = err.bit_count()
    if loss != rw.new_loss:
        raise AssertionError(f"rewrite predicted {rw.new_loss} errors, got {loss}")
    if err != rw.new_wrong:
        raise AssertionError("rewrite predicted the wrong error rows")
    return loss


def rewrite_search(net, pd, max_steps=3000, seed=0, kick=8, patience=30,
                   max_time=None, profile=None, kick_draw='lazy',
                   mask_mode='plain', trace=None, multistart=False, joint=None,
                   joint_pool=6, joint_budget=8, joint_rounds=4, swaps=None,
                   linked=None, weighted=None, use_w=True):
    """Each step computes the best greedy mask rewrite of every neuron and
    applies the best one if it lowers the loss. When none does, flip `kick`
    random safe weights and continue; after `patience` kicks without a new
    best, restart the kicks from the best state.

    max_time: also stop after this many seconds (README Step 36; runs are
    then not reproducible step for step). profile: a dict that collects the
    time spent in the backward pass ('sens_s'), the mask searches
    ('masks_s') and everything else, the number of sensitive neurons
    ('scored'), how many of them had their mask searched ('searched'; the
    rest were ruled out by their bound, Step 37), the time in kicks and
    restarts ('kick_s'), and the backward pass's signal and stem counts.

    kick_draw: 'lazy' (default since Step 38: draws only the weights a kick
    uses) or 'shuffle' (Steps 35-37: shuffles all weights per kick; same
    distribution, but seed-exact reproduction of those steps needs it).
    mask_mode: 'plain', 'rows' or 'batch' (Step 38) — how each neuron's
    greedy climb is computed; all three give the same rewrites.
    trace: a list that gets (seconds, step, best loss) at every new best
    (README Step 39). multistart (Step 39): on a step where no rewrite
    improves, search again climbing each neuron from every single literal
    too (True) or from the n best single literals (an int), before
    kicking; 'restart' does the full version only when the search returns
    to its best state, once per best state.

    joint (README Step 40): also try pair rewrites — two neurons of one
    layer rewritten together, by joint Boolean target propagation (see
    _pair_step; joint_pool, joint_budget, joint_rounds are its JointOpts).
    'stuck': on a step where no single rewrite improves (after any per-step
    multistart), before kicking; 'restart': once per best state, when the
    search returns to it (after multistart='restart', if that is on);
    'always': every step, applied when strictly better than the best
    single. None (default): off, runs as before.

    swaps (README Step 41): let the greedy climb of single rewrites also
    swap one literal for another where no addition or removal gains.
    'always': in every climb; 'stuck': only on a step where the plain climbs
    find nothing, before any per-step multistart or pairs (profile counts
    these in 'swap_steps', and in 'swap_hits' those that found a rewrite).
    Multi-start and pair climbs stay plain. Not with mask_mode='batch',
    which has its own climb. None (default): off, runs as before.

    linked (README Step 42): 'stuck': on a step where the plain climbs (and
    swaps, if on) find nothing, try linked_step: an idle neuron rewritten
    together with one that reads it (AND layers that each read only the
    layer before). weighted: 'stuck': on such a step, first try weighted_step
    instead: single rewrites by the weighted climb. Both come before any
    per-step multistart or pairs, and are counted in the profile
    ('linked_steps', 'linked_hits', 'weighted_steps', 'weighted_hits', ...).
    use_w=False runs both without the scoring weight w (see
    _weighted_climb). None (default): off, runs as before.
    PROVISIONAL: both options use w, which is kept for now; whether it fits
    the project's Boolean rule is still open."""
    if joint not in (None, 'stuck', 'restart', 'always'):
        raise ValueError(f"joint must be None, 'stuck', 'restart' or 'always', not {joint!r}")
    if swaps not in (None, 'stuck', 'always'):
        raise ValueError(f"swaps must be None, 'stuck' or 'always', not {swaps!r}")
    if swaps and mask_mode == 'batch':
        raise ValueError("swaps don't work with mask_mode='batch'")
    if linked not in (None, 'stuck'):
        raise ValueError(f"linked must be None or 'stuck', not {linked!r}")
    if weighted not in (None, 'stuck'):
        raise ValueError(f"weighted must be None or 'stuck', not {weighted!r}")
    if linked:
        _check_linkable(net)
    jopts = JointOpts(joint_pool, joint_budget, joint_rounds) if joint else None
    tried_pair = float('inf')     # best loss already pair-searched at a restart
    rng = random.Random(seed)
    clock = time.perf_counter
    t_start = clock()
    r = Result()
    wids = list(net.all_weight_ids())
    loss = errors_mask(net, pd).bit_count()
    best, best_state, since = loss, net.get_state(), 0
    tried = float('inf')          # best loss already multi-started (Step 39)
    r.note(loss, 0)
    for step in range(1, max_steps + 1):
        if loss == 0:
            break
        if max_time is not None and clock() - t_start > max_time:
            break
        r.steps = step
        t0 = clock()
        cache = rewrite_cache(net, pd, profile)
        t1 = clock()
        cand = _step_update(net, pd, loss, cache, profile, mask_mode,
                            jopts if joint == 'always' else None, swaps == 'always')
        if cand is None and swaps == 'stuck':
            cand = best_update(cache, loss, mode=mask_mode, swaps=True)
            if profile is not None:
                profile['swap_steps'] = profile.get('swap_steps', 0) + 1
                profile['swap_hits'] = profile.get('swap_hits', 0) + (cand is not None)
        if cand is None and weighted == 'stuck':
            cand = weighted_step(cache, loss, use_w, profile)
        is_linked = False
        if cand is None and linked == 'stuck':
            cand = linked_step(cache, loss, use_w, profile=profile)
            is_linked = cand is not None
        if cand is None and multistart and multistart != 'restart':
            cand = best_update(cache, loss, multistart=multistart)
            if profile is not None:
                profile['multistart_steps'] = profile.get('multistart_steps', 0) + 1
                profile['multistart_hits'] = profile.get('multistart_hits', 0) + (cand is not None)
        if cand is None and joint == 'stuck':
            cand = _pair_step(cache, loss, jopts, profile)
        if profile is not None:
            profile['sens_s'] = profile.get('sens_s', 0) + t1 - t0
            profile['masks_s'] = profile.get('masks_s', 0) + clock() - t1
            profile['steps'] = profile.get('steps', 0) + 1
        if cand is not None:
            loss = _apply_checked(net, pd, cand)
            if profile is not None and len(cand.edits) > 1 and not is_linked:
                profile['pair_hits'] = profile.get('pair_hits', 0) + 1
        else:
            since += 1
            if profile is not None:
                profile['kicks'] = profile.get('kicks', 0) + 1
            t2 = clock()
            if since >= patience:
                net.set_state(best_state)
                since = 0
                c = None
                if multistart == 'restart' and best < tried:
                    # once per best state: climb from every literal (Step 39)
                    tried = best
                    c = best_update(rewrite_cache(net, pd), best, multistart=True)
                    if profile is not None:
                        profile['multistart_steps'] = profile.get('multistart_steps', 0) + 1
                        profile['multistart_hits'] = profile.get('multistart_hits', 0) + (c is not None)
                if c is None and joint == 'restart' and best < tried_pair:
                    # once per best state: pair rewrites (Step 40)
                    tried_pair = best
                    c = _pair_step(rewrite_cache(net, pd), best, jopts, profile)
                    if c is not None and profile is not None and len(c.edits) > 1:
                        profile['pair_hits'] = profile.get('pair_hits', 0) + 1
                if c is not None:
                    loss = _apply_checked(net, pd, c)
                    r.note(loss, step)
                    best, best_state = loss, net.get_state()
                    if trace is not None:
                        trace.append((clock() - t_start, step, best))
                    continue
            _kick(net, rng, wids, kick, kick_draw)
            if profile is not None:
                profile['kick_s'] = profile.get('kick_s', 0) + clock() - t2
            loss = errors_mask(net, pd).bit_count()
        r.note(loss, step)
        if loss < best:
            best, best_state, since = loss, net.get_state(), 0
            if trace is not None:
                trace.append((clock() - t_start, step, best))
    if loss > best:
        net.set_state(best_state)
    return r.as_dict()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Joint rewrites: two neurons of a layer together (README Step 40)
# ─────────────────────────────────────────────────────────────────────────────
#
# For neurons a, b of one layer, the exact backward pass gives C_a, C_b (rows
# where flipping one changes the output) and C_ab (flipping both). Neither
# reads the other, so their new values are just their new masks, and with
# da, db the rows where each value changes, the output changes exactly on
# Δ(da, db). Given b's new mask, a's say and the wrong rows are exact too
# (_conditional), so the single-neuron climb runs unchanged on them. A pair
# rewrite first climbs one neuron on optimistic targets (what it should do
# if the other were free on every row), then alternates conditional climbs.

def _pair_change(C_a, C_b, C_ab, da, db):
    """Rows where the output changes when a's value changes on da and b's on db."""
    return (da & ~db & C_a) | (~da & db & C_b) | (da & db & C_ab)


def _conditional(C_self, C_other, C_ab, W, d_other):
    """(say, wrong rows) of one neuron of a pair, given the other's value
    changes on d_other: its say is where its flip still changes the output,
    the wrong rows are those with the other's change applied."""
    return ((~d_other & C_self) | (d_other & (C_other ^ C_ab)), W ^ (d_other & C_other))


def _optimistic(C_self, C_other, C_ab, W, full):
    """(say, wrong rows) for one neuron of a pair if the other could take
    the best value on every row: on rows where only one of its two values
    can end right, it should take that one ('wrong' = it must flip)."""
    ok0 = (~W | ~(W ^ C_other)) & full                   # keep: right for some move of the other
    ok1 = (~(W ^ C_self) | ~(W ^ C_ab)) & full           # flip: likewise
    S = ok0 ^ ok1
    return S, S & ok1


def _separable(C_a, C_b, C_ab):
    """The pair's loss splits into two independent single rewrites: no row
    on which both have a say, and flipping both = flipping each."""
    return not (C_a & C_b) and C_ab == (C_a | C_b)


def best_pair_rewrite(step_in, loss_threshold, k, pair, C_ab, rounds=4, trace=None):
    """The best joint rewrite of neurons pair = (a, b), a < b, of layer k,
    as a Rewrite with new loss below loss_threshold, or None (README Step
    40, Design §2). For each order (first, second): climb `first` on its
    optimistic targets, then climb `second` given first's new values, then
    `first` given second's, ... keeping a new mask only if it lowers the
    exact loss, until a round gains nothing or after `rounds` rounds. The
    better order wins (ties: (a, b)). Edits list only neurons whose mask
    changed. trace: a list that gets, per order, the exact loss after the
    optimistic proposal and after each accepted-or-not conditional climb."""
    a, b = pair
    full = step_in.full
    W = step_in.base ^ step_in.y
    lits = step_in.lits[k]
    is_and = step_in.kinds[k] == 'and'
    forbid = _forbid_map(len(lits))
    arr = _literal_array(step_in, k, lits, full.bit_length())
    C = {a: step_in.sens[k][a], b: step_in.sens[k][b]}
    cur = {a: step_in.vals[k][a], b: step_in.vals[k][b]}
    orig = {a: tuple(step_in.masks[k][a]), b: tuple(step_in.masks[k][b])}

    def climb(q, S, Wq, mask):
        return _rewrite_given(lits, cur[q], S, Wq, full, is_and, set(mask), forbid, arr)

    best = None                                   # (loss, masks, new wrong)
    for first, second in ((a, b), (b, a)):
        masks, d = dict(orig), {a: 0, b: 0}
        S, Wo = _optimistic(C[first], C[second], C_ab, W, full)
        if S:
            _, m, v, _ = climb(first, S, Wo, orig[first])
            masks[first], d[first] = m, (v ^ cur[first]) & full
        new_wrong = W ^ _pair_change(C[a], C[b], C_ab, d[a], d[b])
        L = new_wrong.bit_count()
        t = [L] if trace is not None else None
        for _ in range(rounds):
            gained = False
            for q, o in ((second, first), (first, second)):
                S, Wq = _conditional(C[q], C[o], C_ab, W, d[o])
                if S:
                    nl, m, v, nw = climb(q, S, Wq, masks[q])
                    if nl < L:
                        L, masks[q], d[q], new_wrong, gained = nl, m, (v ^ cur[q]) & full, nw, True
                if t is not None:
                    t.append(L)
            if not gained:
                break
        if t is not None:
            trace.append(t)
        if best is None or L < best[0]:
            best = (L, masks, new_wrong)
    L, masks, new_wrong = best
    if L >= loss_threshold:
        return None
    edits = tuple(Edit(k, q, masks[q]) for q in (a, b) if masks[q] != orig[q])
    if not edits:
        return None
    return Rewrite(L, edits, new_wrong)


class JointOpts(NamedTuple):
    """Pair-step settings (README Step 40): per-layer pool of candidate
    neurons, most pairs climbed per step, alternation rounds per pair."""
    pool: int = 6
    budget: int = 8
    rounds: int = 4


def _pair_step(step_in, threshold, opts, profile=None):
    """The best pair rewrite with new loss below `threshold`, or None
    (README Step 40, Design §1). Per layer, the pool is the first
    `opts.pool` sensitive neurons by their single bound |W & ~C_j|, ties to
    the lower index. All the pools' pairs
    get their joint masks in one batched request; pairs whose loss splits
    into two single rewrites are skipped; the rest are climbed in order of
    the exact pair bound |W & ~(C_a | C_b | C_ab)| until it can't beat the
    best found, or `opts.budget` pairs have been climbed. Ties: the first
    found."""
    clock = time.perf_counter
    t0 = clock()
    sens = step_in.sens
    W = step_in.base ^ step_in.y
    reqs = []
    for k, sk in enumerate(sens):
        # no `bound < loss` filter: a pair can fix rows neither neuron
        # decides alone (on C_ab only) — the XOR case of Design §0
        cands = sorted(((W & ~c).bit_count(), j) for j, c in enumerate(sk) if c)
        js = sorted(j for _, j in cands[:opts.pool])
        reqs += [(k, (a, b)) for a, b in itertools.combinations(js, 2)]
    if not reqs:
        if profile is not None:
            profile['pair_steps'] = profile.get('pair_steps', 0) + 1
        return None
    t1 = clock()
    joint = step_in.ctx.joint(reqs)
    t2 = clock()
    order, skipped = [], 0
    for (k, (a, b)), C_ab in zip(reqs, joint):
        C_a, C_b = sens[k][a], sens[k][b]
        if _separable(C_a, C_b, C_ab):
            skipped += 1
            continue
        order.append(((W & ~(C_a | C_b | C_ab)).bit_count(), k, a, b, C_ab))
    order.sort(key=lambda t: t[:4])
    best, best_loss, searched = None, threshold, 0
    for lb, k, a, b, C_ab in order:
        if lb >= best_loss or searched >= opts.budget:
            break
        searched += 1
        rw = best_pair_rewrite(step_in, best_loss, k, (a, b), C_ab, opts.rounds)
        if rw is not None:
            best, best_loss = rw, rw.new_loss
    if profile is not None:
        for key, v in (('pair_steps', 1), ('pairs_traced', len(reqs)), ('pairs_skipped', skipped),
                       ('pairs_searched', searched), ('trace_s', t2 - t1),
                       ('pair_s', clock() - t0)):
            profile[key] = profile.get(key, 0) + v
    return best


# ─────────────────────────────────────────────────────────────────────────────
# 5. Linked rewrites: an idle neuron and one that reads it (README Step 42)
# ─────────────────────────────────────────────────────────────────────────────
#
# PROVISIONAL: the scoring weight w is kept for now. Whether it fits the
# project's Boolean rule is still open (README Step 42).
#
# w lives in _weighted_climb and nowhere else. It is an
# integer that only ranks candidate masks; no network ever holds or reads it.
# What depends on it: linked_step and weighted_step below, and
# baselines.RuleList. All three take use_w=False, which leaves w = 1, the
# plain count of rows, throughout.

def _weighted_climb(lits, P, N, full, forbid, arr=None, use_w=True, start=(), stages=None):
    """(mask, gain): a set of literals whose AND `a` is 1 on many rows of P
    and few of N. Climbs by single additions and removals (the best strict
    gain each time, first in literal order on ties) on w*|P & a| - |N & a|,
    from the mask `start` with w = max(1, |N| // |P|), then halves w and
    climbs on from there, down to w = 1. Returns the best true gain
    |P & a| - |N & a| seen at the end of a stage (the first on ties).
    use_w=False: only the w = 1 stage. stages: a list of (weight of P,
    weight of N) to climb with instead. `arr`: the literals as a NumPy array
    (same result). No mask gets a literal together with its complement.

    PROVISIONAL: w is kept for now; whether it fits the project's Boolean
    rule is still open (README Step 42)."""
    if stages is None:
        w = max(1, N.bit_count() // P.bit_count()) if use_w and P else 1
        stages = []
        while w:
            stages.append((w, 1))
            w //= 2
    if arr is not None:
        nbytes = arr.shape[1] * 8

        def counts(x):
            x = _np.frombuffer(x.to_bytes(nbytes, 'little'), dtype=_np.uint64)
            return _np.bitwise_count(arr & x).sum(axis=1, dtype=_np.int64)
    else:
        def counts(x):
            return [(x & l).bit_count() for l in lits]
    mask = set(start)
    v = _mask_value(lits, mask, full, True)
    moved, best = True, None
    for wp, wn in stages:
        while True:
            if moved:                   # row counts don't depend on the weights
                p, n = (P & v).bit_count(), (N & v).bit_count()
                cp, cn = counts(P & v), counts(N & v)       # after adding each literal
                without = {}                                # after removing one
                for i in mask:
                    u = _mask_value(lits, mask - {i}, full, True)
                    without[i] = u, (P & u).bit_count(), (N & u).bit_count()
                blocked = [forbid[i] for i in mask if i in forbid]
                moved = False
            s = wp * p - wn * n
            if arr is not None:
                g = wp * cp - wn * cn - s
                g[blocked] = 0
                for i, (_, pu, nu) in without.items():
                    g[i] = wp * pu - wn * nu - s
                i = int(_np.argmax(g))
                gain = int(g[i])
            else:
                g = [wp * a - wn * b - s for a, b in zip(cp, cn)]
                for i in blocked:
                    g[i] = 0
                for i, (_, pu, nu) in without.items():
                    g[i] = wp * pu - wn * nu - s
                gain = max(g)
                i = g.index(gain)
            if gain <= 0:
                break
            if i in mask:
                mask.discard(i)
                v = without[i][0]
            else:
                mask.add(i)
                v &= lits[i]
            moved = True
        if best is None or p - n > best[1]:
            best = tuple(sorted(mask)), p - n
    return best


def weighted_step(step_in, loss, use_w=True, profile=None):
    """The best single rewrite with each AND neuron's mask found by the
    weighted climb (README Step 42), or None if none lowers `loss`. OR
    neurons and the output's selection are left to the plain step.
    PROVISIONAL: depends on the weight w (see _weighted_climb)."""
    wrong, full = step_in.base ^ step_in.y, step_in.full
    order = sorted(((wrong & ~sens).bit_count(), k, j)
                   for k, sk in enumerate(step_in.sens) if step_in.kinds[k] == 'and'
                   for j, sens in enumerate(sk) if sens)
    best, best_loss = None, loss
    for lb, k, j in order:
        if lb >= best_loss:
            break
        lits, cur, sens, _, _, forbid = _neuron_job(step_in, k, j)
        want = cur ^ wrong
        P, N = sens & want, sens & ~want
        if not P:                       # nothing to weigh: the plain climb's case
            continue
        arr = _literal_array(step_in, k, lits, full.bit_length())
        mask, _ = _weighted_climb(lits, P, N, full, forbid, arr, use_w)
        new_wrong = wrong ^ (sens & (_mask_value(lits, mask, full, True) ^ cur))
        if new_wrong.bit_count() < best_loss:
            best_loss = new_wrong.bit_count()
            best = _rewrite_of(step_in, k, j, best_loss, mask, new_wrong)
    if profile is not None:
        profile['weighted_steps'] = profile.get('weighted_steps', 0) + 1
        profile['weighted_hits'] = profile.get('weighted_hits', 0) + (best is not None)
    return best


def _check_linkable(net):
    """Linked rewrites are built for AND layers that each read exactly the
    layer before; refuse anything else."""
    if (any(kind != 'and' for kind in net.kinds) or any(net.skips[1:])
            or any(list(net.sources[k]) != [k - 1] for k in range(1, len(net.layers)))):
        raise NotImplementedError("linked rewrites need AND layers that each read only the "
                                  "layer before (README Step 42)")


def _idle_neurons(step_in):
    """idle[k]: the neurons of layer k that nothing with a path to the output
    reads. Rewriting one alone never changes the output."""
    live, idle = set(step_in.masks['out']), []
    for k in range(len(step_in.vals) - 1, -1, -1):
        idle.append([j for j in range(len(step_in.vals[k])) if j not in live])
        if k:
            m = len(step_in.vals[k - 1])
            live = {i % m for j in live for i in step_in.masks[k][j]}
    return idle[::-1]


LINKED_KINDS = ('new', 'block', 'replace')


def linked_step(step_in, loss, use_w=True, kinds=LINKED_KINDS, profile=None):
    """The best linked rewrite, or None if none lowers `loss` (README Step
    42). An idle neuron a of layer k gets a new mask, and one that reads it
    changes with it:

      'new'      a new term: a passes up through one idle neuron per layer,
                 each reading only the one below; the last, b, is one whose
                 removal changes no output row, and the output selects it.
      'block'    a neuron b of layer k + 1 becomes b & ~a.
      'replace'  b drops one input and reads a, or ~a, instead.

    a's targets are the rows where b then decides the output right or wrong.
    a was idle, so nothing but b changes, and the new wrong rows are exact.
    On the rows `s` where b decides the output it should be b ^ wrong; for a
    last-layer b that is the label. Candidates are searched in order of the
    errors a perfect a would leave; ties go to the first found. Pure: reads
    only step_in. PROVISIONAL: a's mask is found with the weight w (see
    _weighted_climb) unless use_w=False."""
    if step_in.n_out != 1:
        raise NotImplementedError("one output only (README Step 40, Design §4)")
    _check_linkable(step_in.ctx.net)
    full, base, y, masks, vals = (step_in.full, step_in.base, step_in.y, step_in.masks,
                                  step_in.vals)
    wrong, last = base ^ y, len(vals) - 1
    idle = _idle_neurons(step_in)
    cands = []          # (bound, order, k, P, N, start mask or None, finish(mask, value))

    def add(bound, k, P, N, start, finish):
        if P and bound < loss:
            cands.append((bound, len(cands), k, P, N, start, finish))

    def on_b(k, j, a, sens, cur, keep, v, reads_a):
        """finish() for a reader b = (k + 1, j) that becomes v & a or v & ~a."""
        m = len(vals[k])

        def finish(mask, va):
            new = v & (va if reads_a else ~va)
            b_mask = tuple(sorted(keep + [a if reads_a else a + m]))
            return (Edit(k, a, mask), Edit(k + 1, j, b_mask)), wrong ^ (sens & (new ^ cur))
        return finish

    def on_new(k, chain):
        def finish(mask, va):
            edits = [Edit(k, chain[0], mask)]
            edits += [Edit(k + 1 + t, c, (chain[t],)) for t, c in enumerate(chain[1:])]
            out = tuple(sorted(set(masks['out']) | {chain[-1]}))
            return tuple(edits) + (Edit('out', 0, out),), (base | va) ^ y
        return finish

    spare = [j for j, val in enumerate(vals[last]) if not val & step_in.sens[last][j]]
    for k in range(last):
        if not idle[k]:
            continue
        a, m = idle[k][0], len(vals[k])
        if 'new' in kinds and spare and all(idle[k + 1:last]):
            P = y & ~base
            add(loss - P.bit_count(), k, P, full & ~(y | base), None,
                on_new(k, [i[0] for i in idle[k:last]] + spare[:1]))
        for j, sens in enumerate(step_in.sens[k + 1]):
            if not sens:
                continue
            cur, mask_b = vals[k + 1][j], list(masks[k + 1][j])
            want = cur ^ wrong
            if 'block' in kinds:
                P = sens & cur & ~want
                add(loss - P.bit_count(), k, P, sens & cur & want, None,
                    on_b(k, j, a, sens, cur, mask_b, cur, False))
            if 'replace' not in kinds:
                continue
            for p in mask_b:
                keep = [i for i in mask_b if i != p]
                v = _mask_value(step_in.lits[k + 1], keep, full, True)
                one, zero = sens & v & want, sens & v & ~want
                bound = (wrong & ~sens).bit_count() + (sens & ~v & want).bit_count()
                for reads_a, P, N in ((True, one, zero), (False, zero, one)):
                    # the dropped input's own mask, where b reads it the same way
                    start = masks[k][p % m] if (p < m) == reads_a else None
                    add(bound, k, P, N, start,
                        on_b(k, j, a, sens, cur, keep, v, reads_a))
    if profile is not None:
        profile['linked_steps'] = profile.get('linked_steps', 0) + 1
        profile['linked_no_idle'] = profile.get('linked_no_idle', 0) + (not any(idle[:last]))
    best, best_loss = None, loss
    for bound, _, k, P, N, start, finish in sorted(cands, key=lambda c: c[:2]):
        if bound >= best_loss:
            break
        lits = step_in.lits[k]
        forbid = _forbid_map(len(lits))
        arr = _literal_array(step_in, k, lits, full.bit_length())
        mask, gain = _weighted_climb(lits, P, N, full, forbid, arr, use_w)
        if start is not None:
            m2, g2 = _weighted_climb(lits, P, N, full, forbid, arr, False, start)
            if g2 > gain:
                mask = m2
        edits, new_wrong = finish(mask, _mask_value(lits, mask, full, True))
        if new_wrong.bit_count() < best_loss:
            best_loss = new_wrong.bit_count()
            best = Rewrite(best_loss, edits, new_wrong)
    if profile is not None and best is not None:
        profile['linked_hits'] = profile.get('linked_hits', 0) + 1
        kind = _linked_kind(step_in, best)
        profile['linked_' + kind] = profile.get('linked_' + kind, 0) + 1
    return best


def _linked_kind(step_in, rw):
    """Which of LINKED_KINDS a linked rewrite is."""
    b = rw.edits[-1]
    if b.k == 'out':
        return 'new'
    return 'block' if set(step_in.masks[b.k][b.j]) < set(b.mask) else 'replace'


# ─────────────────────────────────────────────────────────────────────────────
# Baseline: the current trainer, restarted
# ─────────────────────────────────────────────────────────────────────────────

def restarted_train(make_net, pd, restarts, seed=0, **kw):
    """train() from `restarts` fresh random inits (seeds seed*1000 + i),
    stopping at the first exact fit. Returns (best net, result dict)."""
    r = Result()
    best_net, best_loss = None, None
    for i in range(restarts):
        net = make_net(seed * 1000 + i)
        train(net, pd, verbose=False, seed=seed * 1000 + i, **kw)
        loss = errors_mask(net, pd).bit_count()
        r.steps = i + 1
        r.note(loss, i + 1)
        if best_loss is None or loss < best_loss:
            best_net, best_loss = net, loss
        if loss == 0:
            break
    return best_net, r.as_dict()


# ─────────────────────────────────────────────────────────────────────────────
# Batched climbs (README Step 38)
# ─────────────────────────────────────────────────────────────────────────────

BATCH_MAX_WORDS = 1 << 22        # cap on one (climbs × literals × words) array


def _best_masks_batch(lits, arr, jobs, full, is_and, forbid_pairs):
    """[(mask, score)] for jobs = [(req1, req0, start mask)]: each is the
    climb _best_mask runs from that start, run for all jobs in lockstep so
    every climb step scores all candidate literals of all live climbs in one
    array pass. Same results as running _best_mask's climbs one by one."""
    nbytes = arr.shape[1] * 8
    L, W = arr.shape
    state = []
    for req1, req0, start in jobs:
        req0 = req0 & full
        mask = set(start)
        if is_and:
            v = full
            for i in mask:
                v &= lits[i]
        else:
            v = 0
            for i in mask:
                v |= lits[i]
        s = (req1 & v).bit_count() + (req0 & ~v).bit_count()
        state.append([req1, req0, mask, v, s, False])
    chunk = max(1, BATCH_MAX_WORDS // max(1, L * W))
    while True:
        live = [st for st in state if not st[5]]
        if not live:
            break
        G = []
        for c0 in range(0, len(live), chunk):
            part = live[c0:c0 + chunk]
            if is_and:
                xs = [st[1] & st[3] for st in part]              # req0 & v
                ys = [st[0] & st[3] for st in part]              # req1 & v
            else:
                xs = [st[0] & ~st[3] & full for st in part]      # req1 & ~v
                ys = [st[1] & ~st[3] for st in part]             # req0 & ~v
            X = _np.frombuffer(b''.join(x.to_bytes(nbytes, 'little') for x in xs),
                               dtype=_np.uint64).reshape(len(part), 1, W)
            Y = _np.frombuffer(b''.join(y.to_bytes(nbytes, 'little') for y in ys),
                               dtype=_np.uint64).reshape(len(part), 1, W)
            cx = _np.bitwise_count(arr[None, :, :] & X).sum(axis=2, dtype=_np.int64)
            cy = _np.bitwise_count(arr[None, :, :] & Y).sum(axis=2, dtype=_np.int64)
            if is_and:
                base = _np.array([x.bit_count() - y.bit_count() for x, y in zip(xs, ys)],
                                 dtype=_np.int64)
                G.append(base[:, None] - cx + cy)
            else:
                G.append(cx - cy)
        G = _np.concatenate(G, axis=0)
        for t, st in enumerate(live):
            req1, req0, mask, v, s, _ = st
            g = G[t]
            order = sorted(mask)
            without = {}
            if order:
                pre = [full if is_and else 0]
                for i in order:
                    pre.append((pre[-1] & lits[i]) if is_and else (pre[-1] | lits[i]))
                suf = full if is_and else 0
                for q in range(len(order) - 1, -1, -1):
                    without[order[q]] = (pre[q] & suf) if is_and else (pre[q] | suf)
                    suf = (suf & lits[order[q]]) if is_and else (suf | lits[order[q]])
            for i in mask:
                w = without[i]
                g[i] = ((req1 & w).bit_count() + (req0 & ~w).bit_count()) - s
            for p in mask:
                i = forbid_pairs.get(p)
                if i is not None and i not in mask:
                    g[i] = 0
            i = int(_np.argmax(g))
            if g[i] <= 0:
                st[5] = True
                continue
            gain = int(g[i])
            if i in mask:
                mask.discard(i)
                st[3] = without[i]
            else:
                mask.add(i)
                st[3] = (v & lits[i]) if is_and else (v | lits[i])
            st[4] = s + gain
    return [(st[2], st[4]) for st in state]


def _best_rewrite_step_batch(net, pd, loss, cache, profile):
    sens_all, aug, outs, base = cache[:4]
    full = pd.full
    wrong = base ^ pd.y_mask
    results = {}                                    # idx -> new loss, k, j, mask
    neurons = _neurons(net)
    by_layer = {}
    for idx, (k, j) in enumerate(neurons):
        if k == 'out':
            continue
        sens = sens_all[k][j]
        if not sens:
            continue
        if profile is not None:
            profile['scored'] = profile.get('scored', 0) + 1
        if (wrong & ~sens).bit_count() < loss:
            by_layer.setdefault(k, []).append((idx, j))
    for k, items in by_layer.items():
        lits = aug[k]
        layer = net.layers[k]
        is_and = layer.kind == 'and'
        forbid = _forbid_map(layer.input_width)
        arr = _literal_array(cache, k, lits, pd.n_rows)
        jobs, meta = [], []
        for idx, j in items:
            sens = sens_all[k][j]
            want = (outs[k][j] ^ wrong) & full
            req1, req0 = sens & want, sens & ~want & full
            cur = set(layer.reqs()[j])
            jobs += [(req1, req0, set()), (req1, req0, cur)]
            meta.append((idx, j, sens))
        if arr is None:                             # too small: plain climbs
            res = []
            for (r1, r0, _), (_, _, cur) in zip(jobs[0::2], jobs[1::2]):
                res.append(_best_mask(lits, r1, r0, full, is_and, cur, forbid, None))
        else:
            out = _best_masks_batch(lits, arr, jobs, full, is_and, forbid)
            res = [max(a, b, key=lambda t: t[1]) for a, b in zip(out[0::2], out[1::2])]
        if profile is not None:
            profile['searched'] = profile.get('searched', 0) + len(items)
        for (idx, j, sens), (mask, sc) in zip(meta, res):
            nl = (wrong & ~sens).bit_count() + sens.bit_count() - sc
            results[idx] = (nl, k, j, mask)
    res = best_rewrite(net, pd, 'out', None, cache)         # the output OR
    if profile is not None:
        profile['scored'] = profile.get('scored', 0) + 1
        profile['searched'] = profile.get('searched', 0) + 1
    results[len(neurons) - 1] = (res[0], 'out', None, res[1])
    best = None
    for idx in sorted(results):
        nl, k, j, mask = results[idx]
        if nl < loss and (best is None or nl < best[0]):
            best = (nl, k, j, mask)
    return best
