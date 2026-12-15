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
                since only that neuron's value changes.

All three use one fact about the exact backward pass: called on all rows,
it gives for every weight the exact rows where flipping it changes the
output, so the change in error count of every single flip comes out of one
backward pass (flip_deltas).

Budgets are counted in moves, not seconds, so runs are reproducible from
their seed. Each search keeps and restores the best state it saw.
"""

import random
import time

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
                patience=2000, kick=8):
    """Each step flips the best non-tabu safe weight — the one giving the
    lowest error count, ties broken at random — even if that is worse than
    now. A flipped weight stays tabu for a random tenure. Aspiration: a tabu
    flip is allowed if it beats the best loss so far. After `patience` steps
    without a new best, restart from the best state with `kick` random safe
    flips."""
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
                _kick(net, rng, wids, kick)
                err = errors_mask(net, pd)
                loss = err.bit_count()
                tabu_until.clear()
                since = 0
    if loss > best:
        net.set_state(best_state)
    return r.as_dict()


def _kick(net, rng, wids, n):
    for w in rng.sample(wids, len(wids)):
        if n == 0:
            break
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


def _forward_with(net, pd, k, j, values):
    """Output mask when neuron j of layer k takes the row mask `values`
    (k = 'out': `values` is the output itself)."""
    if k == 'out':
        return values
    full = pd.full
    raw = pd.aug_masks[:net.n_inputs]
    outs = []
    for kk in range(len(net.layers)):
        sig = raw if kk == 0 else net._signals(kk, outs, raw)
        aug = sig + [~s & full for s in sig]
        o = net._eval_layer(kk, aug, full)
        if kk == k:
            o = list(o)
            o[j] = values
        outs.append(o)
    y = 0
    for jj, w in enumerate(net.out_w):
        if w:
            y |= outs[-1][jj]
    return y


def _best_mask(lits, req1, req0, full, is_and, current, forbid_pairs):
    """Greedy: the set of literal indices whose AND (or OR) agrees with the
    most rows of req1 (want 1) and req0 (want 0). Tries a greedy build from
    the empty mask and a local search from `current`; returns (mask, score)."""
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

    def score(v):
        return (req1 & v).bit_count() + (req0 & ~v).bit_count()

    def ok(mask, i):
        p = forbid_pairs.get(i)
        return p is None or p not in mask

    def climb(mask):
        mask = set(mask)
        v = value(mask)
        s = score(v)
        while True:
            best_gain, best_move = 0, None
            for i in range(len(lits)):
                if i in mask:
                    trial = mask - {i}
                elif ok(mask, i):
                    trial = mask | {i}
                else:
                    continue
                g = score(value(trial)) - s
                if g > best_gain:
                    best_gain, best_move = g, trial
            if best_move is None:
                return mask, s
            mask, s = best_move, s + best_gain

    a = climb(set())
    b = climb(set(current))
    return max(a, b, key=lambda t: t[1])


def best_rewrite(net, pd, k, j):
    """(new loss, mask) for the best greedy rewrite of one neuron's mask
    (k = 'out': the output OR's selection out_w), or None if the neuron has
    no say on any row."""
    full = pd.full
    y = pd.y_mask
    base = net.forward_packed(pd)
    wrong = base ^ y
    if k == 'out':
        lits = [None] * len(net.out_w)
        aug, outs = net._forward_cache(pd)
        lits = list(outs[-1])
        cur_val = base
        sens = full
        is_and = False
        current = {i for i, w in enumerate(net.out_w) if w}
        forbid = {}
    else:
        aug, outs = net._forward_cache(pd)
        cur_val = outs[k][j]
        sens = _forward_with(net, pd, k, j, cur_val ^ full) ^ base
        if not sens:
            return None
        lits = aug[k]
        layer = net.layers[k]
        is_and = layer.kind == 'and'
        current = {i for i in range(layer.input_width) if layer.W[i][j]}
        m = layer.input_width // 2
        forbid = {i: (i + m if i < m else i - m) for i in range(2 * m)}
    # On sensitive rows the neuron should flip where the output is wrong.
    want = (cur_val ^ wrong) & full
    req1 = sens & want
    req0 = sens & ~want & full
    mask, s = _best_mask(lits, req1, req0, full, is_and, current, forbid)
    new_loss = (wrong & ~sens).bit_count() + sens.bit_count() - s
    return new_loss, mask


def _apply_mask(net, k, j, mask):
    if k == 'out':
        net.out_w = [int(i in mask) for i in range(len(net.out_w))]
        return
    layer = net.layers[k]
    for i in range(layer.input_width):
        layer.W[i][j] = int(i in mask)


def rewrite_search(net, pd, max_steps=3000, seed=0, kick=8, patience=30):
    """Each step computes the best greedy mask rewrite of every neuron and
    applies the best one if it lowers the loss. When none does, flip `kick`
    random safe weights and continue; after `patience` kicks without a new
    best, restart the kicks from the best state."""
    rng = random.Random(seed)
    r = Result()
    wids = list(net.all_weight_ids())
    loss = errors_mask(net, pd).bit_count()
    best, best_state, since = loss, net.get_state(), 0
    r.note(loss, 0)
    for step in range(1, max_steps + 1):
        if loss == 0:
            break
        r.steps = step
        cand = None
        for k, j in _neurons(net):
            res = best_rewrite(net, pd, k, j)
            if res is None:
                continue
            nl, mask = res
            if nl < loss and (cand is None or nl < cand[0]):
                cand = (nl, k, j, mask)
        if cand is not None:
            nl, k, j, mask = cand
            _apply_mask(net, k, j, mask)
            loss = errors_mask(net, pd).bit_count()
            if loss != nl:
                raise AssertionError(f"rewrite predicted {nl} errors, got {loss}")
        else:
            since += 1
            if since >= patience:
                net.set_state(best_state)
                since = 0
            _kick(net, rng, wids, kick)
            loss = errors_mask(net, pd).bit_count()
        r.note(loss, step)
        if loss < best:
            best, best_state, since = loss, net.get_state(), 0
    if loss > best:
        net.set_state(best_state)
    return r.as_dict()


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
