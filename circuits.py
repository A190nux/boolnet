"""
circuits.py — generalized Boolean networks (README Steps 30–32)
==============================================================

`Circuit` generalizes `BooleanNetwork` in two ways, keeping every
operation Boolean and the same training interface (train(), prune(),
polish() and the rest of bool_net work on it unchanged):

  • layers can be AND layers (as before) or masked OR layers: an OR neuron
    outputs the OR of the inputs its mask selects, from the previous
    layer's outputs and their complements;
  • a layer can also read the raw inputs ("skip"), appended after the
    previous layer's outputs.

The network output is the OR of the last layer's neurons selected by out_w,
as in BooleanNetwork. A layer spec is a list of (kind, width, skip).

backward_packed() is the exact stem-analysis backward of README Step 27,
generalized to OR gates: the local derivative of an OR neuron with respect
to one of its inputs is 1 iff all its other selected inputs are 0, and
adding/removing a weight changes it iff that input is 1 and the rest of
the OR doesn't already decide it.

Two families from README Step 30:
  stage_chain_spec(k, stages, width) — every k AND layers, a width-1 OR
      (the stage's bit); the next stage's first layer reads that bit plus
      the raw inputs. Each stage's OR post-dominates every trained neuron
      of the stage, so stem traces are bounded by the stage length.
  masked OR layers — any interleaving of 'and' and 'or' layers.
"""

import random
from bool_net import BooleanLayer, PackedData, DEFAULT_DENSITY, as_packed


# ─────────────────────────────────────────────────────────────────────────────
# Sparse view of a layer's weights (README Step 37)
# ─────────────────────────────────────────────────────────────────────────────
#
# A layer's weights stay a dense list of 0/1 rows, W[i][j], read and written
# exactly as before. Rows and the matrix are list subclasses that note which
# neurons (columns) a write touched, so the layer can keep, for each neuron,
# the sorted list of inputs it requires — rebuilt only for the neurons that
# changed. The forward pass and the backward pass's bookkeeping read those
# lists instead of scanning every slot.

class _WRow(list):
    __slots__ = ('_layer',)

    def __setitem__(self, j, v):
        list.__setitem__(self, j, v)
        layer = self._layer
        if isinstance(j, int):
            layer._dirty.add(j if j >= 0 else j + len(self))
        else:
            layer._stale = True
        layer.version += 1

    def __delitem__(self, j):
        raise TypeError("a weight row's length is fixed")


class _WMatrix(list):
    __slots__ = ('_layer',)

    def __setitem__(self, i, row):
        list.__setitem__(self, i, self._layer._wrap_row(row))
        self._layer._stale = True
        self._layer.version += 1

    def __delitem__(self, i):
        raise TypeError("a weight matrix's shape is fixed")


class CircuitLayer(BooleanLayer):
    """BooleanLayer whose W keeps a per-neuron list of required inputs up
    to date (`reqs()`), so passes can skip the unset slots. `version`
    increases on every write."""

    @property
    def W(self):
        return self._W

    @W.setter
    def W(self, rows):
        self.version = getattr(self, 'version', 0) + 1
        self._stale = True
        self._dirty = set()
        self._reqs = None
        M = _WMatrix()
        M._layer = self
        list.extend(M, (self._wrap_row(r) for r in rows))
        self._W = M

    def _wrap_row(self, r):
        row = _WRow(r)
        row._layer = self
        return row

    def reqs(self):
        """reqs[j]: the inputs i with W[i][j] = 1, in increasing order. The
        lists are shared: callers must not change them."""
        if self._stale or self._reqs is None:
            cols = zip(*self._W) if self._W else [()] * self.output_width
            self._reqs = [[i for i, v in enumerate(c) if v] for c in cols]
            if len(self._reqs) < self.output_width:          # no inputs
                self._reqs += [[] for _ in range(self.output_width - len(self._reqs))]
            self._stale = False
            self._dirty = set()
        elif self._dirty:
            W = self._W
            for j in self._dirty:
                self._reqs[j] = [i for i in range(self.input_width) if W[i][j]]
            self._dirty = set()
        return self._reqs

    def __getstate__(self):
        d = dict(self.__dict__)
        d['_W'] = [list(r) for r in self._W]
        d['_reqs'] = None
        d['_dirty'] = set()
        d['_stale'] = True
        return d

    def __setstate__(self, d):
        rows = d.pop('_W')
        self.__dict__.update(d)
        self.W = rows


def stage_chain_spec(k: int, stages: int, width: int, neck_skip: int = 1,
                     neck: int = 1) -> list:
    """`stages` stages of k AND layers of `width`; between stages an OR
    layer of `neck` bits (the stage's "neck"; 1 in Step 30, wider in Step
    32); every stage after the first starts by reading the previous neck
    plus the raw inputs. The last stage's OR is the output gate itself.

    `neck_skip` (README Step 31): how many of the most recent necks a
    stage's first layer reads (1 = only the previous one, as in Step 30);
    None = all earlier necks. With neck_skip=1 each neck is marked as a
    cut (see Circuit), which bounds every stem trace by k+1 layers for any
    neck width."""
    spec, necks = [], []
    for s in range(stages):
        for t in range(k):
            extra = ()
            if s > 0 and t == 0:
                earlier = necks[:-1]                 # the previous neck is implicit
                if neck_skip is not None:
                    earlier = earlier[max(0, len(earlier) - (neck_skip - 1)):]
                extra = tuple(earlier)
            spec.append(('and', width, s > 0 and t == 0, extra))
        if s < stages - 1:
            necks.append(len(spec))
            spec.append(('or', neck, False, (), neck_skip == 1))
    return spec


def and_twin(spec: list) -> list:
    """The same spec with every OR layer replaced by an AND layer."""
    return [('and',) + tuple(s[1:]) for s in spec]


class SensContext:
    """One exact backward sweep's results, kept for later joint requests
    (README Step 40): sens[k][j], the layers' augmented inputs (aug) and
    outputs (outs), the network output, all rows, the net's weight versions
    when it was made, the backward pass's trace context and a memo of joint
    masks, and the net itself (for joint requests)."""
    __slots__ = ('sens', 'aug', 'outs', 'final_out', 'full', 'versions',
                 'trace_ctx', 'memo', 'net')

    def __init__(self, sens, aug, outs, final_out, full, versions, trace_ctx, net=None):
        self.sens, self.aug, self.outs = sens, aug, outs
        self.final_out, self.full, self.versions = final_out, full, versions
        self.trace_ctx, self.memo, self.net = trace_ctx, {}, net

    def joint(self, requests):
        """net.joint_sensitivities(self, requests)."""
        return self.net.joint_sensitivities(self, requests)


class Circuit:
    def __init__(self, n_inputs: int, spec: list, seed: int = 42,
                 density: float = DEFAULT_DENSITY):
        """spec: list of (kind, width, skip[, extra[, cut]]):
        kind 'and'/'or'; skip = also read the raw inputs; extra = indices of
        earlier layers (besides the previous one) whose outputs this layer
        also reads. A layer's signals are: previous layer's outputs, then
        each extra layer's outputs, then the raw inputs.

        cut (README Step 32): no later layer reads any hidden layer before
        this one, so this layer's outputs are all a later layer can see of
        what came before. The backward pass then settles a stem trace here
        even when several of its neurons changed, from the exact effect of
        flipping that set of neurons together (computed once per set and
        call). Width at most MAX_CUT_WIDTH."""
        self.n_inputs = n_inputs
        defaults = (None, None, False, (), False)
        self.spec = [tuple(s) + defaults[len(s):] for s in spec]
        self.kinds = [s[0] for s in self.spec]
        self.layer_widths = [s[1] for s in self.spec]
        self.skips = [bool(s[2]) and k > 0 for k, s in enumerate(self.spec)]
        for kind in self.kinds:
            if kind not in ('and', 'or'):
                raise ValueError(f"layer kind must be 'and' or 'or', not {kind!r}")
        # sources[k]: hidden layers layer k reads, in signal order;
        # offsets[k][l]: where layer l's outputs start among k's signals.
        self.sources, self.offsets, self.n_sig = [], [], []
        for k, s in enumerate(self.spec):
            if k == 0:
                src = []
            else:
                src = [k - 1] + [l for l in s[3] if l != k - 1]
                if any(not 0 <= l < k for l in src):
                    raise ValueError(f"layer {k} reads a layer that isn't earlier: {src}")
            off, pos = {}, 0
            for l in src:
                off[l] = pos
                pos += self.layer_widths[l]
            self.sources.append(src)
            self.offsets.append(off)
            self.n_sig.append(pos + (n_inputs if (self.skips[k] or k == 0) else 0))
        rng = random.Random(seed)
        self.layers = []
        for k, w in enumerate(self.layer_widths):
            layer = CircuitLayer(2 * self.n_sig[k], w, rng, density)
            layer.kind = self.kinds[k]
            self.layers.append(layer)
        self.out_w = [1] * self.layer_widths[-1]
        self.tree = False
        last = len(self.spec) - 1
        self.cuts = [bool(s[4]) and k < last for k, s in enumerate(self.spec)]
        for K, c in enumerate(self.cuts):
            if not c:
                continue
            if self.layer_widths[K] > self.MAX_CUT_WIDTH:
                raise ValueError(f"cut layer {K} is wider than {self.MAX_CUT_WIDTH}")
            if any(l < K for K2 in range(K + 1, last + 1) for l in self.sources[K2]):
                raise ValueError(f"layer {K} isn't a cut: a later layer reads past it")

    MAX_CUT_WIDTH = 6

    # ── forward ─────────────────────────────────────────────────────────────

    def _signals(self, k, outputs, raw):
        sig = []
        for l in self.sources[k]:
            sig.extend(outputs[l])
        return sig + (raw if self.skips[k] else [])

    def _eval_layer(self, k, aug, full):
        layer = self.layers[k]
        outs = []
        if layer.kind == 'and':
            for req in layer.reqs():
                m = full
                for i in req:
                    m &= aug[i]
                outs.append(m)
        else:
            for req in layer.reqs():
                m = 0
                for i in req:
                    m |= aug[i]
                outs.append(m)
        return outs

    def _forward_cache(self, pd):
        full = pd.full
        raw = pd.aug_masks[:self.n_inputs]
        aug_inputs, outputs = [], []
        for k in range(len(self.layers)):
            sig = raw if k == 0 else self._signals(k, outputs, raw)
            aug = sig + [~s & full for s in sig]
            aug_inputs.append(aug)
            outputs.append(self._eval_layer(k, aug, full))
        return aug_inputs, outputs

    def forward_packed(self, pd: PackedData) -> int:
        if pd.n_rows == 0:
            return 0
        _, outputs = self._forward_cache(pd)
        out = 0
        for j, w in enumerate(self.out_w):
            if w:
                out |= outputs[-1][j]
        return out

    def __call__(self, x: tuple) -> int:
        return self.forward_packed(PackedData({tuple(x): 0})) & 1

    forward = __call__

    # ── weights ─────────────────────────────────────────────────────────────

    def all_weight_ids(self):
        for k, layer in enumerate(self.layers):
            for i in range(layer.input_width):
                for j in range(layer.output_width):
                    yield ('layer', k, i, j)
        for j in range(len(self.out_w)):
            yield ('out', j)

    def flip_weight(self, wid):
        if wid[0] == 'layer':
            _, k, i, j = wid
            self.layers[k].W[i][j] ^= 1
        else:
            self.out_w[wid[1]] ^= 1

    def is_safe_flip(self, wid) -> bool:
        """No neuron may read a signal and its complement: an AND neuron
        would be always 0, an OR neuron always 1."""
        if wid[0] == 'out':
            return True
        _, k, i, j = wid
        layer = self.layers[k]
        if layer.W[i][j] == 1:
            return True
        m = layer.input_width // 2
        return layer.W[i + m if i < m else i - m][j] == 0

    def has_contradiction(self, k: int = None, j: int = None) -> bool:
        for layer in ([self.layers[k]] if k is not None else self.layers):
            m = layer.input_width // 2
            for jj in ([j] if j is not None else range(layer.output_width)):
                for i in range(m):
                    if layer.W[i][jj] and layer.W[i + m][jj]:
                        return True
        return False

    def complexity(self) -> int:
        return (sum(sum(row) for layer in self.layers for row in layer.W)
                + sum(self.out_w))

    def get_state(self):
        return ([[row[:] for row in layer.W] for layer in self.layers],
                self.out_w[:])

    def set_state(self, state):
        Ws, out_w = state
        for layer, W in zip(self.layers, Ws):
            layer.W = [row[:] for row in W]
        self.out_w = out_w[:]

    def describe(self):
        print(f"  Circuit: {self.n_inputs} inputs, layers "
              + ", ".join(f"{kd.upper()}{w}{'+x' if sk else ''}"
                          for kd, w, sk in zip(self.kinds, self.layer_widths, self.skips)))

    def describe_learned(self):
        self.describe()

    # ── backward: brute force (the reference) ───────────────────────────────

    def backward_packed_bruteforce(self, pd: PackedData, rows: int = None) -> dict:
        """∂f/∂w on every row by flipping each weight and re-evaluating."""
        if rows is None:
            rows = pd.full
        base = self.forward_packed(pd)
        out = {}
        for wid in self.all_weight_ids():
            self.flip_weight(wid)
            d = (self.forward_packed(pd) ^ base) & rows
            self.flip_weight(wid)
            if d:
                out[wid] = d
        return out

    # ── backward: one-pass sweep + exact stem analysis ──────────────────────

    def _consumers(self):
        """cons[l][q]: (k, j, i_pos, i_neg) for every neuron j of a layer k
        that reads hidden neuron q of layer l, with the aug indices of q and
        ¬q in k's input."""
        key = tuple(layer.version for layer in self.layers)
        cached = getattr(self, '_cons_cache', None)
        if cached is not None and cached[0] == key:
            return cached[1]
        cons = [[[] for _ in range(w)] for w in self.layer_widths]
        for k in range(1, len(self.layers)):
            m = self.n_sig[k]
            # signal position -> (layer, neuron) for k's hidden sources
            where = []
            for l in self.sources[k]:
                where.extend((l, q) for q in range(self.layer_widths[l]))
            n_hidden = len(where)
            for j, req in enumerate(self.layers[k].reqs()):
                seen = set()
                for i in req:
                    pos = i if i < m else i - m
                    if pos >= n_hidden or pos in seen:
                        continue
                    seen.add(pos)
                    l, q = where[pos]
                    cons[l][q].append((k, j, pos, pos + m))
        # appended k-major, then j: the same order as the dense scan gave
        self._cons_cache = (key, cons)
        return cons

    def neuron_sensitivities(self, pd: PackedData, stats: dict = None):
        """Exact sensitivity of the output to every neuron (README Step 36):
        sens[k][j] = rows where flipping neuron j of layer k changes the
        network output (0 for a last-layer neuron the output doesn't read).
        The same backward sweep as backward_packed(), without the per-weight
        derivatives. Returns (sens, aug_inputs, outputs) — the forward cache
        comes for free."""
        return self.backward_packed(pd, None, stats, _sens_only=True)

    def _versions(self):
        return tuple(layer.version for layer in self.layers) + (tuple(self.out_w),)

    def sensitivity_context(self, pd: PackedData, stats: dict = None) -> 'SensContext':
        """neuron_sensitivities() plus what joint_sensitivities() needs to
        trace sets of neurons later (README Step 40). A snapshot: valid only
        until the next weight write."""
        sens, aug, outs, ctx = self.backward_packed(pd, None, stats, _sens_only=True,
                                                    _want_ctx=True)
        y = 0
        for j, w in enumerate(self.out_w):
            if w:
                y |= outs[-1][j]
        return SensContext(sens, aug, outs, y & pd.full, pd.full, self._versions(), ctx, self)

    def joint_sensitivities(self, ctx: 'SensContext', requests) -> list:
        """For each (k, T) in `requests` (T: sorted distinct neurons of layer
        k), the rows where flipping all of T together changes the network
        output — exact, by the same set trace the backward pass uses for
        stems and cut sets (README Step 40). Batched; memoized per context.
        Raises ValueError if the net changed since `ctx` was made."""
        if ctx.versions != self._versions():
            raise ValueError("stale SensContext: the net changed since it was made")
        last = len(self.layers) - 1
        out = []
        for k, T in requests:
            T = tuple(T)
            if (not 0 <= k <= last or not T or list(T) != sorted(set(T))
                    or not 0 <= T[0] or T[-1] >= self.layer_widths[k]):
                raise ValueError(f"bad joint request {(k, T)}")
            key = (k, T)
            v = ctx.memo.get(key)
            if v is None:
                if len(T) == 1:
                    v = ctx.sens[k][T[0]]
                elif ctx.trace_ctx is None:            # no rows
                    v = 0
                elif k == last:
                    # The set trace starts after layer k, so for the last
                    # layer evaluate the output OR directly.
                    full, h, y = ctx.full, ctx.outs[last], 0
                    for j, w in enumerate(self.out_w):
                        if w:
                            y |= (h[j] ^ full) if j in T else h[j]
                    v = (y ^ ctx.final_out) & full
                else:
                    v = self._trace_stem(k, T, ctx.full, ctx.trace_ctx, None, None)
                ctx.memo[key] = v
            out.append(v)
        return out

    def backward_packed(self, pd: PackedData, rows: int = None,
                        stats: dict = None, _sens_only: bool = False,
                        _want_ctx: bool = False) -> dict:
        """Exact {weight_id: row mask of ∂f/∂w = 1} (README Steps 27, 30-31).

        One backward sweep over layers. A hidden neuron's sensitivity is the
        chain rule wherever its flip changes at most one live neuron (of any
        later layer that reads it); where it changes two or more, the change
        is traced forward layer by layer (_trace_stem) until, on each row,
        at most one changed neuron is still read by a later layer — whose
        exact sensitivity is then the answer — or it reaches the output OR.
        Works for AND and OR layers, raw-input skips and reads of earlier
        layers. `stats` as in BooleanNetwork.backward_packed()."""
        full = pd.full
        if rows is None:
            rows = full
        if pd.n_rows == 0 or rows == 0:
            if _sens_only:
                aug_inputs, outputs = self._forward_cache(pd)
                sens0 = [[0] * w for w in self.layer_widths]
                if _want_ctx:
                    return sens0, aug_inputs, outputs, None
                return sens0, aug_inputs, outputs
            return {}
        last = len(self.layers) - 1
        aug_inputs, outputs = self._forward_cache(pd)
        h_last = outputs[-1]
        active = [h_last[j] if self.out_w[j] else 0 for j in range(len(h_last))]
        one, two = 0, 0
        for a in active:
            two |= one & a
            one |= a
        final_out = one
        not_out = ~final_out & full

        reqs = [layer.reqs() for layer in self.layers]
        cons = self._consumers()
        live = [None] * (last + 1)
        live[last] = [bool(w) for w in self.out_w]
        for l in range(last - 1, -1, -1):
            live[l] = [any(live[k][j] for k, j, _, _ in cons[l][q])
                       for q in range(self.layer_widths[l])]
        # first and last layer (among live readers) that read each neuron
        maxcons = [[max((k for k, j, _, _ in cons[l][q] if live[k][j]), default=-1)
                    for q in range(self.layer_widths[l])] for l in range(last + 1)]
        mincons = [[min((k for k, j, _, _ in cons[l][q] if live[k][j]), default=last + 1)
                    for q in range(self.layer_widths[l])] for l in range(last + 1)]
        # loc[k][j][i]: rows where flipping required input i flips neuron j
        loc = []
        for k, layer in enumerate(self.layers):
            x_in = aug_inputs[k]
            is_and = layer.kind == 'and'
            lk = []
            for j in range(layer.output_width):
                req = reqs[k][j]
                o = {}
                if is_and:
                    pre = [full]
                    for i in req:
                        pre.append(pre[-1] & x_in[i])
                    suf = full
                    for t in range(len(req) - 1, -1, -1):
                        o[req[t]] = pre[t] & suf
                        suf &= x_in[req[t]]
                else:
                    pre = [0]
                    for i in req:
                        pre.append(pre[-1] | x_in[i])
                    suf = 0
                    for t in range(len(req) - 1, -1, -1):
                        o[req[t]] = ~(pre[t] | suf) & full
                        suf |= x_in[req[t]]
                lk.append(o)
            loc.append(lk)

        sens = [None] * (last + 1)
        sens[last] = [((active[j] & ~two) | not_out) if self.out_w[j] else 0
                      for j in range(len(h_last))]
        ctx = (aug_inputs, outputs, final_out, full, reqs, cons, live, maxcons,
               mincons, sens, {}, rows)
        derivs = {}
        for k in reversed(range(len(self.layers))):
            if k < last:
                sk = []
                for q in range(self.layer_widths[k]):
                    delta = {}
                    for k2, j, ip, ineg in cons[k][q]:
                        o = loc[k2][j]
                        if ip in o and ineg in o:
                            continue            # reads q and ¬q: constant
                        lm = o.get(ip, 0) | o.get(ineg, 0)
                        if lm and live[k2][j]:
                            delta[(k2, j)] = lm
                    # The chain rule is exact on a row where the flip changes
                    # one reader j — provided no other reader of q sits in a
                    # later layer than j (it could see q's flip and j's
                    # downstream change together). Otherwise: trace.
                    r1, r2, risky, chain = 0, 0, 0, 0
                    top = maxcons[k][q]
                    for (k2, j), lm in delta.items():
                        r2 |= r1 & lm
                        r1 |= lm
                        chain |= sens[k2][j] & lm
                        if k2 < top:
                            risky |= lm
                    flag = (r2 | risky) & rows
                    if stats is not None:
                        stats['signals'] = stats.get('signals', 0) + 1
                    if flag:
                        log = None
                        if stats is not None:
                            stats['stems'] = stats.get('stems', 0) + 1
                            if 'log' in stats:
                                log = {}
                                stats['log'].append((k, q, log))
                        chain = (chain & ~flag) | self._trace_stem(
                            k, (q,), flag, ctx, stats, log)
                    sk.append(chain)
                sens[k] = sk
            if _sens_only:
                continue
            layer = self.layers[k]
            is_and = layer.kind == 'and'
            x_in = aug_inputs[k]
            W = layer.W
            out_k = outputs[k]
            for i in range(layer.input_width):
                gate = (~x_in[i] if is_and else x_in[i]) & full & rows
                if not gate:
                    continue
                for j in range(layer.output_width):
                    s = sens[k][j] & gate
                    if not s:
                        continue
                    if W[i][j]:
                        m = loc[k][j][i]
                    else:
                        m = out_k[j] if is_and else ~out_k[j] & full
                    d = s & m
                    if d:
                        derivs[('layer', k, i, j)] = d

        if _sens_only:
            if _want_ctx:
                return sens, aug_inputs, outputs, ctx
            return sens, aug_inputs, outputs
        L = len(h_last)
        for j in range(L):
            others = 0
            for j2 in range(L):
                if j2 != j:
                    others |= active[j2]
            d = h_last[j] & ~others & rows
            if d:
                derivs[('out', j)] = d
        return derivs

    def _set_sens(self, K, T, ctx, stats):
        """Rows (within the call's rows) where flipping the neurons T of cut
        layer K together changes the output. Cached per backward call."""
        cache, rows = ctx[10], ctx[11]
        key = (K, T)
        if key not in cache:
            log = None
            if stats is not None:
                stats['set_traces'] = stats.get('set_traces', 0) + 1
                if 'set_log' in stats:
                    log = {}
                    stats['set_log'].append((K, T, log))
            cache[key] = self._trace_stem(K, T, rows, ctx, stats, log)
        return cache[key]

    def _trace_stem(self, l, qs, pending, ctx, stats, log):
        """Exact output change, on the rows in `pending`, from flipping the
        hidden neurons qs of layer l together (from backward_packed: one
        stem, on rows where its flip changes ≥2 live readers, or one reader
        while it has readers in later layers too).
        Layers are evaluated in order, each re-computing only neurons that
        read a changed neuron. After layer K, a changed neuron is "open" if
        a later layer reads it; a row settles once at most one open neuron is
        left, it is not the stem, and none of its readers has been evaluated:
        the answer is that neuron's exact sensitivity. At a cut layer every
        remaining row settles: on each, the changed set T of the cut's
        neurons decides it, by _set_sens(T) (README Step 32). At the last
        layer the output OR is evaluated directly. Distances logged as in
        BooleanNetwork, with kind 'set' for rows settled on a set."""
        (aug_inputs, outputs, final_out, full, reqs, cons, live, maxcons,
         mincons, sens) = ctx[:10]
        last = len(self.layers) - 1
        changed = {l: {q: pending for q in qs}}
        stem_reach = max(maxcons[l][q] for q in qs)
        result = 0
        for K in range(l + 1, last + 1):
            touched = set()
            for src in self.sources[K]:
                for q2 in changed.get(src, ()):
                    for k2, j, _, _ in cons[src][q2]:
                        if k2 == K and live[K][j]:
                            touched.add(j)
            if touched:
                if stats is not None:
                    stats['levels'] = stats.get('levels', 0) + 1
                m = self.n_sig[K]
                x_new = list(aug_inputs[K])
                for src in self.sources[K]:
                    off = self.offsets[K][src]
                    for q2, d in changed.get(src, {}).items():
                        x_new[off + q2] ^= d
                        x_new[off + q2 + m] ^= d
                is_and = self.layers[K].kind == 'and'
                old = outputs[K]
                ch = {}
                for j in touched:
                    if is_and:
                        v = full
                        for i in reqs[K][j]:
                            v &= x_new[i]
                    else:
                        v = 0
                        for i in reqs[K][j]:
                            v |= x_new[i]
                    d = (v ^ old[j]) & pending
                    if d:
                        ch[j] = d
                if ch:
                    changed[K] = ch
            if K == last:
                ch = changed.get(last, {})
                out = 0
                for j, w in enumerate(self.out_w):
                    if w:
                        out |= outputs[last][j] ^ ch.get(j, 0)
                if log is not None:
                    c1 = c2 = 0
                    for j, d in ch.items():
                        if self.out_w[j]:
                            c2 |= c1 & d
                            c1 |= d
                    for key, msk in (((last + 1 - l, 'out'), pending & c2),
                                     ((last - l, '1'), pending & ~c2 & c1),
                                     ((last - l, '0'), pending & ~c1)):
                        if msk:
                            log[key] = log.get(key, 0) + msk.bit_count()
                return result | ((out ^ final_out) & pending)
            if stem_reach > K:
                continue                        # the stem itself is still read later
            # A row settles when at most one changed neuron is still read by a
            # later layer and none of its readers has been evaluated yet:
            # then layers > K see the original circuit with just that neuron
            # flipped, whose effect is its exact sensitivity.
            c1, c2, s, unready = 0, 0, 0, 0
            for src, ch in changed.items():
                if src == l:
                    continue
                for q2, d in ch.items():
                    if maxcons[src][q2] > K:
                        c2 |= c1 & d
                        c1 |= d
                        if mincons[src][q2] > K:
                            s |= sens[src][q2] & d
                        else:
                            unready |= d
            settled = pending & ~c2 & ~unready
            if log is not None:
                for kind, msk in (('1', settled & c1), ('0', settled & ~c1)):
                    if msk:
                        key = (K - l, kind)
                        log[key] = log.get(key, 0) + msk.bit_count()
            result |= s & settled
            pending &= ~settled
            if not pending:
                return result
            if self.cuts[K]:
                # Every later layer reads only layers ≥ K (and raw inputs):
                # each row is decided by which of K's live neurons changed.
                ch = changed.get(K, {})
                groups = [(pending, ())]
                for j in sorted(ch):
                    if not live[K][j]:
                        continue
                    d = ch[j]
                    nxt = []
                    for m, T in groups:
                        if m & d:
                            nxt.append((m & d, T + (j,)))
                        if m & ~d:
                            nxt.append((m & ~d, T))
                    groups = nxt
                for m, T in groups:
                    if len(T) == 1:
                        result |= sens[K][T[0]] & m
                    elif T:
                        result |= self._set_sens(K, T, ctx, stats) & m
                    if log is not None:
                        key = (K - l, 'set' if len(T) > 1 else str(len(T)))
                        log[key] = log.get(key, 0) + m.bit_count()
                return result
        return result

    def cut_distance(self, s: int) -> int:
        """Layers from layer s to the next cut layer after it, or to the
        output OR (counted as layer `depth`) if there is none: the bound on
        any stem trace from layer s."""
        for K in range(s + 1, len(self.layers) - 1):
            if self.cuts[K]:
                return K - s
        return len(self.layers) - s

    def post_dominator(self, s: int, p: int):
        """(distance, region) from hidden neuron p of layer s to its
        immediate post-dominator — the first node (in layer order) that
        every path from p to the output OR passes through; the output OR
        counts as layer `depth` — and region = nodes strictly between them
        on such paths. None if p has no path to the output. With reads of
        earlier layers, paths can skip layers, so this checks dominance
        directly rather than looking for a one-neuron layer."""
        last = len(self.layers) - 1
        cons = self._consumers()
        OUT = ('out',)

        def succ(node):
            l, q = node
            nxt = [(k, j) for k, j, _, _ in cons[l][q]]
            if l == last and self.out_w[q]:
                nxt.append(OUT)
            return nxt

        # nodes that reach the output
        reach = set()
        for l in range(last, -1, -1):
            for q in range(self.layer_widths[l]):
                if any(v == OUT or v in reach for v in succ((l, q))):
                    reach.add((l, q))
        start = (s, p)
        if start not in reach:
            return None
        on_path, stack = {start}, [start]
        while stack:
            for v in succ(stack.pop()):
                if v != OUT and v in reach and v not in on_path:
                    on_path.add(v)
                    stack.append(v)

        def reaches_out_avoiding(block):
            seen, stack = {start}, [start]
            while stack:
                for v in succ(stack.pop()):
                    if v == OUT:
                        return True
                    if v != block and v in on_path and v not in seen:
                        seen.add(v)
                        stack.append(v)
            return False

        for v in sorted(on_path - {start}):
            if not reaches_out_avoiding(v):
                between = {u for u in on_path - {start, v}
                           if u[0] < v[0] and self._reaches(u, v, succ)}
                return v[0] - s, len(between)
        return last + 1 - s, len(on_path) - 1

    @staticmethod
    def _reaches(u, v, succ):
        seen, stack = {u}, [u]
        while stack:
            for w in succ(stack.pop()):
                if w == v:
                    return True
                if w != ('out',) and w not in seen and w[0] < v[0]:
                    seen.add(w)
                    stack.append(w)
        return False
