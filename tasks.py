"""
tasks.py — synthetic Boolean tasks larger than MONK's (README Step 36)

  multiplexer(k)     the 2^k + k input multiplexer: k address bits select one
                     of 2^k data bits. A classic benchmark for Boolean and
                     rule learners; its exact form is a flat DNF of 2^k terms
                     of k + 1 literals, so it is known which shapes can
                     represent it. 11-mux (k = 3) has 2,048 rows, 20-mux
                     (k = 4) about a million.
  sparse_net(...)    random live AND/OR networks with a set fan-in, for
                     timing the backward pass against fan-out and depth.
  teacher(n, widths) a random sparse all-AND network labels random rows. The
                     student can be given the same shape, so the task is
                     representable by construction and any shortfall is
                     search or generalization, not capacity. The input
                     count, the rows and the network can all be scaled.
  complement_teacher_task(...)
                     the same, but the teacher's later layers also read
                     complements (README Step 42).
  two_layer_task(...)
                     an OR of ANDs of complemented ANDs: short as a network,
                     about 256 rules as a flat list (README Step 42).

All generators are seeded and return dicts {input tuple: label}.
"""

import random

from bool_net import PackedData
from circuits import Circuit


def multiplexer_label(x, k):
    addr = 0
    for b in x[:k]:
        addr = addr * 2 + b
    return x[k + addr]


def multiplexer(k, n_train, n_test, seed=0):
    """(train, test) for the (k + 2^k)-input multiplexer. If n_train +
    n_test covers the whole domain, the split is a random partition of it;
    otherwise both are disjoint random samples."""
    n = k + 2 ** k
    rng = random.Random(seed)
    if n_train + n_test >= 2 ** n:
        rows = [tuple((v >> (n - 1 - i)) & 1 for i in range(n)) for v in range(2 ** n)]
        rng.shuffle(rows)
    else:
        rows = _distinct_rows(rng, n, n_train + n_test)
    data = [(x, multiplexer_label(x, k)) for x in rows]
    return dict(data[:n_train]), dict(data[n_train:n_train + n_test])


def make_teacher(n, widths, seed=0, literals=None, balance=(0.3, 0.7), tries=200,
                 complements=False):
    """A random all-AND network over n inputs: first-layer neurons read
    `literals` random input literals (default: tried from 2 upwards), later
    neurons 2 random neurons of the layer before, every last-layer neuron
    feeds the output OR. Redrawn until the share of 1-labels on 2,000 random
    rows is inside `balance`. complements=True: later neurons read each of
    their 2 inputs or its complement at random (README Step 42)."""
    if literals is None:
        for lit in range(2, 9):
            try:
                return make_teacher(n, widths, seed, lit, balance, tries, complements)
            except RuntimeError:
                pass
        raise RuntimeError("no balanced teacher found")
    rng = random.Random(seed)
    spec = [('and', w, False) for w in widths]
    probe = PackedData(dict.fromkeys(_distinct_rows(rng, n, 2000), 0))
    for _ in range(tries):
        t = Circuit(n, spec, seed=rng.randrange(2 ** 31))
        for k, layer in enumerate(t.layers):
            layer.W = [[0] * layer.output_width for _ in range(layer.input_width)]
            m = layer.input_width // 2
            for j in range(layer.output_width):
                for i in rng.sample(range(m), min(m, literals if k == 0 else 2)):
                    layer.W[i + (m if ((k == 0 or complements) and rng.random() < 0.5) else 0)][j] = 1
        t.out_w = [1] * widths[-1]
        share = t.forward_packed(probe).bit_count() / probe.n_rows
        if balance[0] <= share <= balance[1]:
            return t
    raise RuntimeError("no balanced teacher found")


def label_rows(net, rows):
    """Labels of `rows` under `net`, by one packed forward pass."""
    pd = PackedData(dict.fromkeys(rows, 0))
    out = net.forward_packed(pd)
    return {x: (out >> i) & 1 for i, x in enumerate(pd.rows)}


def teacher_task(n, widths, n_train, n_test, seed=0, **kw):
    """(train, test, teacher): disjoint random rows labelled by a teacher."""
    t = make_teacher(n, widths, seed=seed, **kw)
    rng = random.Random(seed + 1)
    rows = _distinct_rows(rng, n, n_train + n_test)
    lab = label_rows(t, rows)
    return ({x: lab[x] for x in rows[:n_train]},
            {x: lab[x] for x in rows[n_train:]}, t)


def complement_teacher_task(n, widths, n_train, n_test, seed=0, **kw):
    """teacher_task with a teacher whose later layers also read complements
    (README Step 42), so it is no longer an OR of plain AND terms."""
    return teacher_task(n, widths, n_train, n_test, seed=seed, complements=True, **kw)


def two_layer_task(n_train, n_test, seed=0, n=64, terms=4, reads=6, literals=2):
    """(train, test, teacher): disjoint random rows labelled by an OR of
    `terms` neurons, each the AND of `reads` complemented first-layer
    neurons, each of those the AND of `literals` random literals and used
    once (README Step 42). As a flat list of AND rules this takes about
    terms * literals^reads of them (256 by default)."""
    rng = random.Random(seed)
    m = terms * reads
    t = Circuit(n, [('and', m, False), ('and', terms, False)], seed=0)
    first = [[0] * m for _ in range(2 * n)]
    for j in range(m):
        for i in rng.sample(range(n), literals):
            first[i + (n if rng.random() < 0.5 else 0)][j] = 1
    t.layers[0].W = first
    t.layers[1].W = [[int(i >= m and (i - m) // reads == j) for j in range(terms)]
                     for i in range(2 * m)]
    t.out_w = [1] * terms
    rows = _distinct_rows(random.Random(seed + 1), n, n_train + n_test)
    lab = label_rows(t, rows)
    return ({x: lab[x] for x in rows[:n_train]},
            {x: lab[x] for x in rows[n_train:]}, t)


def sparse_net(n, widths, fanin=3, seed=0, kinds=None, outputs=None):
    """A random network whose every neuron reads exactly `fanin` random
    literals of the layer before (the first layer: of the inputs), layers
    alternating AND / OR unless `kinds` is given, every last-layer neuron
    feeding the output OR (outputs=None) or only the first `outputs` of
    them. Each neuron then has on average
    fanin * width(next) / width(this) readers (its fan-out), so making a
    layer wide after a narrow one raises fan-out, and with depth, the
    reconvergence the exact backward pass must trace (README Step 36)."""
    rng = random.Random(seed)
    if kinds is None:
        kinds = ['and' if k % 2 == 0 else 'or' for k in range(len(widths))]
    net = Circuit(n, [(kd, w, False) for kd, w in zip(kinds, widths)],
                  seed=rng.randrange(2 ** 31))
    for layer in net.layers:
        layer.W = [[0] * layer.output_width for _ in range(layer.input_width)]
        m = layer.input_width // 2
        for j in range(layer.output_width):
            for i in rng.sample(range(m), min(m, fanin)):
                layer.W[i + (m if rng.random() < 0.5 else 0)][j] = 1
    net.out_w = [int(outputs is None or j < outputs) for j in range(widths[-1])]
    return net


def random_rows(n, count, seed=0, label=None):
    """`count` distinct random rows, labelled by `label(x)` (default random)."""
    rng = random.Random(seed)
    rows = _distinct_rows(rng, n, count)
    if label is None:
        return {x: rng.randint(0, 1) for x in rows}
    return {x: label(x) for x in rows}


def _distinct_rows(rng, n, count):
    if count > 2 ** n:
        raise ValueError("more rows than the domain has")
    seen, out = set(), []
    while len(out) < count:
        v = rng.getrandbits(n)
        if v not in seen:
            seen.add(v)
            out.append(tuple((v >> (n - 1 - i)) & 1 for i in range(n)))
    return out
