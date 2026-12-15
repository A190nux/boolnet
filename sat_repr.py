"""
sat_repr.py — can a given shape represent a Boolean function exactly?
(README Step 34)

Encodes "some setting of this Circuit's weights computes `target` on every
row of `data`" as one CNF formula and hands it to a SAT solver (CaDiCaL,
via python-sat). A model is a working network; UNSAT is a proof that no
weight setting of the shape computes the function. Everything is Boolean.
This is a measuring tool, not a learner: it is given the whole target.

Encoding, per row p and neuron j of layer k (value variable v):
  AND: v → (¬w_i ∨ s_i) for every input i, and ¬v → ∨_i (w_i ∧ ¬s_i)
  OR:  (w_i ∧ s_i) → v for every input i, and v → ∨_i (w_i ∧ s_i)
where s_i is the input signal on row p: a constant for raw inputs (which
simplifies the clauses) or another neuron's value variable (or its
negation, for the complement half of the augmented input). The output is
the OR of the last layer's neurons selected by out_w (also variables), and
must equal the label. The no-contradiction rule (a neuron never reads both
x and ¬x) is a clause per weight pair.

Symmetry breaking: neurons of one layer are interchangeable (permuting
them, with the matching rows of every reader, maps solutions to solutions).
Sorting each layer's neurons by their incoming weight vectors, first layer
first, reaches any solution's sorted twin, so requiring the vectors to be
in non-increasing lexicographic order loses no solutions.

Requires python-sat (installed in the project's .venv).
"""

import time

from circuits import Circuit


class CNF:
    def __init__(self):
        self.n = 0
        self.clauses = []

    def var(self):
        self.n += 1
        return self.n

    def add(self, clause):
        self.clauses.append(clause)


class Encoder:
    """The weight variables and structural constraints of a shape; rows are
    added one at a time (add_row), so a solver can be fed incrementally."""

    def __init__(self, n_inputs, spec, symmetry=True, raw_constants=False):
        """raw_constants: let a neuron read a raw input and its complement
        together (making it a constant: 0 for AND, 1 for OR); used by the
        MONK-2 reduction, where such constants are realizable."""
        proto = self.proto = Circuit(n_inputs, spec, seed=0)
        cnf = self.cnf = CNF()
        L = len(proto.layers)
        self.wvars = [[[cnf.var() for _ in range(proto.layer_widths[k])]
                       for _ in range(2 * proto.n_sig[k])] for k in range(L)]
        self.ovars = [cnf.var() for _ in range(proto.layer_widths[-1])]
        for k in range(L):                               # no contradictions
            m = proto.n_sig[k]
            n_hidden = m - (n_inputs if (k == 0 or proto.skips[k]) else 0)
            for i in range(n_hidden if raw_constants else m):
                for j in range(proto.layer_widths[k]):
                    cnf.add([-self.wvars[k][i][j], -self.wvars[k][i + m][j]])
        if symmetry:
            for k in range(L):
                cols = [[self.wvars[k][i][j] for i in range(2 * proto.n_sig[k])]
                        for j in range(proto.layer_widths[k])]
                if k == L - 1:
                    cols = [[self.ovars[j]] + c for j, c in enumerate(cols)]
                for a, b in zip(cols, cols[1:]):
                    _lex_geq(cnf, a, b)

    def add_row(self, x, y):
        proto, cnf = self.proto, self.cnf
        values = []                                      # per layer: list of literals
        for k in range(len(proto.layers)):
            m = proto.n_sig[k]
            sig = []                                     # literal int, or True/False
            for l in proto.sources[k]:
                sig.extend(values[l])
            if k == 0 or proto.skips[k]:
                sig.extend(bool(b) for b in x)
            aug = sig + [_neg(s) for s in sig]
            outs = []
            for j in range(proto.layer_widths[k]):
                v = cnf.var()
                ws = [self.wvars[k][i][j] for i in range(2 * m)]
                if proto.kinds[k] == 'and':
                    _and_gate(cnf, v, ws, aug)
                else:
                    _or_gate(cnf, v, ws, aug)
                outs.append(v)
            values.append(outs)
        out = cnf.var()
        _or_gate(cnf, out, self.ovars, values[-1])
        cnf.add([out] if y else [-out])

    def take(self):
        """Clauses added since the last take()."""
        c, self.cnf.clauses = self.cnf.clauses, []
        return c


def _neg(s):
    return (not s) if isinstance(s, bool) else -s


def _and_gate(cnf, v, ws, sig):
    """v ↔ ∧_i (w_i → s_i)."""
    why_not = []                                         # literals: "input i kills v"
    for w, s in zip(ws, sig):
        if s is True:
            continue
        if s is False:
            cnf.add([-v, -w])
            why_not.append(w)
        else:
            cnf.add([-v, -w, s])
            a = cnf.var()                                # a ↔ w ∧ ¬s (one side)
            cnf.add([-a, w])
            cnf.add([-a, -s])
            why_not.append(a)
    cnf.add([v] + why_not)


def _or_gate(cnf, v, ws, sig):
    """v ↔ ∨_i (w_i ∧ s_i)."""
    why = []
    for w, s in zip(ws, sig):
        if s is False:
            continue
        if s is True:
            cnf.add([-w, v])
            why.append(w)
        else:
            cnf.add([-w, -s, v])
            b = cnf.var()
            cnf.add([-b, w])
            cnf.add([-b, s])
            why.append(b)
    cnf.add([-v] + why)


def _lex_geq(cnf, a, b):
    """Vector a ≥ vector b lexicographically (first element most significant)."""
    eq = None                                            # None = "prefix equal" is true
    for ai, bi in zip(a, b):
        pre = [] if eq is None else [-eq]
        cnf.add(pre + [ai, -bi])                         # equal so far → not (a_i=0, b_i=1)
        nxt = cnf.var()
        cnf.add(pre + [-ai, -bi, nxt])                   # equal so far and a_i = b_i → still equal
        cnf.add(pre + [ai, bi, nxt])
        eq = nxt


def monk2_core_rows(data):
    """The 64 MONK-2 inputs where every attribute not at its first value
    takes its second value: one per pattern of first values. Being exact on
    them is necessary for being exact on all 432, so UNSAT on these rows is
    a proof for the whole domain."""
    first = [0, 3, 6, 8, 11, 15]
    second = [1, 4, 7, 9, 12, 16]
    rows = []
    for x in data:
        if all(x[f] or x[s] for f, s in zip(first, second)):
            rows.append(x)
    return rows


def decode(n_inputs, spec, model, wvars, ovars):
    true = set(l for l in model if l > 0)
    net = Circuit(n_inputs, spec, seed=0)
    for k, layer in enumerate(net.layers):
        for i, row in enumerate(layer.W):
            for j in range(len(row)):
                row[j] = int(wvars[k][i][j] in true)
    net.out_w = [int(o in true) for o in ovars]
    return net


def solve(n_inputs, spec, data, start_rows=None, solver="cadical195",
          symmetry=True):
    """('SAT', net, info) with a network verified on every row of `data`, or
    ('UNSAT', None, info). No time limit: use solve_many() for that.

    Counterexample-guided: constrain only `start_rows` (default: all rows),
    and whenever the solver's network is wrong on other rows of `data`, add
    those rows and solve again (incrementally). UNSAT on any subset of the
    rows is a proof for the whole of `data`."""
    from pysat.solvers import Solver
    t0 = time.perf_counter()
    enc = Encoder(n_inputs, spec, symmetry)
    rows = list(data) if start_rows is None else list(start_rows)
    for x in rows:
        enc.add_row(x, data[x])
    info = {"rounds": 0, "rows": len(rows), "encode_s": time.perf_counter() - t0}
    with Solver(name=solver) as s:
        while True:
            s.append_formula(enc.take())
            info["vars"] = enc.cnf.n
            info["rounds"] += 1
            t1 = time.perf_counter()
            res = s.solve()
            info["solve_s"] = info.get("solve_s", 0) + time.perf_counter() - t1
            if not res:
                return "UNSAT", None, info
            net = decode(n_inputs, spec, s.get_model(), enc.wvars, enc.ovars)
            wrong = [x for x, y in data.items() if net(x) != y]
            if not wrong:
                break
            for x in wrong[:32]:
                enc.add_row(x, data[x])
            info["rows"] += len(wrong[:32])
    contradiction = any(net.has_contradiction(k, j) for k in range(len(net.layers))
                        for j in range(net.layer_widths[k]))
    if contradiction:
        raise AssertionError("decoded network has a contradiction")
    info["set_weights"] = (sum(sum(map(sum, l.W)) for l in net.layers)
                           + sum(net.out_w))
    return "SAT", net, info


MONK_FIRST = [0, 3, 6, 8, 11, 15]
MONK_VALUES = [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9, 10], [11, 12, 13, 14], [15, 16]]


def monk2_solve(spec, solver="cadical195", symmetry=True):
    """Can `spec` (a Circuit spec over the 17 one-hot MONK inputs) compute
    MONK-2 exactly on all 432 inputs? Solved through an exact reduction:

    Exactness on the 64 inputs where every attribute not at its first value
    takes its second value is necessary. On those inputs every raw literal
    is f_i, ¬f_i or a constant (f_i = attribute i at its first value), so
    the shape restricted to them is the same shape over the 6 bits f_i, with
    raw-input constants allowed (a neuron reading f and ¬f). UNSAT there is
    a proof for the full shape. Conversely, a solution maps back to the 17
    inputs exactly: f_i → its bit, an AND constant → f_i ∧ (second value),
    an OR constant → OR of all of attribute i's values. The mapped network
    computes the same function of the f bits everywhere, which is checked
    on all 432 inputs before 'SAT' is returned.
    Returns (verdict, net or None, info)."""
    from pysat.solvers import Solver
    from bool_net import all_inputs
    from datasets import load_monks
    t0 = time.perf_counter()
    enc = Encoder(6, spec, symmetry, raw_constants=True)
    for f in all_inputs(6):
        enc.add_row(f, int(sum(f) == 2))
    info = {"vars": enc.cnf.n, "encode_s": time.perf_counter() - t0}
    with Solver(name=solver, bootstrap_with=enc.take()) as s:
        t1 = time.perf_counter()
        res = s.solve()
        info["solve_s"] = time.perf_counter() - t1
        if not res:
            return "UNSAT", None, info
        net6 = decode(6, spec, s.get_model(), enc.wvars, enc.ovars)
    net = _lift_to_monk(net6, spec)
    _, test = load_monks(2)
    errors = sum(net(x) != y for x, y in test.items())
    contradiction = any(net.has_contradiction(k, j) for k in range(len(net.layers))
                        for j in range(net.layer_widths[k]))
    if errors or contradiction:
        raise AssertionError(f"lifted network is wrong: {errors} errors, "
                             f"contradiction={contradiction}")
    info["set_weights"] = (sum(sum(map(sum, l.W)) for l in net.layers)
                           + sum(net.out_w))
    return "SAT", net, info


def _lift_to_monk(net6, spec):
    net = Circuit(17, spec, seed=0)
    for k, (small, big) in enumerate(zip(net6.layers, net.layers)):
        for row in big.W:
            for j in range(len(row)):
                row[j] = 0
        m6, m17 = net6.n_sig[k], net.n_sig[k]
        raw = (k == 0 or net.skips[k])
        h = m6 - (6 if raw else 0)                       # hidden signals come first
        for j in range(small.output_width):
            for i in range(h):                           # hidden signals: same index
                big.W[i][j] = small.W[i][j]
                big.W[i + m17][j] = small.W[i + m6][j]
            if not raw:
                continue
            for a in range(6):
                pos, neg = small.W[h + a][j], small.W[h + a + m6][j]
                f = h + MONK_FIRST[a]
                if pos and neg:                          # a constant neuron
                    big.W[f][j] = 1
                    if small.kind == 'and':              # f ∧ (second value) = 0
                        big.W[h + MONK_VALUES[a][1]][j] = 1
                    else:                                # OR of all values = 1
                        for v in MONK_VALUES[a]:
                            big.W[h + v][j] = 1
                elif pos:
                    big.W[f][j] = 1
                elif neg:
                    big.W[f + m17][j] = 1
    net.out_w = list(net6.out_w)
    return net


def _child(conn, args):
    fn, args = args[0], args[1:]
    try:
        verdict, net, info = fn(*args)
        conn.send((verdict, None if net is None else net.get_state(), info))
    except Exception as e:                               # report, don't hang the parent
        conn.send(("ERROR", None, {"error": repr(e)}))
    conn.close()


def solve_many(jobs, time_limit, processes, on_done=None):
    """jobs: list of (key, fn, *args), fn being solve or monk2_solve. Runs up to `processes`
    solves at once, each in its own process, killed after `time_limit`
    seconds of wall time (the solvers ignore interrupts while they hold the
    interpreter, so the limit is enforced from outside). Returns
    {key: (verdict, state, info)}; verdict 'SAT', 'UNSAT' or 'TIMEOUT'
    (undecided). on_done(key, result) is called as each finishes."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    pending = list(jobs)
    running = {}                                         # key -> (proc, conn, t0)
    results = {}
    while pending or running:
        while pending and len(running) < processes:
            key, *args = pending.pop(0)
            parent, child = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_child, args=(child, tuple(args)))
            p.start()
            child.close()
            running[key] = (p, parent, time.perf_counter())
        time.sleep(0.2)
        for key, (p, conn, t0) in list(running.items()):
            res = None
            if conn.poll():
                res = conn.recv()
            elif time.perf_counter() - t0 > time_limit:
                p.terminate()
                res = ("TIMEOUT", None, {"solve_s": time_limit})
            elif not p.is_alive():
                res = ("ERROR", None, {"error": f"exit code {p.exitcode}"})
            if res is not None:
                p.join()
                conn.close()
                del running[key]
                res[2]["wall_s"] = time.perf_counter() - t0
                results[key] = res
                if on_done:
                    on_done(key, res)
    return results
