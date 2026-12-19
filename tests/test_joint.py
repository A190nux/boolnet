"""Tests for multi-neuron (joint) rewrites, README Step 40."""

import importlib
import itertools
import os
import random
import subprocess
import sys
import tempfile
import unittest

from bool_net import PackedData, all_inputs
from circuits import Circuit, stage_chain_spec
from datasets import load_monks
import search
import tasks

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_COMMIT = '048c20e'
_REFS = {}


def _ref(commit=REF_COMMIT):
    """(circuits, search) as of `commit`, loaded out of git under new names,
    as test.py's _speed_reference does. None if git or the commit is missing."""
    if commit in _REFS:
        return _REFS[commit]
    try:
        show = lambda f: subprocess.run(["git", "-C", HERE, "show", f"{commit}:{f}"],
                                        check=True, capture_output=True, text=True).stdout
        csrc, ssrc = show("circuits.py"), show("search.py")
    except (OSError, subprocess.CalledProcessError):
        _REFS[commit] = None
        return None
    d = tempfile.mkdtemp(prefix=f"boolnet_test_{commit}_")
    cname, sname = f"circuits_t{commit}", f"search_t{commit}"
    with open(os.path.join(d, cname + ".py"), "w") as fh:
        fh.write(csrc)
    with open(os.path.join(d, sname + ".py"), "w") as fh:
        fh.write(ssrc.replace("from circuits import", f"from {cname} import"))
    sys.path.insert(0, d)
    _REFS[commit] = (importlib.import_module(cname), importlib.import_module(sname))
    return _REFS[commit]


_MONK = None


def monk2():
    global _MONK
    if _MONK is None:
        _MONK = PackedData(load_monks(2)[0])
    return _MONK


SHARED = [('and', 8, False), ('and', 4, False), ('and', 4, False)]
OR_SPEC = [('and', 6, False), ('or', 4, False), ('and', 3, False)]


def trained(n, spec, pd, seed, steps=40):
    """A net a few rewrite steps in, so most neurons are live."""
    net = Circuit(n, spec, seed=seed)
    search.rewrite_search(net, pd, max_steps=steps, seed=seed, kick=4)
    return net


def check_joint(tc, net, pd, layers=None, triples=20, seed=0):
    """Every pair (and some triples) of the given layers equals brute force;
    returns how many requests had a nonzero joint mask."""
    rng = random.Random(seed)
    ctx = net.sensitivity_context(pd)
    last = len(net.layers) - 1
    nonzero = 0
    for k in (layers if layers is not None else range(last + 1)):
        w = net.layer_widths[k]
        reqs = [(k, T) for T in itertools.combinations(range(w), 2)]
        if w >= 3:
            reqs += [(k, tuple(sorted(rng.sample(range(w), 3)))) for _ in range(triples)]
        got = net.joint_sensitivities(ctx, reqs)
        for (kk, T), g in zip(reqs, got):
            tc.assertEqual(g, search.brute_joint_sensitivity(net, pd, kk, T), (kk, T))
            nonzero += g != 0
    return nonzero


class TestJointSensitivities(unittest.TestCase):
    def test_joint_matches_brute_all_and(self):
        pd = monk2()
        nz = 0
        for seed in range(3):
            nz += check_joint(self, trained(17, SHARED, pd, seed), pd, layers=[0, 1], seed=seed)
        tr, _, _ = tasks.teacher_task(64, [16, 8], 2000, 10, seed=0)
        tpd = PackedData(tr)
        nz += check_joint(self, trained(64, [('and', 32, False), ('and', 16, False)], tpd, 0),
                          tpd, layers=[0], triples=5)
        self.assertGreater(nz, 0)

    def test_joint_matches_brute_on_chains(self):
        pd = monk2()
        nz = 0
        for spec in (stage_chain_spec(1, 3, 4, neck=4), stage_chain_spec(2, 2, 4, neck=2)):
            for seed in range(3):
                net = trained(17, spec, pd, seed)
                nz += check_joint(self, net, pd, layers=range(len(net.layers) - 1), seed=seed)
        self.assertGreater(nz, 0)

    def test_joint_last_layer_matches_brute(self):
        pd = monk2()
        nz = 0
        for seed in range(3):
            net = trained(17, SHARED, pd, seed)
            nz += check_joint(self, net, pd, layers=[2], triples=0)
        self.assertGreater(nz, 0)

    def test_joint_or_layers(self):
        pd = monk2()
        nz = 0
        for seed in range(3):
            nz += check_joint(self, trained(17, OR_SPEC, pd, seed), pd, seed=seed)
        self.assertGreater(nz, 0)

    def test_singleton_equals_sens(self):
        pd = monk2()
        net = trained(17, stage_chain_spec(1, 3, 4, neck=4), pd, 1)
        ctx = net.sensitivity_context(pd)
        for k, w in enumerate(net.layer_widths):
            got = net.joint_sensitivities(ctx, [(k, (j,)) for j in range(w)])
            self.assertEqual(got, ctx.sens[k])

    def test_stale_context_raises(self):
        pd = monk2()
        net = trained(17, SHARED, pd, 0)
        ctx = net.sensitivity_context(pd)
        net.flip_weight(('layer', 0, 0, 0))
        with self.assertRaises(ValueError):
            net.joint_sensitivities(ctx, [(0, (0, 1))])
        net.flip_weight(('layer', 0, 0, 0))
        net.out_w[0] ^= 1
        with self.assertRaises(ValueError):
            net.joint_sensitivities(ctx, [(0, (0, 1))])

    def test_neuron_sensitivities_unchanged(self):
        ref = _ref()
        if ref is None:
            self.skipTest("git or the reference commit is unavailable")
        circuits_ref = ref[0]
        pd = monk2()
        for spec in (SHARED, stage_chain_spec(1, 3, 4, neck=4), OR_SPEC):
            net = trained(17, spec, pd, 2)
            old = circuits_ref.Circuit(17, net.spec, seed=0)
            old.set_state(net.get_state())
            self.assertEqual(net.neuron_sensitivities(pd), old.neuron_sensitivities(pd))
            ctx = net.sensitivity_context(pd)
            self.assertEqual((ctx.sens, ctx.aug, ctx.outs), old.neuron_sensitivities(pd))


MONK_SHAPES = [
    stage_chain_spec(2, 2, 4, neck=2), stage_chain_spec(2, 2, 4, neck=4),
    stage_chain_spec(1, 3, 4, neck=2), stage_chain_spec(1, 3, 4, neck=4),
    stage_chain_spec(1, 2, 6, neck=3), SHARED,
]


def ref_net(net):
    circuits_ref = _ref()[0]
    old = circuits_ref.Circuit(net.n_inputs, net.spec, seed=0)
    old.set_state(net.get_state())
    return old


def as_old(rw):
    """A Rewrite as best_rewrite_step's (new loss, k, j, mask) tuple."""
    if rw is None:
        return None
    (e,) = rw.edits
    return rw.new_loss, e.k, (None if e.k == 'out' else e.j), set(e.mask)


class TestUpdateContract(unittest.TestCase):
    def setUp(self):
        if _ref() is None:
            self.skipTest("git or the reference commit is unavailable")

    def _walk(self, net, pd, steps, seed):
        """Rewrite-search-like states: apply the best update, else 4 random
        safe flips. At each, best_update equals the Step 39 code's
        best_rewrite_step, and its predicted error mask is exact."""
        search_ref = _ref()[1]
        rng = random.Random(seed)
        wids = list(net.all_weight_ids())
        found = 0
        for _ in range(steps):
            loss = search.errors_mask(net, pd).bit_count()
            if loss == 0:
                break
            rc = search.rewrite_cache(net, pd)
            rw = search.best_update(rc, loss)
            old = ref_net(net)
            want = search_ref.best_rewrite_step(old, pd, loss, search_ref.rewrite_cache(old, pd))
            self.assertEqual(as_old(rw), want)
            self.assertEqual(search.best_rewrite_step(net, pd, loss, rc), want)
            if rw is not None:
                found += 1
                search.apply_rewrite(net, rw)
                self.assertEqual(search.errors_mask(net, pd), rw.new_wrong)
                self.assertEqual(search.errors_mask(net, pd).bit_count(), rw.new_loss)
                self.assertFalse(net.has_contradiction())
            else:
                search._kick(net, rng, wids, 4)
        return found

    def test_best_update_matches_best_rewrite_step(self):
        pd = monk2()
        found = self._walk(Circuit(17, stage_chain_spec(1, 3, 4, neck=4), seed=0), pd, 120, 0)
        tr, _, _ = tasks.teacher_task(64, [16, 8], 2000, 10, seed=0)
        found += self._walk(Circuit(64, [('and', 32, False), ('and', 16, False)], seed=0),
                            PackedData(tr), 80, 1)
        self.assertGreater(found, 20)

    def test_step_input_positional_compat(self):
        search_ref = _ref()[1]
        pd = monk2()
        net = trained(17, SHARED, pd, 0)
        rc = search.rewrite_cache(net, pd)
        old = search_ref.rewrite_cache(ref_net(net), pd)
        self.assertIsInstance(rc, tuple)
        self.assertEqual(tuple(rc[:4]), tuple(old[:4]))
        self.assertEqual(rc[4], {})
        self.assertEqual((rc.sens, rc.lits, rc.vals, rc.base), tuple(old[:4]))
        self.assertEqual(rc.y, pd.y_mask)
        self.assertEqual(rc.full, pd.full)
        self.assertEqual(rc.n_out, 1)
        self.assertEqual(rc.kinds, net.kinds)
        for k, layer in enumerate(net.layers):
            self.assertEqual([list(m) for m in rc.masks[k]], layer.reqs())
        self.assertEqual(list(rc.masks['out']), [j for j, w in enumerate(net.out_w) if w])

    def test_rewrite_search_identical_to_048c20e(self):
        search_ref = _ref()[1]
        circuits_ref = _ref()[0]
        tr, _, _ = tasks.teacher_task(64, [16, 8], 2000, 10, seed=0)
        mux, _ = tasks.multiplexer(4, 1000, 10, seed=0)
        runs = [(17, spec, monk2(), 300, s, {}) for spec in MONK_SHAPES for s in (0, 1)]
        runs += [(64, [('and', 32, False), ('and', 16, False)], PackedData(tr), 60, 0, {}),
                 (20, [('and', 16, False)], PackedData(mux), 60, 0, {}),
                 (17, SHARED, monk2(), 300, 3, {'multistart': 'restart', 'patience': 5})]
        for n, spec, pd, steps, seed, kw in runs:
            new = Circuit(n, spec, seed=seed)
            old = circuits_ref.Circuit(n, spec, seed=seed)
            args = dict(max_steps=steps, seed=seed, kick=4, patience=kw.pop('patience', 100), **kw)
            a = search.rewrite_search(new, pd, **args)
            b = search_ref.rewrite_search(old, pd, **args)
            self.assertEqual((a['steps'], a['best'], a['fit_step']),
                             (b['steps'], b['best'], b['fit_step']), (n, spec, seed))
            self.assertEqual(new.get_state(), old.get_state(), (n, spec, seed))


BIG = 10 ** 9          # a threshold every pair result beats: exercises application


def xor_net():
    pd = PackedData({x: x[0] ^ x[1] for x in all_inputs(2)})
    net = Circuit(2, [('and', 2, False)], seed=0)
    net.layers[0].W = [[1, 0], [0, 1], [0, 0], [0, 0]]       # a = x0, b = x1
    net.out_w = [1, 1]
    return net, pd


def joint_of(net, rc, k, T):
    return net.joint_sensitivities(rc.ctx, [(k, T)])[0]


class TestPairRewrite(unittest.TestCase):
    def check_pair(self, net, pd, k, pair, threshold=BIG, trace=None):
        """best_pair_rewrite on one pair; if it returns, applying it gives
        exactly the predicted wrong rows. Returns the Rewrite."""
        rc = search.rewrite_cache(net, pd)
        rw = search.best_pair_rewrite(rc, threshold, k, pair, joint_of(net, rc, k, pair),
                                      trace=trace)
        if rw is not None:
            state = net.get_state()
            search.apply_rewrite(net, rw)
            self.assertEqual(search.errors_mask(net, pd), rw.new_wrong, (k, pair, rw))
            self.assertEqual(rw.new_loss, rw.new_wrong.bit_count())
            self.assertFalse(net.has_contradiction())
            self.assertTrue(all(e.k == k for e in rw.edits))
            self.assertEqual([e.j for e in rw.edits], sorted({e.j for e in rw.edits}))
            net.set_state(state)
        return rw

    def test_xor_pair_fixes_what_singles_cannot(self):
        net, pd = xor_net()
        rc = search.rewrite_cache(net, pd)
        self.assertEqual(search.errors_mask(net, pd).bit_count(), 1)
        self.assertIsNone(search.best_update(rc, 1))
        rw = search.best_pair_rewrite(rc, 1, 0, (0, 1), joint_of(net, rc, 0, (0, 1)))
        self.assertIsNotNone(rw)
        self.assertEqual(rw.new_loss, 0)
        self.assertEqual(len(rw.edits), 2)
        search.apply_rewrite(net, rw)
        self.assertEqual(search.errors_mask(net, pd), 0)
        self.assertFalse(net.has_contradiction())

    def test_pair_prediction_exact_all_and(self):
        pd = monk2()
        applied = 0
        for seed in range(5):
            net = trained(17, SHARED, pd, seed)
            for k, w in enumerate(net.layer_widths):
                for pair in itertools.combinations(range(w), 2):
                    applied += self.check_pair(net, pd, k, pair) is not None
        tr, _, _ = tasks.teacher_task(64, [16, 8], 2000, 10, seed=0)
        tpd = PackedData(tr)
        rng = random.Random(0)
        for seed in range(5):
            net = trained(64, [('and', 32, False), ('and', 16, False)], tpd, seed)
            for k, w in enumerate(net.layer_widths):
                pairs = list(itertools.combinations(range(w), 2))
                for pair in rng.sample(pairs, 12):
                    applied += self.check_pair(net, tpd, k, pair) is not None
        self.assertGreater(applied, 50)

    def test_pair_prediction_exact_or_layers(self):
        pd = monk2()
        applied = 0
        for seed in range(5):
            net = trained(17, OR_SPEC, pd, seed)
            for k, w in enumerate(net.layer_widths):
                for pair in itertools.combinations(range(w), 2):
                    applied += self.check_pair(net, pd, k, pair) is not None
        self.assertGreater(applied, 10)

    def test_pair_degenerate_neurons(self):
        pd = monk2()
        for seed in range(3):
            net = trained(17, SHARED, pd, seed)
            W = net.layers[0].W
            for i in range(len(W)):               # neuron 0: two values of attribute 1
                W[i][0] = int(i in (0, 1))        # (one-hot), so always 0: dead
            for i in range(len(W)):               # neuron 2 gets neuron 1's mask
                W[i][2] = W[i][1]
            self.assertFalse(net.has_contradiction())
            rc = search.rewrite_cache(net, pd)
            self.assertEqual(rc.vals[0][0], 0)
            for pair in ((0, 1), (0, 3), (1, 2)):
                self.check_pair(net, pd, 0, pair)
                self.check_pair(net, pd, 0, pair, threshold=search.errors_mask(net, pd).bit_count())

    def test_pair_monotone_after_first_round(self):
        pd = monk2()
        traces = 0
        for seed in range(3):
            net = trained(17, SHARED, pd, seed)
            for k, w in enumerate(net.layer_widths):
                for pair in itertools.combinations(range(w), 2):
                    trace = []
                    self.check_pair(net, pd, k, pair, trace=trace)
                    for t in trace:
                        traces += 1
                        self.assertTrue(all(x >= y for x, y in zip(t[1:], t[2:])), t)
        self.assertGreater(traces, 0)

    def test_separable_skip_is_exact(self):
        """Separable live pairs are rare in trained nets, so build them: in
        out = (a ∧ x0) ∨ (b ∧ ¬x0) the two neurons never share a say. There
        the pair rewrite gains no more than the two single rewrites do."""
        n = 6
        rows = list(all_inputs(n))
        rng = random.Random(1)
        checked = 0
        for case in range(80):
            labels = {x: rng.getrandbits(1) for x in rows}
            pd = PackedData(labels)
            net = Circuit(n, [('and', 2, False), ('and', 2, True)], seed=case)
            L1 = net.layers[1]
            L1.W = [[int((i, j) in ((0, 0), (2, 0), (1, 1), (n + 4, 1))) for j in range(2)]
                    for i in range(L1.input_width)]
            net.out_w = [1, 1]
            L0 = net.layers[0]
            L0.W = [[0, 0] for _ in range(L0.input_width)]
            for j in range(2):
                for v in rng.sample(range(n), 2):
                    L0.W[v + rng.choice((0, n))][j] = 1
            self.assertFalse(net.has_contradiction())
            rc = search.rewrite_cache(net, pd)
            Ca, Cb = rc.sens[0]
            Cab = joint_of(net, rc, 0, (0, 1))
            if not (Ca and Cb):
                continue
            self.assertTrue(search._separable(Ca, Cb, Cab))
            W = rc.base ^ rc.y
            loss = W.bit_count()
            ga = loss - search._single(rc, W, 0, 0)[0]
            gb = loss - search._single(rc, W, 0, 1)[0]
            rw = search.best_pair_rewrite(rc, BIG, 0, (0, 1), Cab)
            best = loss if rw is None else rw.new_loss
            self.assertGreaterEqual(best, loss - ga - gb)
            checked += 1
        self.assertGreaterEqual(checked, 50)

    def test_pair_formulas(self):
        """Δ, the conditional say and the optimistic targets, against a
        row-by-row truth table of the pair's effect."""
        rng = random.Random(3)
        n = 64
        full = (1 << n) - 1
        for _ in range(200):
            W, Ca, Cb, Cab, da, db = (rng.getrandbits(n) for _ in range(6))
            C = {(0, 0): 0, (1, 0): Ca, (0, 1): Cb, (1, 1): Cab}
            delta = search._pair_change(Ca, Cb, Cab, da, db)
            S, Wd = search._conditional(Ca, Cb, Cab, W, db)
            So, Wo = search._optimistic(Ca, Cb, Cab, W, full)
            for r in range(n):
                bit = lambda m: (m >> r) & 1
                p = (bit(da), bit(db))
                self.assertEqual(bit(delta), bit(C[p]))
                self.assertEqual(bit(S), bit(C[(1, p[1])]) ^ bit(C[(0, p[1])]))
                self.assertEqual(bit(Wd), bit(W) ^ bit(C[(0, p[1])]))
                ok = [any(bit(W) ^ bit(C[(x, y)]) == 0 for y in (0, 1)) for x in (0, 1)]
                self.assertEqual(bit(So), int(ok[0] != ok[1]))
                self.assertEqual(bit(Wo), int(ok[1] and not ok[0]))
            self.assertEqual(search._separable(Ca & ~Cb, Cb & ~Ca, (Ca ^ Cb) & (Ca | Cb)), True)


def pool_pairs(rc, pool):
    """The pool rule of Design §1 (with the Task 4 ruling), re-derived: per
    layer, the sensitive neurons by (|W & ~C_j|, j), first `pool`; all pairs."""
    W = rc.base ^ rc.y
    out = []
    for k, sk in enumerate(rc.sens):
        cands = sorted(((W & ~c).bit_count(), j) for j, c in enumerate(sk) if c)[:pool]
        js = sorted(j for _, j in cands)
        out += [(k, p) for p in itertools.combinations(js, 2)]
    return out


_STATES = {}


def step_states():
    """30 MONK-2 states 150 rewrite steps in (past the early phase where
    single rewrites still improve on most steps)."""
    pd = monk2()
    for si, spec in enumerate(MONK_SHAPES):
        for seed in range(5):
            if (si, seed) not in _STATES:
                _STATES[(si, seed)] = trained(17, spec, pd, seed, steps=150).get_state()
            net = Circuit(17, spec, seed=seed)
            net.set_state(_STATES[(si, seed)])
            yield net, pd


def kicked_states():
    """step_states() after 4 random flips each, so single rewrites improve."""
    for i, (net, pd) in enumerate(step_states()):
        search._kick(net, random.Random(i), list(net.all_weight_ids()), 4)
        yield net, pd


class TestPairStep(unittest.TestCase):
    def test_pair_step_order_and_pruning(self):
        found = 0
        opts = search.JointOpts(budget=10 ** 9)
        for net, pd in step_states():
            rc = search.rewrite_cache(net, pd)
            W = rc.base ^ rc.y
            loss = W.bit_count()
            got = search._pair_step(rc, loss, opts)
            cand = []
            for k, (a, b) in pool_pairs(rc, opts.pool):
                Ca, Cb, Cab = rc.sens[k][a], rc.sens[k][b], joint_of(net, rc, k, (a, b))
                if not search._separable(Ca, Cb, Cab):
                    cand.append(((W & ~(Ca | Cb | Cab)).bit_count(), k, a, b, Cab))
            want = None
            for lb, k, a, b, Cab in sorted(cand, key=lambda t: t[:4]):
                rw = search.best_pair_rewrite(rc, BIG, k, (a, b), Cab, opts.rounds)
                if rw is not None and rw.new_loss < (loss if want is None else want.new_loss):
                    want = rw
            self.assertEqual(got, want)
            found += got is not None
        self.assertGreater(found, 5)

    def test_best_update_prefers_single_on_tie(self):
        opts = search.JointOpts(budget=10 ** 9)
        ties = 0
        for net, pd in itertools.chain(step_states(), kicked_states()):
            rc = search.rewrite_cache(net, pd)
            loss = (rc.base ^ rc.y).bit_count()
            single = search.best_update(rc, loss)
            pair = search._pair_step(rc, BIG, opts)
            if single is None or pair is None or pair.new_loss != single.new_loss:
                continue
            ties += 1
            self.assertEqual(search.best_update(rc, loss, joint=opts), single)
        self.assertGreater(ties, 0)

    def test_best_update_takes_strictly_better_pair(self):
        net, pd = xor_net()
        rc = search.rewrite_cache(net, pd)
        rw = search.best_update(rc, 1, joint=search.JointOpts())
        self.assertEqual((rw.new_loss, len(rw.edits)), (0, 2))
        better = 0
        for net, pd in itertools.chain(step_states(), kicked_states()):
            rc = search.rewrite_cache(net, pd)
            loss = (rc.base ^ rc.y).bit_count()
            single = search.best_update(rc, loss)
            rw = search.best_update(rc, loss, joint=search.JointOpts(budget=10 ** 9))
            if single is None:
                self.assertTrue(rw is None or rw.new_loss < loss)
            else:
                self.assertLessEqual(rw.new_loss, single.new_loss)
                if rw != single:
                    better += 1
                    self.assertLess(rw.new_loss, single.new_loss)
        self.assertGreater(better, 0)

    def test_pair_step_never_worse(self):
        for net, pd in step_states():
            rc = search.rewrite_cache(net, pd)
            loss = (rc.base ^ rc.y).bit_count()
            for th in (loss, loss - 1, loss // 2):
                for budget in (1, 8):
                    rw = search._pair_step(rc, th, search.JointOpts(budget=budget))
                    self.assertTrue(rw is None or rw.new_loss < th, (th, rw))

    def test_pool_is_one_batched_request(self):
        calls = []
        orig = Circuit.joint_sensitivities

        def spy(self, ctx, requests):
            calls.append(list(requests))
            return orig(self, ctx, requests)

        Circuit.joint_sensitivities = spy
        try:
            for net, pd in step_states():
                rc = search.rewrite_cache(net, pd)
                loss = (rc.base ^ rc.y).bit_count()
                calls.clear()
                prof = {}
                search._pair_step(rc, loss, search.JointOpts(), prof)
                pairs = pool_pairs(rc, 6)
                self.assertEqual(len(calls), 1 if pairs else 0)
                if pairs:
                    self.assertEqual(sorted(calls[0]), sorted(pairs))
                    self.assertEqual(prof['pairs_traced'], len(pairs))
                    self.assertLessEqual(prof.get('pairs_searched', 0), 8)
                    for key in ('pairs_skipped', 'pair_s', 'trace_s'):
                        self.assertIn(key, prof)
        finally:
            Circuit.joint_sensitivities = orig


def no_time(r):
    return {k: v for k, v in r.items() if k not in ('time_s', 'fit_s')}


class TestJointSearch(unittest.TestCase):
    def test_joint_off_is_identical(self):
        tr, _, _ = tasks.teacher_task(64, [16, 8], 2000, 10, seed=0)
        mux, _ = tasks.multiplexer(4, 1000, 10, seed=0)
        cases = [(17, stage_chain_spec(1, 3, 4, neck=4), monk2(), 200),
                 (64, [('and', 32, False), ('and', 16, False)], PackedData(tr), 40),
                 (20, [('and', 16, False)], PackedData(mux), 40)]
        for n, spec, pd, steps in cases:
            for seed in range(3):
                a, b = Circuit(n, spec, seed=seed), Circuit(n, spec, seed=seed)
                ra = search.rewrite_search(a, pd, max_steps=steps, seed=seed, kick=4)
                rb = search.rewrite_search(b, pd, max_steps=steps, seed=seed, kick=4, joint=None)
                self.assertEqual(no_time(ra), no_time(rb))
                self.assertEqual(a.get_state(), b.get_state())

    def test_joint_modes_exact_and_never_worse(self):
        pd = monk2()
        # restarts are rare (2-5 per run) and ~10% find a pair: run that
        # mode where they do (shared [8,4,4]), the others on a chain
        for mode, spec, steps in (('stuck', stage_chain_spec(1, 3, 4, neck=4), 250),
                                  ('always', stage_chain_spec(1, 3, 4, neck=4), 150),
                                  ('restart', SHARED, 400)):
            pairs = 0
            for seed in range(3):
                net = Circuit(17, spec, seed=seed)
                start = search.errors_mask(net, pd).bit_count()
                prof = {}
                r = search.rewrite_search(net, pd, max_steps=steps, seed=seed, kick=4, patience=20,
                                          joint=mode, profile=prof)
                end = search.errors_mask(net, pd).bit_count()
                self.assertLessEqual(end, start)
                self.assertEqual(end, r['best'])
                self.assertFalse(net.has_contradiction())
                self.assertGreater(prof.get('pair_steps', 0), 0, mode)
                pairs += prof.get('pair_hits', 0)
            self.assertGreater(pairs, 0, mode)

    def test_joint_reproducible(self):
        pd = monk2()
        for mode in ('stuck', 'always'):
            out = []
            for _ in range(2):
                net = Circuit(17, SHARED, seed=5)
                r = search.rewrite_search(net, pd, max_steps=300, seed=5, kick=4, patience=20,
                                          joint=mode)
                out.append((no_time(r), net.get_state()))
            self.assertEqual(out[0], out[1])

    def test_joint_finds_xor(self):
        net, pd = xor_net()
        r = search.rewrite_search(net, pd, max_steps=5, seed=0, kick=0, joint='stuck')
        self.assertEqual(r['best'], 0)
        self.assertLessEqual(r['fit_step'], 2)
        net, pd = xor_net()
        r = search.rewrite_search(net, pd, max_steps=5, seed=0, kick=0)
        self.assertEqual(r['best'], 1)

    def test_joint_bad_mode(self):
        net, pd = xor_net()
        with self.assertRaises(ValueError):
            search.rewrite_search(net, pd, max_steps=5, joint='sometimes')

    def test_joint_time_cap(self):
        import time
        tr, _, _ = tasks.teacher_task(128, [32, 16], 2000, 10, seed=0)
        pd = PackedData(tr)
        net = Circuit(128, [('and', 32, False), ('and', 16, False)], seed=0)
        t = time.perf_counter()
        search.rewrite_search(net, pd, max_steps=10 ** 9, seed=0, kick=4, joint='always',
                              max_time=0.5)
        elapsed = time.perf_counter() - t
        t = time.perf_counter()
        search.rewrite_search(net, pd, max_steps=1, seed=1, kick=4, joint='always')
        one = time.perf_counter() - t
        self.assertLess(elapsed, 0.5 + 2 * one + 0.05)


_HARNESS = None


def harness():
    """test.py, loaded by path (the name `test` is the standard library's)."""
    global _HARNESS
    if _HARNESS is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("boolnet_harness",
                                                      os.path.join(HERE, "test.py"))
        _HARNESS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_HARNESS)
    return _HARNESS


def gate_row(errors, plain, pair, pair_edits, pair8=None, pair8_edits=0, ms_plain=10.0, ms_pair8=20.0):
    return {"errors": errors, "plain": plain, "pair": pair, "pair_edits": pair_edits,
            "pair8": pair if pair8 is None else pair8,
            "pair8_edits": pair_edits if pair8 is None else pair8_edits,
            "ms_plain": ms_plain, "ms_pair8": ms_pair8}


class TestJointHarness(unittest.TestCase):
    def test_gate_counts_only_two_neuron_improvements(self):
        res = [(("teacher", 64, [32, 16], 0), gate_row(100, 100, 98, 1)),     # one-neuron result
               (("teacher", 64, [32, 16], 1), gate_row(100, 100, 97, 2)),     # a real pair
               (("teacher", 64, [32, 16], 2), gate_row(100, 100, 100, 0)),
               (("teacher", 64, [32, 16], 3), gate_row(100, 90, 80, 2)),      # plain improves: not stuck
               (("monk", 17, None, 0), gate_row(5, 5, 3, 2)),                 # MONK: not in the gate
               (("monk", 17, None, 1), None)]
        g = harness()._joint_gate_summary(res)
        self.assertEqual(g["stuck"], 3)
        self.assertEqual(g["hits"], 1)
        self.assertEqual(g["hits_any"], 2)
        self.assertEqual(g["hits8"], 1)
        self.assertAlmostEqual(g["cost"], 3.0)
        self.assertFalse(g["go"])

    def test_tune_score_penalizes_errors_when_plain_fits(self):
        h = harness()
        r = lambda e: {"errors": e}
        by = {(0, 0): [r(0)] * 4, (0, 1): [r(0), r(2), r(0), r(0)], (0, 2): [r(0)] * 4,
              (1, 0): [r(10)] * 4, (1, 1): [r(10)] * 4, (1, 2): [r(12)] * 4}
        scores = h._joint_tune_scores(by, n_tasks=2, n_cfg=3)
        self.assertEqual(scores[0], 1.0)
        self.assertEqual(scores[1], float('inf'))
        self.assertAlmostEqual(scores[2], (1.0 + 1.2) / 2)


if __name__ == '__main__':
    unittest.main()
