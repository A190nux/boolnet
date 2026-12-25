"""Tests for linked rewrites and the weighted climb, README Step 42."""

import random
import unittest
from unittest import mock

import baselines
from bool_net import PackedData, all_inputs
from circuits import Circuit
import search
import tasks
from tests.test_joint import OR_SPEC, SHARED, _ref, monk2, trained
from tests.test_swaps import as_array, random_problem, value_of

REF_COMMIT = '8ed535c'
STUDENT = [('and', 32, False), ('and', 16, False)]


def ands(*widths):
    return [('and', w, False) for w in widths]


def set_masks(net, masks, out):
    for k, layer in enumerate(masks):
        for j, m in enumerate(layer):
            search._apply_mask(net, k, j, set(m))
    net.out_w = [int(j in out) for j in range(len(net.out_w))]


def toy():
    """Target x0 & ~(x1 & x2); h0 = x0, idle a = x1, b = h0."""
    pd = PackedData({x: int(x[0] and not (x[1] and x[2])) for x in all_inputs(3)})
    net = Circuit(3, ands(2, 1), seed=0)
    set_masks(net, [[{0}, {1}], [{0}]], {0})
    return net, pd


def random_states(count, seed=0):
    """Random sparse AND nets of 2 and 3 layers on noisy random labels, with
    some last-layer neurons not selected (so that some neurons are idle)."""
    rng = random.Random(seed)
    for t in range(count):
        n = rng.randint(4, 8)
        widths = [rng.randint(3, 7) for _ in range(2 + t % 2)]
        net = tasks.sparse_net(n, widths, fanin=rng.randint(1, 2), seed=rng.randrange(10 ** 6),
                               kinds=['and'] * len(widths))
        net.out_w = [int(rng.random() < 0.6) for _ in net.out_w]
        rows = tasks.random_rows(n, min(2 ** n, 100), seed=rng.randrange(10 ** 6))
        yield net, PackedData(rows)


def step_input(net, pd):
    rc = search.rewrite_cache(net, pd)
    return rc, (rc.base ^ rc.y).bit_count()


class TestWeightedClimb(unittest.TestCase):
    def problems(self, seed, count):
        rng = random.Random(seed)
        for _ in range(count):
            lits, P, N, full, cur, forbid = random_problem(rng, 10, 200)
            if rng.random() < 0.7:              # few rows to win
                P &= rng.getrandbits(full.bit_length()) & rng.getrandbits(full.bit_length())
            yield lits, P, N, full, cur, forbid

    def test_gain_is_a_direct_count_and_no_complements(self):
        better = 0
        for lits, P, N, full, cur, forbid in self.problems(0, 800):
            gains = []
            for use_w in (True, False):
                m, g = search._weighted_climb(lits, P, N, full, forbid, use_w=use_w)
                v = value_of(lits, m, full, True)
                self.assertEqual(g, (P & v).bit_count() - (N & v).bit_count())
                self.assertFalse(any(forbid[i] in m for i in m))
                gains.append(g)
            better += gains[0] > gains[1]
            m, g = search._weighted_climb(lits, P, N, full, forbid, use_w=False, start=cur)
            v = value_of(lits, cur, full, True)
            self.assertGreaterEqual(g, (P & v).bit_count() - (N & v).bit_count())
        self.assertGreater(better, 20)          # w did something

    def test_never_below_the_end_of_an_earlier_stage(self):
        for lits, P, N, full, _, forbid in self.problems(3, 1500):
            stages = [(4, 1), (2, 1), (1, 1)]
            _, g = search._weighted_climb(lits, P, N, full, forbid, stages=stages)
            ends = [search._weighted_climb(lits, P, N, full, forbid, stages=stages[:i])[1]
                    for i in (1, 2)]
            self.assertGreaterEqual(g, max(ends))

    def test_without_w_it_is_the_plain_climb(self):
        for lits, P, N, full, _, forbid in self.problems(1, 300):
            m, g = search._weighted_climb(lits, P, N, full, forbid, use_w=False)
            pm, sc = search._best_mask(lits, P, N, full, True, (), forbid, only_from=[()])
            self.assertEqual((set(m), g + N.bit_count()), (pm, sc))

    @unittest.skipIf(search._np is None, "needs NumPy >= 2")
    def test_numpy_and_python_agree(self):
        for lits, P, N, full, cur, forbid in self.problems(2, 600):
            arr = as_array(lits, full.bit_length())
            for kw in ({}, {'start': cur, 'use_w': False}, {'start': cur, 'stages': [(1, 8)]}):
                self.assertEqual(search._weighted_climb(lits, P, N, full, forbid, None, **kw),
                                 search._weighted_climb(lits, P, N, full, forbid, arr, **kw))


class TestLinkedStep(unittest.TestCase):
    def test_toy_only_the_link_solves(self):
        net, pd = toy()
        rc, loss = step_input(net, pd)
        self.assertEqual(loss, 1)
        self.assertIsNone(search.best_update(rc, loss))
        self.assertIsNone(search.best_update(rc, loss, swaps=True))
        self.assertIsNone(search._pair_step(rc, loss, search.JointOpts(10 ** 9, 10 ** 9)))
        self.assertIsNone(search.weighted_step(rc, loss))
        rw = search.linked_step(rc, loss)
        self.assertEqual(search._apply_checked(net, pd, rw), 0)
        self.assertEqual([e[:2] for e in rw.edits], [(0, 1), (1, 0)])

    def test_deeper_reader_aims_at_its_own_right_value(self):
        # output = ~b, b = h0 = x0, target ~x0 | (x1 & x2): b is wrongly 1 on
        # a row labelled 1, so the label is not what b should be there
        pd = PackedData({x: int(not x[0] or (x[1] and x[2])) for x in all_inputs(3)})
        net = Circuit(3, ands(2, 1, 1), seed=0)
        set_masks(net, [[{0}, {1}], [{0}], [{1}]], {0})
        rc, loss = step_input(net, pd)
        self.assertEqual(loss, 1)
        self.assertIsNone(search.best_update(rc, loss))
        rw = search.linked_step(rc, loss, kinds=('block',))
        self.assertEqual(search._apply_checked(net, pd, rw), 0)

    def test_each_kind_predicts_the_exact_rows(self):
        hits = {}
        for net, pd in random_states(500):
            rc, loss = step_input(net, pd)
            state = net.get_state()
            singles = []
            for kind in search.LINKED_KINDS:
                rw = search.linked_step(rc, loss, kinds=(kind,))
                self.assertEqual(net.get_state(), state)
                if rw is None:
                    continue
                singles.append(rw.new_loss)
                self.assertLess(rw.new_loss, loss)
                self.assertEqual(search._linked_kind(rc, rw), kind)
                search._apply_checked(net, pd, rw)      # raises on any wrong row
                self.assertFalse(net.has_contradiction())
                net.set_state(state)
                key = kind, len(net.layers)
                hits[key] = hits.get(key, 0) + 1
            rw = search.linked_step(rc, loss)
            self.assertEqual(None if rw is None else rw.new_loss, min(singles, default=None))
        for kind in search.LINKED_KINDS:
            for depth in (2, 3):
                self.assertGreater(hits.get((kind, depth), 0), 10, (kind, depth, hits))

    def test_idle_neurons_never_matter(self):
        rng = random.Random(5)
        seen = 0
        for net, pd in random_states(150, seed=1):
            rc, _ = step_input(net, pd)
            before = net.forward_packed(pd)
            for k, js in enumerate(search._idle_neurons(rc)):
                m = len(rc.lits[k]) // 2
                for j in js:
                    seen += 1
                    mask = {i + m * rng.randint(0, 1) for i in rng.sample(range(m), min(m, 2))}
                    search._apply_mask(net, k, j, mask)
                    self.assertEqual(net.forward_packed(pd), before)
        self.assertGreater(seen, 100)

    def test_no_idle_neuron_returns_none(self):
        net, pd = toy()
        search._apply_mask(net, 1, 0, {0, 1})           # b reads both: none idle
        rc, loss = step_input(net, pd)
        state = net.get_state()
        self.assertGreater(loss, 0)
        self.assertEqual(search._idle_neurons(rc)[0], [])
        self.assertIsNone(search.linked_step(rc, loss))
        self.assertEqual(net.get_state(), state)

    def test_paths_agree(self):
        if search._np is None:
            self.skipTest("needs NumPy >= 2")
        for net, pd in random_states(150, seed=2):
            for use_w in (True, False):
                got = []
                for use in (True, False):
                    with mock.patch.object(search, 'USE_NUMPY', use), \
                            mock.patch.object(search, 'NUMPY_MIN_WORDS', 1):
                        rc, loss = step_input(net, pd)
                        got.append((search.linked_step(rc, loss, use_w),
                                    search.weighted_step(rc, loss, use_w)))
                self.assertEqual(got[0], got[1])

    def test_other_shapes_are_refused(self):
        for spec in (OR_SPEC, [('and', 4, False), ('and', 3, True)]):
            net = Circuit(17, spec, seed=0)
            with self.assertRaises(NotImplementedError):
                search.rewrite_search(net, monk2(), max_steps=1, linked='stuck')


class TestLinkedSearch(unittest.TestCase):
    def test_runs_are_exact_and_paths_agree(self):
        for kw in ({'linked': 'stuck'}, {'weighted': 'stuck'}):
            name, hits = next(iter(kw)), 0
            for seed in range(2):
                ends = []
                for use in (True, False):
                    net, p = Circuit(17, SHARED, seed=seed), {}
                    with mock.patch.object(search, 'USE_NUMPY', use), \
                            mock.patch.object(search, 'NUMPY_MIN_WORDS', 1):
                        r = search.rewrite_search(net, monk2(), max_steps=200, seed=seed,
                                                  kick=4, profile=p, **kw)
                    self.assertEqual(search.errors_mask(net, monk2()).bit_count(), r['best'])
                    self.assertFalse(net.has_contradiction())
                    self.assertEqual(p[name + '_steps'] - p.get(name + '_hits', 0), p['kicks'])
                    self.assertNotIn('pair_hits', p)
                    ends.append((net.get_state(), r['best'], r['steps']))
                    hits += p.get(name + '_hits', 0)
                self.assertEqual(ends[0], ends[1])
            self.assertGreater(hits, 0)

    def test_bad_switch(self):
        net = Circuit(17, SHARED, seed=0)
        for name in ('linked', 'weighted'):
            for bad in (True, False, 'always'):
                with self.assertRaises(ValueError):
                    search.rewrite_search(net, monk2(), max_steps=1, **{name: bad})

    def test_off_is_identical_to_8ed535c(self):
        ref = _ref(REF_COMMIT)
        if ref is None:
            self.skipTest("no git history")
        circuits_ref, search_ref = ref
        tr, _, _ = tasks.teacher_task(64, [16, 8], 2000, 10, seed=0)
        runs = [(17, SHARED, monk2(), 300, 0, {}), (17, OR_SPEC, monk2(), 200, 1, {}),
                (17, SHARED, monk2(), 150, 2, {'joint': 'stuck'}),
                (17, SHARED, monk2(), 150, 3, {'swaps': 'stuck'}),
                (17, SHARED, monk2(), 60, 3, {'multistart': 4}),
                (17, SHARED, monk2(), 100, 4, {'mask_mode': 'batch'}),
                (64, STUDENT, PackedData(tr), 60, 0, {})]
        for n, spec, pd, steps, seed, kw in runs:
            args = dict(max_steps=steps, seed=seed, kick=4, **kw)
            pa, pb = {}, {}
            new, old = Circuit(n, spec, seed=seed), circuits_ref.Circuit(n, spec, seed=seed)
            ta, tb = [], []
            a = search.rewrite_search(new, pd, linked=None, weighted=None, profile=pa, trace=ta,
                                      **args)
            b = search_ref.rewrite_search(old, pd, profile=pb, trace=tb, **args)
            for key in ('steps', 'best', 'fit_step'):
                self.assertEqual(a[key], b[key], (seed, kw))
            self.assertEqual([t[1:] for t in ta], [t[1:] for t in tb])
            counts = lambda p: {k: v for k, v in p.items() if isinstance(v, int)}
            self.assertEqual(counts(pa), counts(pb))
            self.assertEqual(new.get_state(), old.get_state(), (seed, kw))


class TestTasksAndRules(unittest.TestCase):
    def test_two_layer_task(self):
        tr, te, t = tasks.two_layer_task(500, 200, seed=3)
        self.assertEqual((len(tr), len(te)), (500, 200))
        self.assertFalse(set(tr) & set(te))
        self.assertEqual(t.layer_widths, [24, 4])
        first = [set(m) for m in t.layers[0].reqs()]
        self.assertTrue(all(len({i % 64 for i in m}) == 2 for m in first))
        reads = [i for m in t.layers[1].reqs() for i in m]
        self.assertEqual(sorted(reads), list(range(24, 48)))    # complements, once each
        for x, lab in list(te.items())[:100]:
            lit = lambda i: x[i] if i < 64 else 1 - x[i - 64]
            h = [all(lit(i) for i in m) for m in first]
            self.assertEqual(lab, int(any(not any(h[6 * j:6 * j + 6]) for j in range(4))))
        self.assertEqual(tasks.two_layer_task(500, 200, seed=3)[:2], (tr, te))

    def test_complement_teacher(self):
        tr, te, t = tasks.complement_teacher_task(32, [16, 8], 300, 100, seed=1)
        reads = [i for m in t.layers[1].reqs() for i in m]
        self.assertTrue(any(i < 16 for i in reads) and any(i >= 16 for i in reads))
        self.assertTrue(all(len(m) == 2 for m in t.layers[1].reqs()))
        self.assertTrue(all(t(x) == lab for x, lab in list(te.items())[:50]))

    def test_rule_list(self):
        tr, te, _ = tasks.teacher_task(32, [16, 8], 2000, 500, seed=0)
        rl = baselines.RuleList(tr)
        pt = PackedData(te)
        out = rl.forward_packed(pt)
        self.assertEqual([rl(x) for x in pt.rows], [(out >> i) & 1 for i in range(len(te))])
        self.assertGreater(1 - (out ^ pt.y_mask).bit_count() / len(te), 0.97)
        # tightening can shrink a useful rule to nothing; the list goes on then
        tr, _, _ = tasks.teacher_task(256, [32, 16], 4000, 5, seed=101)
        rl, p = baselines.RuleList(tr), PackedData(tr)
        self.assertEqual(rl.forward_packed(p), p.y_mask)
        self.assertEqual(baselines.RuleList({(0, 1): 0, (1, 1): 0}).rules, [])


class TestLinkedHarness(unittest.TestCase):
    def test_gate_rule(self):
        import test as harness
        row = lambda better, cost: {"plain": 10, "linked": 10 - better,
                                    ("np", "plain"): 2.0, ("np", "linked"): 2.0 * cost}
        rows = [row(1, 4)] * 12 + [row(0, 8)] * 4
        self.assertTrue(harness._linked_gate(rows)["go"])               # 12 hits, cost 5.0
        self.assertFalse(harness._linked_gate(rows[1:] + [row(0, 1)])["go"])
        self.assertFalse(harness._linked_gate(rows[:15] + [row(0, 9)])["go"])


if __name__ == "__main__":
    unittest.main()
