"""Tests for swap moves in the greedy mask climb, README Step 41."""

import random
import unittest
from unittest import mock

from bool_net import PackedData
from circuits import Circuit
import search
import tasks
from tests.test_joint import OR_SPEC, SHARED, _ref, monk2, trained

REF_COMMIT = '88ebc4a'
STUDENT = [('and', 32, False), ('and', 16, False)]


def cube_lits():
    """(literals x0, x1, x2, ¬x0, ¬x1, ¬x2 as masks over the 8 rows, full);
    row r has x0 = bit 0 of r, x1 = bit 1, x2 = bit 2."""
    full = (1 << 8) - 1
    pos = [sum(((r >> i) & 1) << r for r in range(8)) for i in range(3)]
    return pos + [~p & full for p in pos], full


def rows_of(*names):
    """Row mask of inputs written as 'x0x1x2' strings."""
    return sum(1 << sum(int(c) << i for i, c in enumerate(s)) for s in names)


def value_of(lits, mask, full, is_and):
    v = full if is_and else 0
    for i in mask:
        v = v & lits[i] if is_and else v | lits[i]
    return v


def count(lits, mask, req1, req0, full, is_and):
    v = value_of(lits, mask, full, is_and)
    return (req1 & v).bit_count() + (req0 & ~v).bit_count()


def neighbours(mask, n, forbid):
    """Every mask one add, removal or swap away that holds no literal with
    its complement."""
    mask = set(mask)
    ok = lambda m: not any(forbid.get(i) in m for i in m)
    for p in mask:
        yield mask - {p}
    for q in set(range(n)) - mask:
        if ok(mask | {q}):
            yield mask | {q}
        for p in mask:
            if ok((mask - {p}) | {q}):
                yield (mask - {p}) | {q}


def random_problem(rng, n_max=6, rows_max=40, out=False):
    n, rows = rng.randint(2, n_max), rng.randint(4, rows_max)
    full = (1 << rows) - 1
    pos = [rng.getrandbits(rows) for _ in range(n)]
    if out:                                     # the output OR: no complements
        lits, forbid = pos, {}
    else:
        lits = pos + [~p & full for p in pos]
        forbid = search._forbid_map(2 * n)
    care = rng.getrandbits(rows) | rng.getrandbits(rows)
    want = rng.getrandbits(rows)
    cur = {i if out or rng.random() < 0.5 else i + n
           for i in rng.sample(range(n), rng.randint(0, n))}
    return lits, care & want, care & ~want & full, full, cur, forbid


def as_array(lits, rows):
    nb = (rows + 63) // 64 * 8
    np = search._np
    return np.frombuffer(b''.join(x.to_bytes(nb, 'little') for x in lits),
                         dtype=np.uint64).reshape(len(lits), nb // 8)


class TestSwapClimb(unittest.TestCase):
    def check_cube(self, req1, req0, start, plain, swapped, end):
        lits, full = cube_lits()
        forbid = search._forbid_map(6)
        arrs = [None] + ([as_array(lits, 8)] if search._np is not None else [])
        for arr in arrs:
            args = (lits, req1, req0, full, True, start, forbid, arr)
            self.assertEqual(search._best_mask(*args)[1], plain)
            self.assertEqual(search._best_mask(*args, swaps=True), (end, swapped))

    def test_blind_spot_example(self):
        # start x2 ∧ ¬x1, end ¬x0 ∧ ¬x1
        req1, req0 = rows_of('000'), rows_of('100', '010')
        self.check_cube(req1, req0, {2, 4}, 2, 3, {3, 4})
        # the climb from the start alone: stuck there without swaps
        lits, full = cube_lits()
        args = (lits, req1, req0, full, True, {2, 4}, search._forbid_map(6))
        self.assertEqual(search._best_mask(*args, only_from=[{2, 4}]), ({2, 4}, 2))
        self.assertEqual(search._best_mask(*args, only_from=[{2, 4}], swaps=True), ({3, 4}, 3))

    def test_sign_flip_example(self):
        # start x1 ∧ x2, end ¬x1 ∧ x2
        self.check_cube(rows_of('010', '001'), rows_of('000', '011', '111'), {1, 2}, 3, 4,
                        {4, 2})

    def test_random_problems_against_brute_force(self):
        rng = random.Random(0)
        better = 0
        for t in range(1200):
            out = t % 4 == 3
            is_and = not out and t % 2 == 0
            lits, r1, r0, full, cur, forbid = random_problem(rng, 10, 150, out)
            m0, s0 = search._best_mask(lits, r1, r0, full, is_and, cur, forbid)
            m1, s1 = search._best_mask(lits, r1, r0, full, is_and, cur, forbid, swaps=True)
            self.assertEqual(s1, count(lits, m1, r1, r0, full, is_and))
            self.assertGreaterEqual(s1, s0)
            better += s1 > s0
            self.assertFalse(any(forbid.get(i) in m1 for i in m1))
            for m in neighbours(m1, len(lits), forbid):
                self.assertLessEqual(count(lits, m, r1, r0, full, is_and), s1)
        self.assertGreater(better, 20)          # swaps did something

    def test_first_swap_is_the_best_with_ties_to_lowest(self):
        # one climb whose start has no gaining add or removal: the first swap
        # must be the best one, lowest p then lowest q
        rng = random.Random(1)
        seen = 0
        for t in range(3000):
            is_and = t % 2 == 0
            lits, r1, r0, full, cur, forbid = random_problem(rng, 5, 24)
            sc = lambda m: count(lits, m, r1, r0, full, is_and)
            m, s = search._best_mask(lits, r1, r0, full, is_and, cur, forbid, only_from=[cur])
            best, end = 0, None
            for p in sorted(m):
                for q in range(len(lits)):
                    new = (m - {p}) | {q}
                    if q in m or any(forbid.get(i) in new for i in new):
                        continue
                    if sc(new) - s > best:
                        best, end = sc(new) - s, new
            if end is None:
                continue
            seen += 1
            for arr in [None] + ([as_array(lits, full.bit_length())]
                                 if search._np is not None else []):
                got = search._best_mask(lits, r1, r0, full, is_and, m, forbid, arr,
                                        only_from=[m], swaps=True)
                want = search._best_mask(lits, r1, r0, full, is_and, end, forbid, arr,
                                         only_from=[end], swaps=True)
                self.assertEqual(got, want)
        self.assertGreater(seen, 30)

    @unittest.skipIf(search._np is None, "needs NumPy >= 2")
    def test_numpy_and_python_agree(self):
        rng = random.Random(2)
        for t in range(600):
            out = t % 4 == 3
            is_and = not out and t % 2 == 0
            lits, r1, r0, full, cur, forbid = random_problem(rng, 10, 200, out)
            arr = as_array(lits, full.bit_length())
            a = search._best_mask(lits, r1, r0, full, is_and, cur, forbid, None, swaps=True)
            b = search._best_mask(lits, r1, r0, full, is_and, cur, forbid, arr, swaps=True)
            self.assertEqual(a, b)


def states():
    tr, _, _ = tasks.teacher_task(32, [16, 8], 800, 10, seed=0)
    small = PackedData(tr)
    for spec, n, pd in ((SHARED, 17, monk2()), (OR_SPEC, 17, monk2()),
                        ([('and', 16, False), ('and', 8, False)], 32, small)):
        for seed in range(2):
            yield trained(n, spec, pd, seed), pd


class TestSwapRewrites(unittest.TestCase):
    def test_paths_and_modes_agree_and_are_exact(self):
        hits = 0
        for net, pd in states():
            state = net.get_state()
            for k, j in search._neurons(net):
                plain = search.best_rewrite(net, pd, k, j)
                got = []
                for use in (True, False):
                    for rows in (False, True):
                        with mock.patch.object(search, 'USE_NUMPY', use), \
                                mock.patch.object(search, 'NUMPY_MIN_WORDS', 1), \
                                mock.patch.object(search, 'ROWS_MAX_SHARE', 1.0):
                            got.append(search.best_rewrite(net, pd, k, j, rows=rows, swaps=True))
                self.assertTrue(all(g == got[0] for g in got))
                if got[0] is None:
                    self.assertIsNone(plain)
                    continue
                self.assertLessEqual(got[0][0], plain[0])
                hits += got[0][0] < plain[0]
                search._apply_mask(net, k, j, got[0][1])
                self.assertEqual(search.errors_mask(net, pd).bit_count(), got[0][0])
                self.assertFalse(net.has_contradiction())
                net.set_state(state)
        self.assertGreater(hits, 0)

    def test_best_update_predicts_the_error_rows(self):
        for net, pd in states():
            rc = search.rewrite_cache(net, pd)
            loss = (rc.base ^ rc.y).bit_count()
            a = search.best_update(rc, loss)
            b = search.best_update(rc, loss, swaps=True)
            if a is not None:
                self.assertLessEqual(b.new_loss, a.new_loss)
            if b is not None:
                search._apply_checked(net, pd, b)       # raises on any wrong row


class TestSwapSearch(unittest.TestCase):
    def test_runs_predict_exactly(self):
        # _apply_checked compares every rewrite's predicted wrong rows with
        # the forward pass and raises on a difference
        for how in ('stuck', 'always'):
            hits = 0
            for spec in (SHARED, OR_SPEC):
                net, p = Circuit(17, spec, seed=1), {}
                with mock.patch.object(search, '_apply_checked',
                                       wraps=search._apply_checked) as chk:
                    r = search.rewrite_search(net, monk2(), max_steps=300, seed=1, kick=4,
                                              swaps=how, profile=p)
                self.assertGreater(chk.call_count, 0)
                self.assertEqual(search.errors_mask(net, monk2()).bit_count(), r['best'])
                self.assertFalse(net.has_contradiction())
                if how == 'stuck':
                    # every stuck step tried swaps; those that missed kicked
                    self.assertEqual(p['swap_steps'] - p['swap_hits'], p['kicks'])
                    hits += p['swap_hits']
                else:
                    self.assertNotIn('swap_steps', p)
            if how == 'stuck':
                self.assertGreater(hits, 0)

    def test_modes_and_paths_give_the_same_runs(self):
        for how in ('stuck', 'always'):
            ends = []
            for use, mode in ((True, 'plain'), (False, 'plain'), (True, 'rows')):
                net = Circuit(17, SHARED, seed=2)
                with mock.patch.object(search, 'USE_NUMPY', use), \
                        mock.patch.object(search, 'NUMPY_MIN_WORDS', 1):
                    r = search.rewrite_search(net, monk2(), max_steps=150, seed=2, kick=4,
                                              swaps=how, mask_mode=mode)
                ends.append((net.get_state(), r['best'], r['steps']))
            self.assertTrue(all(e == ends[0] for e in ends))

    def test_pairs_keep_the_plain_climb(self):
        real, calls = search._best_mask, []

        def spy(*a, **kw):
            calls.append(kw.get('swaps', False))
            return real(*a, **kw)
        net = trained(17, SHARED, monk2(), 0)
        rc = search.rewrite_cache(net, monk2())
        with mock.patch.object(search, '_best_mask', spy):
            search._pair_step(rc, 10 ** 9, search.JointOpts())
        self.assertTrue(calls)
        self.assertFalse(any(calls))

    def test_bad_switch(self):
        net = Circuit(17, SHARED, seed=0)
        for bad in (True, False, 'restart', 1):
            with self.assertRaises(ValueError):
                search.rewrite_search(net, monk2(), max_steps=1, swaps=bad)
        for how in ('stuck', 'always'):
            with self.assertRaises(ValueError):
                search.rewrite_search(net, monk2(), max_steps=1, swaps=how, mask_mode='batch')
        search.rewrite_search(net, monk2(), max_steps=1, mask_mode='batch')

    def test_swaps_off_is_identical_to_88ebc4a(self):
        ref = _ref(REF_COMMIT)
        if ref is None:
            self.skipTest("no git history")
        circuits_ref, search_ref = ref
        tr, _, _ = tasks.teacher_task(64, [16, 8], 2000, 10, seed=0)
        runs = [(17, SHARED, monk2(), 300, 0, {}), (17, OR_SPEC, monk2(), 300, 1, {}),
                (17, SHARED, monk2(), 150, 2, {'joint': 'stuck'}),
                (17, SHARED, monk2(), 200, 3, {'multistart': 'restart', 'patience': 5}),
                (17, SHARED, monk2(), 60, 3, {'multistart': 4}),
                (17, SHARED, monk2(), 100, 4, {'mask_mode': 'batch'}),
                (17, SHARED, monk2(), 100, 4, {'mask_mode': 'rows'}),
                (64, STUDENT, PackedData(tr), 60, 0, {})]
        for n, spec, pd, steps, seed, kw in runs:
            new, old = Circuit(n, spec, seed=seed), circuits_ref.Circuit(n, spec, seed=seed)
            args = dict(max_steps=steps, seed=seed, kick=4, **kw)
            a = search.rewrite_search(new, pd, **args)
            b = search_ref.rewrite_search(old, pd, **args)
            c = search.rewrite_search(Circuit(n, spec, seed=seed), pd, swaps=None, **args)
            for r in (a, c):
                self.assertEqual((r['steps'], r['best'], r['fit_step']),
                                 (b['steps'], b['best'], b['fit_step']), (seed, kw))
            self.assertEqual(new.get_state(), old.get_state(), (seed, kw))


class TestSwapHarness(unittest.TestCase):
    def test_gate_rule(self):
        import test as harness
        row = lambda plain, swaps, cost: {"plain": plain, "swaps": swaps,
                                          ("np", "plain"): 2.0, ("np", "swaps"): 2.0 * cost}
        rows = [row(10, 9, 1.5)] * 8 + [row(10, 10, 2.5)] * 8
        self.assertTrue(harness._swap_gate(rows)["go"])                 # 8 hits, cost 2.0
        self.assertFalse(harness._swap_gate(rows[1:] + [row(10, 10, 1)])["go"])
        self.assertFalse(harness._swap_gate(rows[:15] + [row(10, 10, 3)])["go"])

    def test_verdict_rule(self):
        import test as harness
        up, flat, down = [1.0, 2.0, 3.0], [-1.0, 0.0, 1.0], [-3.0, -3.1, -2.9]
        v = harness._swap_verdict([up, up, up])
        self.assertTrue(v["win"])
        self.assertAlmostEqual(v["avg"], 2.0)
        self.assertAlmostEqual(v["se"], (3 * (1 / 3)) ** 0.5 / 3)
        self.assertFalse(harness._swap_verdict([flat, flat, flat])["win"])
        big = [10.0, 10.1, 9.9]
        self.assertFalse(harness._swap_verdict([big, big, down])["win"])     # one task is worse

    def test_drop_reclimb_exact_and_never_worse(self):
        import test as harness
        rng = random.Random(3)
        for t in range(300):
            out = t % 4 == 3
            is_and = not out and t % 2 == 0
            lits, r1, r0, full, cur, forbid = random_problem(rng, 8, 120, out)
            plain = search._best_mask(lits, r1, r0, full, is_and, cur, forbid)[1]
            got = [harness._drop_reclimb(lits, r1, r0, full, is_and, cur, forbid, arr)
                   for arr in [None] + ([as_array(lits, full.bit_length())]
                                        if search._np is not None else [])]
            m, s = got[0]
            self.assertEqual(got[-1], got[0])
            self.assertGreaterEqual(s, plain)
            self.assertEqual(s, count(lits, m, r1, r0, full, is_and))
            self.assertFalse(any(forbid.get(i) in m for i in m))


if __name__ == "__main__":
    unittest.main()
