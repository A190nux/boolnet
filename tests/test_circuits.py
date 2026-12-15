"""Tests for circuits.py (README Step 30)."""

import random
import unittest

from bool_net import BooleanNetwork, PackedData, all_inputs, parity, train, compute_loss
from circuits import Circuit, stage_chain_spec, and_twin


def random_circuit(rng, n, spec, flips=6):
    c = Circuit(n, spec, seed=rng.randint(0, 2**31), density=rng.choice([0.05, 0.3, None]))
    wids = list(c.all_weight_ids())
    for w in rng.sample(wids, min(len(wids), rng.randint(0, flips))):
        c.flip_weight(w)
    return c


class TestCircuit(unittest.TestCase):

    def test_all_and_circuit_is_boolean_network(self):
        rng = random.Random(1)
        for n, widths in [(3, [4, 4]), (4, [6, 3, 2]), (5, [8, 4])]:
            pd = PackedData({x: parity(x) for x in all_inputs(n)})
            for _ in range(10):
                seed = rng.randint(0, 2**31)
                net = BooleanNetwork(n, widths, seed=seed)
                c = Circuit(n, [('and', w, False) for w in widths], seed=seed)
                self.assertEqual(c.get_state(), net.get_state())
                self.assertEqual(c.forward_packed(pd), net.forward_packed(pd))
                self.assertEqual(c.backward_packed(pd), net.backward_packed(pd))

    def test_backward_matches_brute_force(self):
        rng = random.Random(2)
        specs = [
            [('and', 4, False), ('or', 3, False)],
            [('or', 4, False), ('and', 3, False)],
            [('and', 5, False), ('or', 4, False), ('and', 3, False)],
            [('and', 3, False), ('and', 3, True), ('or', 2, False), ('and', 2, True)],
            stage_chain_spec(1, 3, 2),
            stage_chain_spec(2, 2, 3),
            [('or', 4, False), ('or', 3, True), ('and', 3, False), ('or', 2, True)],
        ]
        checked = 0
        for spec in specs:
            for n in (3, 4):
                rows = all_inputs(n)
                for _ in range(10):
                    c = random_circuit(rng, n, spec)
                    pd = PackedData({x: 0 for x in rng.sample(rows, rng.randint(1, len(rows)))})
                    for subset in (None, rng.getrandbits(pd.n_rows)):
                        self.assertEqual(c.backward_packed(pd, subset),
                                         c.backward_packed_bruteforce(pd, subset),
                                         f"{spec} n={n}")
                        checked += 1
        self.assertGreater(checked, 200)

    def test_interior_or_layer_is_an_and_layer_by_de_morgan(self):
        # OR_{i∈S} a_i = ¬ AND_{i∈S} ¬a_i, and the next layer reads both
        # polarities: so an OR layer with masks S_j equals an AND layer with
        # the complementary masks whose consumers read the other polarity.
        # A one-to-one map on weights preserves the function and every
        # derivative — interior OR layers add nothing.
        rng = random.Random(3)
        for n, w in [(3, (4, 3, 2)), (4, (5, 4, 3)), (5, (6, 6, 2))]:
            pd = PackedData({x: 0 for x in all_inputs(n)})
            for _ in range(15):
                c = random_circuit(rng, n, [('and', w[0], False), ('or', w[1], False),
                                            ('and', w[2], False)])
                t = Circuit(n, and_twin(c.spec), seed=0)
                t.out_w = c.out_w[:]
                t.layers[0].W = [r[:] for r in c.layers[0].W]
                m1, m2 = c.n_sig[1], c.n_sig[2]

                def comp(i, m):
                    return i + m if i < m else i - m

                for i in range(2 * m1):
                    for j in range(w[1]):
                        t.layers[1].W[comp(i, m1)][j] = c.layers[1].W[i][j]
                for i in range(2 * m2):
                    for j in range(w[2]):
                        t.layers[2].W[comp(i, m2)][j] = c.layers[2].W[i][j]

                def mapped(wid):
                    if wid[0] == 'layer' and wid[1] in (1, 2):
                        _, k, i, j = wid
                        return ('layer', k, comp(i, c.n_sig[k]), j)
                    return wid

                self.assertEqual(t.forward_packed(pd), c.forward_packed(pd))
                dc = c.backward_packed(pd)
                dt = t.backward_packed(pd)
                self.assertEqual({mapped(w_): d for w_, d in dc.items()}, dt)

    def test_stage_chain_traces_stay_within_the_stage(self):
        rng = random.Random(4)
        for k in (1, 2, 3):
            for n in (4, 6):
                pd = PackedData({x: parity(x) for x in all_inputs(n)})
                for _ in range(10):
                    c = random_circuit(rng, n, stage_chain_spec(k, 3, 4), flips=10)
                    for s in range(len(c.layers) - 1):
                        for p in range(c.layer_widths[s]):
                            dom = c.post_dominator(s, p)
                            if dom is not None:
                                self.assertLessEqual(dom[0], k + 1)
                    st = {'log': []}
                    c.backward_packed(pd, stats=st)
                    for s, p, log in st['log']:
                        dom = c.post_dominator(s, p)
                        for (d, how), _ in log.items():
                            self.assertLessEqual(d, dom[0])

    def test_neck_skips_backward_and_dominators(self):
        # Stage chains whose first layers also read earlier necks (Step 31):
        # backward exact vs brute force; every trace stops at or before its
        # stem's post-dominator; with D=1 every post-dominator is within
        # k+1 layers, and with D>=2 some neck's only post-dominator is the
        # output (its paths can alternate between disjoint necks).
        rng = random.Random(5)
        far = 0
        for k, stages, w, D in [(1, 4, 3, 1), (1, 4, 3, 2), (1, 5, 2, None),
                                (2, 3, 3, None), (1, 6, 2, 2)]:
            spec = stage_chain_spec(k, stages, w, neck_skip=D)
            for n in (3, 4):
                pd = PackedData({x: parity(x) for x in all_inputs(n)})
                for _ in range(8):
                    c = random_circuit(rng, n, spec, flips=12)
                    self.assertEqual(c.backward_packed(pd, pd.full >> 1),
                                     c.backward_packed_bruteforce(pd, pd.full >> 1))
                    st = {'log': []}
                    c.backward_packed(pd, stats=st)
                    for s, p, log in st['log']:
                        dom = c.post_dominator(s, p)
                        for (d, how), _ in log.items():
                            self.assertLessEqual(d, dom[0])
                    for s in range(len(c.layers) - 1):
                        for p in range(c.layer_widths[s]):
                            dom = c.post_dominator(s, p)
                            if dom is None:
                                continue
                            if D == 1:
                                self.assertLessEqual(dom[0], k + 1)
                            elif dom[0] > k + 1:
                                far += 1
        self.assertGreater(far, 0)

    def test_wide_necks_exact_and_bounded(self):
        # Necks of several OR bits (Step 32): backward exact vs brute force;
        # every stem trace, and every set-table trace, stops at the next cut
        # (≤ k+1 layers); some rows really are settled on a set of bits.
        rng = random.Random(3)
        settled_on_sets = 0
        for k, stages, w, b in [(1, 3, 4, 2), (1, 4, 3, 3), (2, 3, 3, 2), (1, 5, 3, 4)]:
            spec = stage_chain_spec(k, stages, w, neck=b)
            for n in (3, 4):
                pd = PackedData({x: parity(x) for x in all_inputs(n)})
                for _ in range(8):
                    c = random_circuit(rng, n, spec, flips=rng.randint(0, 25))
                    sub = rng.getrandbits(pd.n_rows)
                    st = {'log': [], 'set_log': []}
                    self.assertEqual(c.backward_packed(pd, sub, st),
                                     c.backward_packed_bruteforce(pd, sub))
                    for s, _, log in st['log'] + st['set_log']:
                        for d, how in log:
                            self.assertLessEqual(d, c.cut_distance(s))
                            self.assertLessEqual(d, k + 1)
                            settled_on_sets += how == 'set'
        self.assertGreater(settled_on_sets, 0)

    def test_cut_validation(self):
        with self.assertRaises(ValueError):          # a later layer reads past it
            Circuit(3, [('and', 3, False), ('or', 2, False, (), True),
                        ('and', 3, True), ('and', 2, False, (0,))])
        with self.assertRaises(ValueError):          # too wide for set tables
            Circuit(3, [('and', 8, False), ('or', 7, False, (), True), ('and', 2, True)])

    def test_training_works_and_stays_contradiction_free(self):
        data = {x: parity(x) for x in all_inputs(3)}
        for spec in (stage_chain_spec(1, 3, 2),
                     [('and', 6, False), ('or', 4, False), ('and', 4, False)]):
            c = Circuit(3, spec, seed=1)
            train(c, data, max_steps=200, verbose=False, seed=1, max_stuck=20)
            self.assertFalse(c.has_contradiction())
            self.assertLessEqual(compute_loss(c, data), 2)


if __name__ == "__main__":
    unittest.main()
