import unittest

from bool_net import PackedData, train
from circuits import Circuit, stage_chain_spec
from datasets import load_monks
import search
import tasks


class TestTasks(unittest.TestCase):
    def test_multiplexer_labels_and_split(self):
        self.assertEqual(tasks.multiplexer_label((1, 0, 0, 0, 1, 0), 2), 1)
        self.assertEqual(tasks.multiplexer_label((1, 0, 1, 1, 0, 1), 2), 0)
        tr, te = tasks.multiplexer(2, 40, 24, seed=1)      # whole 6-mux domain
        self.assertEqual(len(tr) + len(te), 64)
        self.assertFalse(set(tr) & set(te))
        for x, y in {**tr, **te}.items():
            self.assertEqual(y, x[2 + 2 * x[0] + x[1]])
        tr, te = tasks.multiplexer(4, 300, 300, seed=2)    # sampled 20-mux
        self.assertEqual((len(tr), len(te)), (300, 300))
        self.assertFalse(set(tr) & set(te))
        self.assertEqual(tasks.multiplexer(4, 50, 50, seed=2), tasks.multiplexer(4, 50, 50, seed=2))

    def test_teacher_labels_its_rows_and_is_balanced(self):
        tr, te, t = tasks.teacher_task(32, [8, 4], 400, 400, seed=3)
        self.assertFalse(set(tr) & set(te))
        for x, y in list(tr.items())[:100]:
            self.assertEqual(y, t(x))
        share = sum(tr.values()) / len(tr)
        self.assertTrue(0.2 <= share <= 0.8, share)
        for layer in t.layers:
            for row in layer.W:
                self.assertTrue(all(v in (0, 1) for v in row))

    def test_sparse_net_fanin(self):
        net = tasks.sparse_net(16, [8, 8, 4], fanin=2, seed=0, outputs=1)
        self.assertEqual(net.out_w, [1, 0, 0, 0])
        self.assertEqual([L.kind for L in net.layers], ['and', 'or', 'and'])
        for layer in net.layers:
            for j in range(layer.output_width):
                self.assertEqual(sum(layer.W[i][j] for i in range(layer.input_width)), 2)


class TestSensitivitiesAndCaps(unittest.TestCase):
    def test_neuron_sensitivities_match_brute_force(self):
        pd = PackedData(tasks.random_rows(16, 300, seed=0))
        for seed in range(4):
            for widths in ([8, 16, 4], [16, 8, 8, 4]):
                net = tasks.sparse_net(16, widths, fanin=2, seed=seed, outputs=1)
                self.assertEqual(net.neuron_sensitivities(pd)[0],
                                 search.brute_sensitivities(net, pd))
        pd = PackedData(load_monks(2)[0])
        net = Circuit(17, stage_chain_spec(1, 3, 4, neck=4), seed=0)
        search.rewrite_search(net, pd, max_steps=50, seed=0, kick=4)
        self.assertEqual(net.neuron_sensitivities(pd)[0], search.brute_sensitivities(net, pd))

    def test_time_caps_keep_best_state(self):
        tr, _ = tasks.multiplexer(4, 2000, 10, seed=0)
        pd = PackedData(tr)
        net = Circuit(20, [('and', 16, False)], seed=0)
        start = search.errors_mask(net, pd).bit_count()
        r = search.rewrite_search(net, pd, max_steps=10 ** 9, seed=0, max_time=0.5)
        self.assertLessEqual(search.errors_mask(net, pd).bit_count(), start)
        self.assertEqual(search.errors_mask(net, pd).bit_count(), r["best"])
        net = Circuit(20, [('and', 16, False)], seed=0)
        train(net, pd, verbose=False, seed=0, max_steps=10 ** 6, max_stuck=10 ** 6, max_time=1.0)
        self.assertLessEqual(search.errors_mask(net, pd).bit_count(), start)


if __name__ == "__main__":
    unittest.main()
