import random
import unittest

from bool_net import PackedData, all_inputs, parity
from circuits import Circuit, stage_chain_spec
from datasets import load_monks
import search


def monk2():
    return PackedData(load_monks(2)[0])


class TestSearch(unittest.TestCase):
    def test_flip_deltas_exact(self):
        pd = monk2()
        for spec in (stage_chain_spec(1, 3, 4, neck=4), stage_chain_spec(2, 2, 4, neck=2)):
            net = Circuit(17, spec, seed=3)
            err = search.errors_mask(net, pd)
            deltas = search.flip_deltas(net, pd, err)
            for w in list(net.all_weight_ids())[::5]:
                net.flip_weight(w)
                new = search.errors_mask(net, pd).bit_count()
                net.flip_weight(w)
                self.assertEqual(new - err.bit_count(), deltas.get(w, 0), w)

    def test_rewrite_prediction_exact_and_contradiction_free(self):
        pd = monk2()
        for seed in range(3):
            net = Circuit(17, stage_chain_spec(1, 3, 4, neck=4), seed=seed)
            for k, j in search._neurons(net):
                res = search.best_rewrite(net, pd, k, j)
                if res is None:
                    continue
                state = net.get_state()
                search._apply_mask(net, k, j, res[1])
                self.assertEqual(search.errors_mask(net, pd).bit_count(), res[0])
                self.assertFalse(net.has_contradiction())
                net.set_state(state)

    def test_searches_never_end_worse_and_stay_boolean(self):
        pd = monk2()
        for fn, kw in [(search.tabu_search, {"max_steps": 300}),
                       (search.anneal, {"max_steps": 3000}),
                       (search.rewrite_search, {"max_steps": 30})]:
            net = Circuit(17, stage_chain_spec(1, 3, 4, neck=2), seed=1)
            start = search.errors_mask(net, pd).bit_count()
            r = fn(net, pd, seed=0, **kw)
            end = search.errors_mask(net, pd).bit_count()
            self.assertLessEqual(end, start)
            self.assertEqual(end, r["best"])
            self.assertFalse(net.has_contradiction())
            for layer in net.layers:
                for row in layer.W:
                    self.assertTrue(all(v in (0, 1) for v in row))

    def test_searches_fit_a_small_problem(self):
        pd = PackedData({x: parity(x) for x in all_inputs(3)})
        for fn, kw in [(search.tabu_search, {"max_steps": 3000}),
                       (search.anneal, {"max_steps": 40000}),
                       (search.rewrite_search, {"max_steps": 500})]:
            fits = 0
            for seed in range(3):
                net = Circuit(3, [('and', 6, False), ('and', 4, False)], seed=seed)
                fits += fn(net, pd, seed=seed, **kw)["fit"]
            self.assertGreater(fits, 0, fn.__name__)

    def test_reproducible(self):
        pd = monk2()
        out = []
        for _ in range(2):
            net = Circuit(17, stage_chain_spec(1, 3, 4, neck=2), seed=4)
            search.tabu_search(net, pd, max_steps=200, seed=7)
            out.append(net.get_state())
        self.assertEqual(out[0], out[1])

    def test_diagnose_leaves_net_unchanged(self):
        pd = monk2()
        net = Circuit(17, stage_chain_spec(2, 2, 4, neck=2), seed=2)
        state = net.get_state()
        d = search.diagnose(net, pd, walks=2, walk_len=20)
        self.assertEqual(net.get_state(), state)
        self.assertEqual(d["loss"], search.errors_mask(net, pd).bit_count())


if __name__ == "__main__":
    unittest.main()


class TestStep39(unittest.TestCase):
    """README Step 39: multi-start climbs and the progress trace."""

    def test_multistart_never_worse_and_exact(self):
        import tasks
        tr, _, _ = tasks.teacher_task(32, [16, 8], 500, 10, seed=0)
        pd = PackedData(tr)
        for seed in range(3):
            net = Circuit(32, [('and', 12, False), ('and', 6, False)], seed=seed)
            search.rewrite_search(net, pd, max_steps=40, seed=seed, kick=4)
            cache = search.rewrite_cache(net, pd)
            for k, j in search._neurons(net):
                if k == 'out':
                    continue
                plain = search.best_rewrite(net, pd, k, j, cache)
                multi = search.best_rewrite(net, pd, k, j, cache, multistart=True)
                if plain is None:
                    self.assertIsNone(multi)
                    continue
                self.assertLessEqual(multi[0], plain[0])
                state = net.get_state()
                search._apply_mask(net, k, j, multi[1])
                self.assertEqual(search.errors_mask(net, pd).bit_count(), multi[0])
                self.assertFalse(net.has_contradiction())
                net.set_state(state)

    def test_multistart_at_restarts(self):
        pd = monk2()
        net = Circuit(17, stage_chain_spec(1, 3, 4, neck=4), seed=1)
        p, trace = {}, []
        r = search.rewrite_search(net, pd, max_steps=600, seed=1, kick=4, patience=5,
                                  multistart='restart', profile=p, trace=trace)
        self.assertGreater(p.get('multistart_steps', 0), 0)
        self.assertEqual(search.errors_mask(net, pd).bit_count(), r["best"])
        self.assertEqual(trace[-1][2], r["best"])
        self.assertFalse(net.has_contradiction())

    def test_trace_is_monotone_and_ends_at_best(self):
        pd = monk2()
        net = Circuit(17, stage_chain_spec(1, 3, 4, neck=4), seed=0)
        trace = []
        r = search.rewrite_search(net, pd, max_steps=300, seed=0, kick=4, trace=trace,
                                  multistart=True)
        self.assertTrue(trace)
        losses = [b for _, _, b in trace]
        self.assertEqual(losses, sorted(losses, reverse=True))
        self.assertEqual(len(set(losses)), len(losses))
        self.assertEqual(losses[-1], r["best"])
        self.assertEqual(search.errors_mask(net, pd).bit_count(), r["best"])
