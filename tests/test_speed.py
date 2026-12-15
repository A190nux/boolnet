"""README Step 37: the faster code paths give exactly the old results."""
import pickle
import random
import unittest

from bool_net import PackedData
from circuits import Circuit, stage_chain_spec
from datasets import load_monks
import search
import tasks


def dense_reqs(layer):
    return [[i for i in range(layer.input_width) if layer.W[i][j]]
            for j in range(layer.output_width)]


def dense_eval(net, k, aug, full):
    layer = net.layers[k]
    out = []
    for j in range(layer.output_width):
        m = full if layer.kind == 'and' else 0
        for i in range(layer.input_width):
            if layer.W[i][j]:
                m = (m & aug[i]) if layer.kind == 'and' else (m | aug[i])
        out.append(m)
    return out


def dense_consumers(net):
    cons = [[[] for _ in range(w)] for w in net.layer_widths]
    for k in range(1, len(net.layers)):
        W = net.layers[k].W
        m = net.n_sig[k]
        for l in net.sources[k]:
            off = net.offsets[k][l]
            for q in range(net.layer_widths[l]):
                ip, ineg = off + q, off + q + m
                for j in range(net.layers[k].output_width):
                    if W[ip][j] or W[ineg][j]:
                        cons[l][q].append((k, j, ip, ineg))
    return cons


class TestSparseWeights(unittest.TestCase):
    def check(self, net):
        for layer in net.layers:
            self.assertEqual(layer.reqs(), dense_reqs(layer))
        self.assertEqual(net._consumers(), dense_consumers(net))

    def test_reqs_follow_every_kind_of_write(self):
        rng = random.Random(0)
        spec = [('and', 8, False), ('or', 6, False, (), False), ('and', 4, True, (0,))]
        net = Circuit(10, spec, seed=1)
        self.check(net)
        wids = list(net.all_weight_ids())
        for _ in range(200):
            net.flip_weight(rng.choice(wids))                  # W[i][j] ^= 1
            self.check(net)
        L = net.layers[1]
        L.W[3] = [1] * L.output_width                          # replace a row
        self.check(net)
        L.W[2][-1] = 1                                         # negative index
        self.check(net)
        L.W[4][0:2] = [1, 1]                                   # slice write
        self.check(net)
        state = net.get_state()
        net.layers[0].W = [[0] * 8 for _ in range(20)]         # reassign W
        self.check(net)
        net.set_state(state)
        self.check(net)
        clone = pickle.loads(pickle.dumps(net))                # pickling
        self.assertEqual(clone.get_state(), net.get_state())
        clone.flip_weight(wids[5])
        self.check(clone)
        self.check(net)

    def test_forward_matches_dense_scan(self):
        pd = PackedData(tasks.random_rows(12, 200, seed=0))
        for seed in range(3):
            net = tasks.sparse_net(12, [8, 8, 4], fanin=3, seed=seed)
            aug, outs = net._forward_cache(pd)
            for k in range(len(net.layers)):
                self.assertEqual(outs[k], dense_eval(net, k, aug[k], pd.full))

    def test_get_state_is_plain_lists(self):
        net = Circuit(6, [('and', 4, False)], seed=0)
        Ws, _ = net.get_state()
        self.assertIs(type(Ws[0][0]), list)


class TestFasterRewrites(unittest.TestCase):
    def setUp(self):
        self.saved = (search.USE_NUMPY, search.NUMPY_MIN_WORDS)

    def tearDown(self):
        search.USE_NUMPY, search.NUMPY_MIN_WORDS = self.saved

    def test_pruned_step_equals_exhaustive_choice(self):
        pd = PackedData(load_monks(2)[0])
        tr, _, _ = tasks.teacher_task(32, [16, 8], 600, 10, seed=1)
        cases = [(17, stage_chain_spec(1, 3, 4, neck=4), pd),
                 (32, [('and', 16, False), ('and', 8, False)], PackedData(tr))]
        for n, spec, data in cases:
            for seed in range(4):
                net = Circuit(n, spec, seed=seed)
                search.rewrite_search(net, data, max_steps=20 * seed, seed=seed, kick=4)
                loss = search.errors_mask(net, data).bit_count()
                cache = search.rewrite_cache(net, data)
                cand = None
                for k, j in search._neurons(net):              # the Step 36 loop
                    res = search.best_rewrite(net, data, k, j, cache)
                    if res is not None and res[0] < loss and (cand is None or res[0] < cand[0]):
                        cand = (res[0], k, j, res[1])
                self.assertEqual(search.best_rewrite_step(net, data, loss, cache), cand)

    def test_numpy_and_python_paths_identical(self):
        if search._np is None:
            self.skipTest("NumPy >= 2 not available")
        tr, _, _ = tasks.teacher_task(32, [16, 8], 500, 10, seed=2)
        pd = PackedData(tr)
        spec = [('and', 12, False), ('or', 6, False), ('and', 4, False)]
        states = []
        for use in (False, True):
            search.USE_NUMPY, search.NUMPY_MIN_WORDS = use, 0
            net = Circuit(32, spec, seed=3)
            r = search.rewrite_search(net, pd, max_steps=120, seed=3, kick=4, patience=20)
            states.append((net.get_state(), r['steps'], r['best']))
        self.assertEqual(states[0], states[1])


if __name__ == "__main__":
    unittest.main()


class TestStep38Options(unittest.TestCase):
    """README Step 38: lazy kicks, row-restricted and batched climbs."""

    def setUp(self):
        self.saved = (search.USE_NUMPY, search.NUMPY_MIN_WORDS)

    def tearDown(self):
        search.USE_NUMPY, search.NUMPY_MIN_WORDS = self.saved

    def test_lazy_kick_flips_n_distinct_safe_weights(self):
        net = Circuit(10, [('and', 6, False), ('and', 3, False)], seed=0)
        wids = list(net.all_weight_ids())
        rng = random.Random(1)
        for _ in range(50):
            before = net.get_state()
            search._kick(net, rng, wids, 5, 'lazy')
            self.assertFalse(net.has_contradiction())
            changed = sum(a != b for La, Lb in zip(before[0], net.get_state()[0])
                          for ra, rb in zip(La, Lb) for a, b in zip(ra, rb))
            changed += sum(a != b for a, b in zip(before[1], net.out_w))
            self.assertEqual(changed, 5)

    def test_lazy_and_shuffle_pick_from_the_same_distribution(self):
        # one flip: both pick a uniformly random safe weight
        net = Circuit(4, [('and', 2, False)], seed=3)
        wids = list(net.all_weight_ids())
        safe = [w for w in wids if net.is_safe_flip(w)]
        state = net.get_state()
        trials = 6000
        for draw in ('shuffle', 'lazy'):
            rng = random.Random(7)
            counts = {w: 0 for w in safe}
            for _ in range(trials):
                net.set_state(state)
                search._kick(net, rng, wids, 1, draw)
                for w in safe:
                    net.flip_weight(w)
                    if net.get_state() == state:
                        counts[w] += 1
                        net.flip_weight(w)
                        break
                    net.flip_weight(w)
            expect = trials / len(safe)
            for w, c in counts.items():
                self.assertLess(abs(c - expect), 5 * expect ** 0.5, (draw, w, c, expect))

    def test_modes_give_the_same_runs(self):
        if search._np is None:
            self.skipTest("NumPy >= 2 not available")
        search.NUMPY_MIN_WORDS = 0
        tr, _ = tasks.multiplexer(3, 1024, 0, seed=0)
        pd = PackedData(tr)
        spec = [('and', 10, False), ('or', 6, False), ('and', 4, False)]
        out = []
        for mode in ('plain', 'rows', 'batch'):
            net = Circuit(11, spec, seed=2)
            r = search.rewrite_search(net, pd, max_steps=150, seed=2, kick=4, patience=20,
                                      mask_mode=mode)
            out.append((net.get_state(), r['steps'], r['best']))
        self.assertEqual(out[0], out[1])
        self.assertEqual(out[0], out[2])

    def test_batched_climbs_equal_single_climbs(self):
        if search._np is None:
            self.skipTest("NumPy >= 2 not available")
        rng = random.Random(0)
        R = 300
        full = (1 << R) - 1
        m = 12
        base = [rng.getrandbits(R) for _ in range(m)]
        lits = base + [~x & full for x in base]
        nw = (R + 63) // 64
        arr = search._np.frombuffer(b''.join(x.to_bytes(nw * 8, 'little') for x in lits),
                                    dtype=search._np.uint64).reshape(len(lits), nw)
        forbid = search._forbid_map(2 * m)
        for is_and in (True, False):
            jobs = []
            for _ in range(20):
                sens = rng.getrandbits(R)
                want = rng.getrandbits(R)
                start = set(rng.sample(range(m), 3))
                jobs.append((sens & want, sens & ~want & full, start))
            batch = search._best_masks_batch(lits, arr, jobs, full, is_and, forbid)
            for (r1, r0, start), got in zip(jobs, batch):
                # _best_mask runs two climbs; check each start separately
                one = search._best_mask(lits, r1, r0, full, is_and, start, forbid, arr)
                empty = search._best_masks_batch(lits, arr, [(r1, r0, set())], full, is_and, forbid)[0]
                self.assertEqual(max(empty, got, key=lambda t: t[1]), one)
