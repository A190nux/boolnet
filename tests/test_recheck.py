"""
Tests for recheck.py (README Step 43): the search variants it switches in,
and the measurements its verdicts rest on.
Run:  python3 -m unittest tests.test_recheck -v
"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import recheck as r
import search
import tasks
from bool_net import PackedData, all_inputs
from circuits import Circuit
from datasets import load_monks


def small_net(seed, widths=(6, 4), n=6):
    """A sparse all-AND net with random labels on all inputs."""
    rng = random.Random(seed)
    net = tasks.sparse_net(n, list(widths), fanin=2, seed=seed, kinds=['and'] * len(widths))
    net.out_w = [int(rng.random() < 0.8) for _ in net.out_w]
    return net, PackedData({x: rng.getrandbits(1) for x in all_inputs(n)})


def climb_case(seed):
    """Random literals, and rows P (few) and N (many) to climb on."""
    rng = random.Random(seed)
    pd = PackedData({x: 0 for x in tasks.random_rows(8, 200, seed=seed)})
    P = rng.getrandbits(200) & rng.getrandbits(200) & rng.getrandbits(200) & pd.full
    N = pd.full & ~P
    lits = list(pd.aug_masks)
    return lits, P, N, pd.full, search._forbid_map(len(lits))


class Variants(unittest.TestCase):
    def library(self):
        return {name: getattr(search, name) for name in r.LIBRARY}

    def test_the_library_is_back_after_an_error(self):
        before = self.library()
        with self.assertRaises(ZeroDivisionError):
            with r.variant('masks', removals=1, gain=2, no_reuse=True):
                changed = self.library()
                self.assertTrue(all(changed[k] is not before[k] for k in before))
                1 / 0
        self.assertEqual(self.library(), before)

    def test_a_hook_set_before_a_variant_survives_it(self):
        hook = lambda *a: None
        search._kick = hook
        try:
            with r.variant('masks'):
                self.assertIs(search._kick, hook)
            self.assertIs(search._kick, hook)
        finally:
            search._kick = r.LIBRARY['_kick']

    def test_masked_climb_without_masks_is_the_librarys(self):
        for seed in range(20):
            case = climb_case(seed)
            self.assertEqual(r.masked_climb(*case, use_w=False),
                             search._weighted_climb(*case, use_w=False))

    def test_masked_climb_returns_its_true_gain_and_no_contradiction(self):
        for seed in range(20):
            lits, P, N, full, forbid = climb_case(seed)
            for kw in ({}, {'start': (0,), 'stages': [(1, 4)]}):
                mask, gain = r.masked_climb(lits, P, N, full, forbid, **kw)
                v = search._mask_value(lits, mask, full, True)
                self.assertEqual(gain, (P & v).bit_count() - (N & v).bit_count())
                self.assertFalse({forbid[i] for i in mask if i in forbid} & set(mask))

    def test_removal_kick_flips_n_weights_and_removes_about_half(self):
        removed = 0
        for seed in range(300):
            net, _ = small_net(seed)
            was = set(r.set_weights(net))
            r.removal_kick(1)(net, random.Random(seed), list(net.all_weight_ids()), 4)
            now = set(r.set_weights(net))
            self.assertEqual(len(was ^ now), 4)
            self.assertFalse(net.has_contradiction())
            removed += len(was - now)
        self.assertAlmostEqual(removed / 1200, 0.5, delta=0.06)

    def test_a_kick_on_a_full_network_ends(self):
        """Where every neuron already reads x or not x for every input, no
        literal can be added. Those flips are skipped, as in search._kick."""
        class Limited(random.Random):
            draws = 0

            def randrange(self, *args):
                self.draws += 1
                if self.draws > 100_000:
                    raise AssertionError("the kick never ends")
                return super().randrange(*args)

        for seed in range(40):
            net = Circuit(4, r.ands([3, 2]))
            for layer in net.layers:
                m = layer.input_width // 2
                layer.W = [[int(i < m)] * layer.output_width for i in range(2 * m)]
            net.out_w = [1, 1]
            full = len(r.set_weights(net))
            self.assertEqual(full, 4 * 3 + 3 * 2 + 2)
            r.removal_kick(1 + seed % 3)(net, Limited(seed), list(net.all_weight_ids()), 4)
            self.assertFalse(net.has_contradiction())
            self.assertLessEqual(len(r.set_weights(net)), full)

    def test_silent_removals_change_no_output(self):
        removals = 0
        for seed in range(100):
            net, pd = small_net(seed)
            was, out = set(r.set_weights(net)), net.forward_packed(pd)
            r.removal_kick(1, pd)(net, random.Random(seed), list(net.all_weight_ids()), 1)
            gone = was - set(r.set_weights(net))
            if gone:
                self.assertEqual(net.forward_packed(pd), out)
            removals += len(gone)
        self.assertGreater(removals, 10)

    def test_least_gain_only_takes_rewrites_that_remove_that_many(self):
        taken = 0
        for seed in range(40):
            net, pd = small_net(seed)
            search.rewrite_search(net, pd, max_steps=seed % 10, seed=seed)
            loss = search.errors_mask(net, pd).bit_count()
            step = lambda: search._step_update(net, pd, loss, search.rewrite_cache(net, pd), None,
                                               'plain')
            plain = step()
            with r.variant(gain=3):
                got = step()
            if plain is not None and plain.new_loss <= loss - 3:
                self.assertEqual((got.edits, got.new_loss), (plain.edits, plain.new_loss))
                taken += 1
            else:
                self.assertIsNone(got)
        self.assertTrue(0 < taken < 40)

    def test_no_reuse_holds_through_a_search(self):
        pd = r.monk(2)[0]
        net, row = r.rewrites(17, [16, 8, 4], pd, 1, steps=300, make=r.NoReuse, density=0.2)
        self.assertLess(row['errors'], 50)
        for layer in net.layers[1:]:
            half = layer.input_width // 2
            readers = [sum(a) + sum(b) for a, b in zip(layer.W[:half], layer.W[half:])]
            self.assertLessEqual(max(readers), 1)
            self.assertGreater(sum(readers), 0)


class Measurements(unittest.TestCase):
    def test_flat_rules_say_what_the_net_says(self):
        for seed in range(60):
            net, pd = small_net(seed, widths=(6, 4) if seed % 3 else (6,))
            self.assertEqual(r.rules_value(r.flat_rules(net), pd), net.forward_packed(pd))

    def test_prune_adds_no_error_and_leaves_no_free_removal(self):
        for seed in range(20):
            net, pd = small_net(seed)
            before, size = search.errors_mask(net, pd).bit_count(), net.complexity()
            r.prune(net, pd)
            after = search.errors_mask(net, pd).bit_count()
            self.assertLessEqual(after, before)
            self.assertLessEqual(net.complexity(), size)
            for w in r.set_weights(net):
                net.flip_weight(w)
                self.assertGreater(search.errors_mask(net, pd).bit_count(), after)
                net.flip_weight(w)

    def test_the_count_of_first_values_is_monk_2s_rule(self):
        for data in load_monks(2):
            for x, y in data.items():
                self.assertEqual(int(r.first_values(x) == 2), y)

    def test_parity_set_by_hand(self):
        for n in (2, 3, 5):
            self.assertTrue(r.a_parity_built(n)[0]["fit"])

    def test_mislabelled_rows(self):
        self.assertEqual([len(r.mislabelled(p)) for p in (1, 2, 3)], [0, 0, 6])

    def test_monk_splits_are_disjoint_and_complete(self):
        tr, te = r.monk_split(3)
        self.assertEqual((len(tr), len(te), len({**tr, **te})), (169, 263, 432))
        odd_tr, odd_te = r.monk_split(3, 'odd')
        self.assertEqual(list(odd_tr), list(tr))
        self.assertTrue(all(y == r.first_values(x) % 2 for x, y in odd_te.items()))

    def test_noisy_split_flips_training_labels_only(self):
        for p, noise in ((1, 0), (2, 5), (3, 5)):
            tr, te = r.h_split(p, noise, 1)
            rule = load_monks(p)[1]
            self.assertEqual((len(tr), len(te)), (r.H_ROWS[p], 432 - r.H_ROWS[p]))
            self.assertEqual({**te, **tr}.keys(), rule.keys())
            self.assertEqual(sum(rule[x] != y for x, y in tr.items()), round(len(tr) * noise / 100))
            self.assertTrue(all(rule[x] == y for x, y in te.items()))

    def test_a_run_looked_at_after_each_mark(self):
        tr, te = r.h_split(3, 5, 2)
        train, test = r.at_marks([8, 4], tr, 4, te)
        self.assertEqual(train, sorted(train))
        net, _ = r.rewrites(17, [8, 4], PackedData(tr), 4, steps=r.MARKS[3])
        self.assertAlmostEqual(train[3], r.pct(net, PackedData(tr)), places=3)
        self.assertAlmostEqual(test[3], r.pct(net, PackedData(te)), places=3)

    def test_either_way_keeps_the_run_with_fewer_errors(self):
        """And its accuracy is that of the kept net, with its answer turned
        round if it was trained on flipped labels."""
        kept = set()
        for seed in range(12):
            rng = random.Random(seed)
            rules = [rng.sample(range(8), 2) for _ in range(4)]
            data = [(x, int(any(x[i] and x[j] for i, j in rules))) for x in all_inputs(8)]
            rng.shuffle(data)
            tr, te = dict(data[:100]), dict(data[100:])
            net, row = r.either_way(8, [6, 3], tr, te, seed, steps=20)
            turned = int(row["kept"] == "flipped")
            wrong = lambda data: sum((net(x) ^ turned) != y for x, y in data.items())
            self.assertEqual(row["errors"], wrong(tr))
            self.assertAlmostEqual(row["test"], 100 * (1 - wrong(te) / len(te)), places=3)
            other, _ = r.rewrites(8, [6, 3], PackedData(tr if turned else r.flipped(tr)), seed,
                                  steps=20)
            loss = sum((other(x) ^ (1 - turned)) != y for x, y in tr.items())
            self.assertTrue(row["errors"] < loss or (row["errors"] == loss and not turned))
            kept.add(row["kept"])
        self.assertEqual(kept, {"as is", "flipped"})

    def test_fisher_against_a_known_table(self):
        self.assertAlmostEqual(r.fisher(1, 10, 11, 14), 0.002759456, places=8)
        self.assertEqual(r.fisher(5, 10, 5, 10), 1.0)

    def test_clear_needs_two_standard_errors(self):
        self.assertEqual([r.clear(d) for d in ([1, 1, 1.1], [-1, -1, -1.1], [1, -1, 0.5], [0, 0])],
                         [1, -1, 0, 0])


if __name__ == "__main__":
    unittest.main()
