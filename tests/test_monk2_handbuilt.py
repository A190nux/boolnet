import random
import unittest

from bool_net import PackedData, compute_loss
from datasets import load_monks
from monk2_handbuilt import handbuilt_monk2, perturbed, FIRST


class TestHandBuiltMonk2(unittest.TestCase):
    def test_rule_is_exactly_two_first_values(self):
        for data in load_monks(2):
            for x, y in data.items():
                self.assertEqual(y, int(sum(x[i] for i in FIRST) == 2))

    def test_exact_on_train_and_full_domain(self):
        tr, te = load_monks(2)
        net = handbuilt_monk2()
        self.assertEqual(compute_loss(net, tr), 0)
        self.assertEqual(compute_loss(net, te), 0)
        self.assertEqual(len(te), 432)
        self.assertEqual(len(list(net.all_weight_ids())), 486)

    def test_contradiction_free_and_backward_exact(self):
        net = handbuilt_monk2()
        self.assertFalse(any(net.has_contradiction(k, j)
                             for k in range(len(net.layers))
                             for j in range(net.layer_widths[k])))
        pd = PackedData(load_monks(2)[1])
        self.assertEqual(net.backward_packed(pd), net.backward_packed_bruteforce(pd))

    def test_perturbed_flips_distinct_safe_weights(self):
        base = handbuilt_monk2()
        c = perturbed(base, 5, random.Random(0))
        diff = sum(a != b for la, lb in zip(base.layers, c.layers)
                   for ra, rb in zip(la.W, lb.W) for a, b in zip(ra, rb))
        diff += sum(a != b for a, b in zip(base.out_w, c.out_w))
        self.assertEqual(diff, 5)
        self.assertFalse(any(c.has_contradiction(k, j) for k in range(len(c.layers))
                             for j in range(c.layer_widths[k])))


if __name__ == "__main__":
    unittest.main()
