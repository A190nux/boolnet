import itertools
import random
import unittest

from bool_net import all_inputs, parity
from circuits import Circuit, stage_chain_spec
from datasets import load_monks

try:
    import pysat  # noqa: F401
    HAVE_PYSAT = True
except ImportError:
    HAVE_PYSAT = False


def exhaustive(n, spec, target):
    """Is some contradiction-free weight setting of `spec` exactly `target`?"""
    wids = list(Circuit(n, spec, seed=0).all_weight_ids())
    for bits in itertools.product([0, 1], repeat=len(wids)):
        c = Circuit(n, spec, seed=0)
        for layer in c.layers:
            for row in layer.W:
                for j in range(len(row)):
                    row[j] = 0
        c.out_w = [0] * len(c.out_w)
        for b, w in zip(bits, wids):
            if b:
                c.flip_weight(w)
        if any(c.has_contradiction(k, j) for k in range(len(c.layers))
               for j in range(c.layer_widths[k])):
            continue
        if all(c(x) == y for x, y in target.items()):
            return True
    return False


@unittest.skipUnless(HAVE_PYSAT, "needs python-sat (in the project's .venv)")
class TestSatRepr(unittest.TestCase):
    def test_agrees_with_exhaustive_search(self):
        from sat_repr import solve
        spec = [('and', 2, False)]
        for t in range(16):
            target = {x: (t >> i) & 1 for i, x in enumerate(all_inputs(2))}
            self.assertEqual(solve(2, spec, target)[0] == 'SAT',
                             exhaustive(2, spec, target))

    def test_parity3_needs_four_terms(self):
        from sat_repr import solve
        target = {x: parity(x) for x in all_inputs(3)}
        self.assertEqual(solve(3, [('and', 3, False)], target)[0], 'UNSAT')
        verdict, net, _ = solve(3, [('and', 4, False)], target)
        self.assertEqual(verdict, 'SAT')
        self.assertTrue(all(net(x) == y for x, y in target.items()))

    def test_symmetry_breaking_and_cegar_change_no_verdict(self):
        from sat_repr import solve
        rng = random.Random(1)
        shapes = [stage_chain_spec(1, 2, 2, neck=2), stage_chain_spec(2, 2, 2, neck=1),
                  [('and', 2, False), ('or', 2, False), ('and', 2, False)]]
        for spec in shapes:
            for _ in range(8):
                target = {x: rng.randint(0, 1) for x in all_inputs(4)}
                a = solve(4, spec, target)[0]
                self.assertEqual(a, solve(4, spec, target, symmetry=False)[0])
                self.assertEqual(a, solve(4, spec, target,
                                          start_rows=list(target)[:4])[0])

    def test_monk2_reduction(self):
        # Flat DNF: MONK-2 has 15 essential terms. A solution is lifted to
        # the 17 inputs and checked on all 432 inside monk2_solve.
        from sat_repr import monk2_solve, monk2_core_rows
        self.assertEqual(monk2_solve([('and', 14, False)])[0], 'UNSAT')
        verdict, net, _ = monk2_solve([('and', 15, False)])
        self.assertEqual(verdict, 'SAT')
        _, test = load_monks(2)
        self.assertTrue(all(net(x) == y for x, y in test.items()))
        self.assertEqual(len(monk2_core_rows(test)), 64)


if __name__ == "__main__":
    unittest.main()
