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


if __name__ == '__main__':
    unittest.main()
