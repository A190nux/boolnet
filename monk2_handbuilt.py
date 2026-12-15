"""
monk2_handbuilt.py — a hand-built wide-neck stage chain that computes MONK-2
exactly (README Step 33), and helpers to test whether training finds it.

MONK-2's rule is "exactly two of the six attributes take their first value".
With f_i the one-hot bit "attribute i is at its first value", group the six
attributes into pairs (a1,a2), (a3,a4), (a5,a6). Each pair is in state Z
(neither first), X (exactly one) or D (both). Exactly two of six means the
pair states are a permutation of (X, X, Z) or (D, Z, Z): six cases.

An AND neuron can't express X (an exclusive or), but an OR of two AND terms
can. So:

  stage 1 (6 AND neurons, raw inputs)   f1¬f2, ¬f1f2, f3¬f4, ¬f3f4, f5¬f6, ¬f5f6
  neck    (3 OR bits)                   X12, X34, X56
  stage 2 (6 AND neurons, neck + raw)   X12 X34 Z56,  X12 Z34 X56,  Z12 X34 X56,
                                        D12 Z34 Z56,  Z12 D34 Z56,  Z12 Z34 D56
  output  OR of the six

where Z12 = ¬f1¬f2 and D12 = f1f2 are raw conjunctions. The shape is
stage_chain_spec(1, 2, 6, neck=3): 486 weights. Everything is set by hand;
nothing is trained.
"""

import random
from circuits import Circuit, stage_chain_spec

N_INPUTS = 17
FIRST = [0, 3, 6, 8, 11, 15]          # one-hot index of each attribute's value 1
SPEC = stage_chain_spec(1, 2, 6, neck=3)


def handbuilt_monk2(seed: int = 0) -> Circuit:
    net = Circuit(N_INPUTS, SPEC, seed=seed)
    for layer in net.layers:                       # clear the random init
        for row in layer.W:
            for j in range(len(row)):
                row[j] = 0
    L0, NECK, L2 = net.layers
    m0 = net.n_sig[0]                              # 17 raw inputs
    pos = lambda a: FIRST[a]                       # f_a       in layer 0
    neg = lambda a: FIRST[a] + m0                  # ¬f_a      in layer 0
    pairs = [(0, 1), (2, 3), (4, 5)]
    for p, (a, b) in enumerate(pairs):             # stage 1: the two halves of each XOR
        L0.W[pos(a)][2 * p] = L0.W[neg(b)][2 * p] = 1
        L0.W[neg(a)][2 * p + 1] = L0.W[pos(b)][2 * p + 1] = 1
        NECK.W[2 * p][p] = NECK.W[2 * p + 1][p] = 1          # X_p = OR of the halves
    m2 = net.n_sig[2]                              # 3 neck bits + 17 raw inputs
    X = lambda p: p                                # neck bit X_p in layer 2
    rpos = lambda a: 3 + FIRST[a]
    rneg = lambda a: 3 + FIRST[a] + m2

    def zero(j, p):                                # pair p: neither at first value
        a, b = pairs[p]
        L2.W[rneg(a)][j] = L2.W[rneg(b)][j] = 1

    def both(j, p):
        a, b = pairs[p]
        L2.W[rpos(a)][j] = L2.W[rpos(b)][j] = 1

    j = 0
    for p, q, z in [(0, 1, 2), (0, 2, 1), (1, 2, 0)]:        # X X Z
        L2.W[X(p)][j] = L2.W[X(q)][j] = 1
        zero(j, z)
        j += 1
    for d in range(3):                                       # D Z Z
        both(j, d)
        for z in range(3):
            if z != d:
                zero(j, z)
        j += 1
    net.out_w = [1] * 6
    return net


def perturbed(net: Circuit, n_flips: int, rng: random.Random) -> Circuit:
    """A copy of `net` with n_flips distinct random safe weight flips."""
    c = Circuit(net.n_inputs, net.spec, seed=0)
    c.set_state(net.get_state())
    flipped = 0
    wids = list(c.all_weight_ids())
    rng.shuffle(wids)
    for w in wids:
        if flipped == n_flips:
            break
        if c.is_safe_flip(w):
            c.flip_weight(w)
            flipped += 1
    return c
