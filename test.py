"""
test.py — Twenty-eight investigations, each producing numbers to fold back into the README:

  1. Rerun XOR(n=2) and Parity(n=3) convergence stats with real, reproducible seeds
     (replaces old convergence claims with numbers from THIS run).
  2. Empirically measure how backward() actually scales with depth and width,
     to check the documented complexity claim against reality.
  3. Probe whether layer_widths=[4,4] can represent 4-input parity exactly, or
     whether it needs more restarts / a wider config.
  4. Measure whether Boolean regularization (lam > 0) improves test accuracy.
  5. Compare regularizers: weight count, total influence, ensembles.
  6. A real dataset: MONK's problems vs decision tree / nearest-neighbour baselines.
  7. Neutral moves: isolating why λ > 0 helps the search.
  8. Sparse initialization: are sparse networks easier to search?
  9. Does sparse initialization hurt the toy benchmarks?
 10. MONK's with the configuration chosen on a validation split.
 11. MONK's with the configuration chosen by 5-fold cross-validation.
 12. The one-pass Boolean chain rule vs the exact backward pass, during training.
 13. The exact backward pass by stem analysis: cost vs re-simulation and one-pass.
 14. Tree networks (no hidden fan-out): what the exact-by-construction chain rule costs.
 15. How far reconvergence reaches: stem trace lengths vs structural post-dominators.
 16. Stage chains with raw-input skips, and masked OR layers, vs shared networks and trees.
 17. Neck skips: stage chains whose later stages also read earlier stages' bits.
 18. Wide necks: stage chains whose stages pass on several bits.
 19. A hand-built exact MONK-2 chain: does training find it (representation vs search)?
 20. SAT: which shapes can represent MONK-2 exactly (needs python-sat, in .venv)?
 21. Better search on MONK-2: diagnosis of where train() stops; tabu, annealing, mask rewrites.
 22. Rewrites at scale: cost per step, the backward pass under fan-out, larger tasks.
 23. Speed: sparse weight lists, a faster mask search; identical to Step 36, timed per part.
 24. Lazy kicks, row-restricted and batched climbs: speed, identity, and accuracy effects.
 25. Why rewrites slow down past 128 inputs: learning curves, stall states, cheap fixes.
 26. Rewriting two neurons of a layer together (run_joint_section; not in the default run).
 27. Swap moves in the greedy climb (run_swap_section; not in the default run).
 28. Linked pairs: an idle neuron and one that reads it (run_linked_section; not in the default run).

Fast correctness tests live in tests/ (python3 -m unittest discover -s tests).

Run: python3 test.py
"""

import math
import random
import time

from bool_net import *
from baselines import DecisionTree, MajorityLabel, NearestNeighbour
from datasets import load_monks

# Sections 1-8 were measured with the original dense init. Since Step 20 the
# library default is sparse (density=0.05); DENSE pins those sections to
# what they measured, so rerunning them reproduces the README's numbers.
DENSE = None


# ─────────────────────────────────────────────────────────────────────────────
# 1. Convergence reruns: XOR(2), Parity(3)
# ─────────────────────────────────────────────────────────────────────────────

def convergence_stats(desc, n, fn, widths, n_seeds=30, max_steps=500,
                       n_restarts=10, base_seed=1000):
    """
    Runs train_with_restarts across n_seeds independent seeds and reports how
    many reach zero training loss.

    Uses observed_fraction=1.0 (the full truth table) deliberately: this is a
    question about whether the architecture + training algorithm can find an
    exact fit at all, not about generalization to held-out rows. This matches
    the convention already used for these functions in bool_net.py's __main__.
    """
    train_data, _ = make_dataset(n, fn, observed_fraction=1.0, seed=0)
    successes = 0
    losses = []
    t0 = time.perf_counter()
    for s in range(n_seeds):
        seed = base_seed + s
        net = train_with_restarts(
            n_inputs=n, layer_widths=widths, train_data=train_data,
            max_steps=max_steps, n_restarts=n_restarts, verbose=False, seed=seed,
            density=DENSE,
        )
        loss = compute_loss(net, train_data)
        losses.append(loss)
        if loss == 0:
            successes += 1
    elapsed = time.perf_counter() - t0
    print(f"  {desc:32s} widths={str(widths):10s} "
          f"{successes}/{n_seeds} seeds -> zero loss  "
          f"({elapsed:.2f}s total)")
    if successes < n_seeds:
        print(f"      non-zero losses seen: {[l for l in losses if l > 0]}")
    return successes, n_seeds


def run_convergence_section():
    print("=" * 78)
    print("1. CONVERGENCE RERUNS (XOR n=2, Parity n=3)")
    print("=" * 78)
    convergence_stats("XOR (n=2)", 2, xor2, [4, 4])
    convergence_stats("Parity (n=3)", 3, parity, [4])
    convergence_stats("Parity (n=3)", 3, parity, [6, 4])
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Complexity: measure how backward() actually scales
# ─────────────────────────────────────────────────────────────────────────────

def time_backward(depth, width, n_inputs=4, n_samples=30, seed=1):
    """Average wall-clock time of a single net.backward(x) call."""
    widths = [width] * depth
    net = BooleanNetwork(n_inputs=n_inputs, layer_widths=widths, seed=seed, density=DENSE)
    xs = all_inputs(n_inputs)
    rng = random.Random(seed)
    samples = [rng.choice(xs) for _ in range(n_samples)]
    for x in samples[:3]:          # warm-up, not timed
        net.backward(x)
    t0 = time.perf_counter()
    for x in samples:
        net.backward(x)
    t1 = time.perf_counter()
    return (t1 - t0) / n_samples


def loglog_slope(xs, ys):
    """Least-squares slope of log(y) vs log(x) -> empirical exponent."""
    lx = [math.log(v) for v in xs]
    ly = [math.log(v) for v in ys]
    n = len(xs)
    mx, my = sum(lx) / n, sum(ly) / n
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den


def run_complexity_section():
    print("=" * 78)
    print("2. COMPLEXITY: measured scaling of backward()")
    print("=" * 78)

    widths = [8, 16, 24, 32, 48, 64]
    depth = 3
    wid_times = [time_backward(depth, w) for w in widths]
    print(f"  Width sweep (depth fixed at {depth}):")
    for w, t in zip(widths, wid_times):
        print(f"    width={w:3d}  avg backward() = {t * 1e6:9.1f} us")
    exp_all = loglog_slope(widths, wid_times)
    exp_tail = loglog_slope(widths[2:], wid_times[2:])
    print(f"  measured width exponent (all points):    {exp_all:.2f}")
    print(f"  measured width exponent (largest half):  {exp_tail:.2f}  "
          f"(closer to the asymptotic value)")

    print()
    depths = [4, 8, 12, 16, 20, 24]
    width = 6
    dep_times = [time_backward(d, width) for d in depths]
    print(f"  Depth sweep (width fixed at {width}):")
    for d, t in zip(depths, dep_times):
        print(f"    depth={d:3d}  avg backward() = {t * 1e6:9.1f} us")
    exp_all = loglog_slope(depths, dep_times)
    exp_tail = loglog_slope(depths[2:], dep_times[2:])
    print(f"  measured depth exponent (all points):    {exp_all:.2f}")
    print(f"  measured depth exponent (largest half):  {exp_tail:.2f}  "
          f"(closer to the asymptotic value)")
    print()
    print("  Note: exponents are expected to CLIMB toward their asymptotic value")
    print("  as depth/width grow — sum_{k=1}^{D-1}(D-k) ~ D^2/2 - D/2, so the")
    print("  linear term still matters at small D and pulls the fitted slope down.")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Is [4,4] genuinely too small for exact 4-input parity?
# ─────────────────────────────────────────────────────────────────────────────

def representability_probe(desc, n, fn, widths, n_trials=20, max_steps=500,
                            base_seed=5000):
    """
    Unlike train_with_restarts (which stops at the first success), this runs
    every trial to completion so we get an actual success RATE, not just a
    yes/no. Low-but-nonzero suggests "hard to find, but representable."
    Zero across many independent trials, especially next to configs that
    succeed easily, is evidence (not proof) of a genuine capacity limit.
    """
    train_data, _ = make_dataset(n, fn, observed_fraction=1.0, seed=0)
    rng = random.Random(base_seed)
    successes = 0
    t0 = time.perf_counter()
    for _ in range(n_trials):
        net_seed = rng.randint(0, 2**31 - 1)
        train_seed = rng.randint(0, 2**31 - 1)
        net = BooleanNetwork(n_inputs=n, layer_widths=widths, seed=net_seed, density=DENSE)
        train(net, train_data, max_steps=max_steps, verbose=False, seed=train_seed)
        if compute_loss(net, train_data) == 0:
            successes += 1
    elapsed = time.perf_counter() - t0
    print(f"  {desc:28s} widths={str(widths):10s} "
          f"{successes:2d}/{n_trials} independent restarts -> zero loss  "
          f"({elapsed:.1f}s)")
    return successes, n_trials


def run_representability_section():
    print("=" * 78)
    print("3. Is layer_widths=[4,4] too small for exact 4-input parity?")
    print("=" * 78)
    print("  Step A: per-restart success rate (each trial run to completion,")
    print("  no early stop) -- tells us whether [4,4] can represent the")
    print("  function at all, and how that compares to giving it more width")
    print("  or more depth:")
    configs = [
        ("baseline (in question)", [4, 4]),
        ("wider layer 0",          [6, 4]),
        ("much wider, same depth", [8, 8]),
        ("extra depth, same width",[4, 4, 4]),
    ]
    for desc, widths in configs:
        representability_probe(desc, 4, parity, widths, n_trials=20)

    print()
    print("  Step B: if [4,4] is representationally sufficient, does simply")
    print("  raising train_with_restarts' n_restarts close the gap? Reusing")
    print("  the same convergence_stats() harness from Section 1:")
    convergence_stats("Parity (n=4) [4,4], n_restarts=10 (current default)",
                       4, parity, [4, 4], n_seeds=15, n_restarts=10, base_seed=7000)
    convergence_stats("Parity (n=4) [4,4], n_restarts=20",
                       4, parity, [4, 4], n_seeds=15, n_restarts=20, base_seed=8000)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Does Boolean regularization improve generalization?
# ─────────────────────────────────────────────────────────────────────────────

def run_regularization_section(n_seeds=8, lams=(0.0, 0.1, 0.5)):
    """
    Partial-data generalization with and without the complexity penalty
    (objective = errors + lam × active weights). Each seed is a different
    train/test split AND a different training seed; numbers are averaged.
    Parity is deliberately absent: every Hamming neighbour of a held-out
    parity row has the opposite label, so any simplicity bias predicts it
    wrong — it measures nothing about regularization.
    """
    print("=" * 78)
    print("4. REGULARIZATION: test accuracy vs lam (partial truth tables)")
    print("=" * 78)
    cases = [
        ("Majority n=5, 75%",   5, majority,     [8, 4], 0.75),
        ("Majority n=5, 50%",   5, majority,     [8, 4], 0.50),
        ("AtLeastTwo n=5, 50%", 5, at_least_two, [8, 4], 0.50),
        ("custom n=4, 50%",     4, custom,       [4, 4], 0.50),
        ("custom n=4, 75%",     4, custom,       [4, 4], 0.75),
    ]
    for desc, n, fn, widths, frac in cases:
        print(f"  {desc}  widths={widths}")
        for lam in lams:
            tr_acc = te_acc = size = 0.0
            t0 = time.perf_counter()
            for s in range(n_seeds):
                train_data, test_data = make_dataset(n, fn, observed_fraction=frac,
                                                     seed=100 + s)
                net = train_with_restarts(n, widths, train_data, n_restarts=5,
                                          verbose=False, seed=s, lam=lam, density=DENSE)
                a, b = evaluate(net, train_data, test_data, verbose=False)
                tr_acc += a; te_acc += b; size += net.complexity()
            print(f"    lam={lam:<4}  train {100*tr_acc/n_seeds:5.1f}%   "
                  f"test {100*te_acc/n_seeds:5.1f}%   "
                  f"active weights {size/n_seeds:5.1f}   "
                  f"({time.perf_counter() - t0:.0f}s)")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Regularizer comparison: weights vs influence vs ensemble
# ─────────────────────────────────────────────────────────────────────────────

def at_least_three(x): return int(sum(x) >= 3)

REG_CASES = [
    ("Majority n=5, 75%",    5, majority,       [8, 4], 0.75),
    ("Majority n=5, 50%",    5, majority,       [8, 4], 0.50),
    ("AtLeastTwo n=5, 50%",  5, at_least_two,   [8, 4], 0.50),
    ("AtLeastThree n=6, 50%", 6, at_least_three, [8, 4], 0.50),
    ("custom n=4, 50%",      4, custom,         [4, 4], 0.50),
    ("custom n=4, 75%",      4, custom,         [4, 4], 0.75),
]


def _reg_job(job):
    """One (case, config, seed) run — top-level so multiprocessing can pickle it."""
    case_i, cfg, seed = job
    _, n, fn, widths, frac = REG_CASES[case_i]
    kind, lam, mu = cfg
    train_data, test_data = make_dataset(n, fn, observed_fraction=frac, seed=seed)
    if kind in BASELINES:
        net = BASELINES[kind](train_data)
        tr, te = evaluate(net, train_data, test_data, verbose=False)
        return case_i, cfg, tr, te, None
    if kind == "ensemble":
        net = train_ensemble(n, widths, train_data, n_members=9, seed=seed,
                             lam=lam, mu=mu, density=DENSE)
        infl = None
    else:
        net = train_with_restarts(n, widths, train_data, n_restarts=5,
                                  verbose=False, seed=seed, lam=lam, mu=mu, density=DENSE)
        infl = total_influence(net, influence_rows(n))
    tr, te = evaluate(net, train_data, test_data, verbose=False)
    return case_i, cfg, tr, te, infl


def _parallel_map(fn, jobs, processes=None, label="runs"):
    """Pool map that reports progress on stderr as runs finish (results are
    returned in job order, so output is still deterministic)."""
    import sys
    from multiprocessing import Pool
    out = [None] * len(jobs)
    t0 = time.perf_counter()
    with Pool(processes) as pool:
        for done, (i, r) in enumerate(pool.imap_unordered(_indexed, [(fn, i, j) for i, j in enumerate(jobs)]), 1):
            out[i] = r
            print(f"\r    [{done}/{len(jobs)} {label}, {time.perf_counter() - t0:5.0f}s]",
                  end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return out


def _indexed(arg):
    fn, i, job = arg
    return i, fn(job)


def regularizer_comparison(configs, seeds, processes=None):
    """Mean train/test accuracy (± standard error over seeds) per case and config."""
    jobs = [(c, cfg, s) for c in range(len(REG_CASES)) for cfg in configs for s in seeds]
    results = _parallel_map(_reg_job, jobs, processes)
    table = {}
    for c, cfg, tr, te, infl in results:
        table.setdefault((c, cfg), []).append((tr, te, infl))
    for c, (desc, n, fn, _, _) in enumerate(REG_CASES):
        true_infl = total_influence_of(fn, n)
        print(f"  {desc}   (target influence {true_infl:.2f})")
        for cfg in configs:
            rows = table[(c, cfg)]
            tes = [r[1] for r in rows]
            mean = sum(tes) / len(tes)
            se = (sum((t - mean) ** 2 for t in tes) / (len(tes) - 1)) ** 0.5 / len(tes) ** 0.5
            tr = sum(r[0] for r in rows) / len(rows)
            infls = [r[2] for r in rows if r[2] is not None]
            infl = f"{sum(infls)/len(infls):.2f}" if infls else "  - "
            print(f"    {cfg_name(cfg):22s} train {100*tr:5.1f}%   "
                  f"test {100*mean:5.1f}% ± {100*se:4.1f}   influence {infl}")
    return table


BASELINES = {"const": MajorityLabel, "1nn": NearestNeighbour}


def cfg_name(cfg):
    kind, lam, mu = cfg
    if kind == "const":
        return "baseline: majority label"
    if kind == "1nn":
        return "baseline: nearest nbr"
    parts = [p for p in (f"λ={lam}" if lam else "", f"μ={mu}" if mu else "") if p]
    label = " ".join(parts) or "none"
    return f"ensemble(9) {label}" if kind == "ensemble" else label


def total_influence_of(fn, n):
    """Influence of the true target function (reference point)."""
    rows = all_inputs(n)
    flips = sum(fn(x) != fn(x[:i] + (1 - x[i],) + x[i+1:]) for x in rows for i in range(n))
    return flips / len(rows)


def run_regularizer_section():
    print("=" * 78)
    print("5. REGULARIZERS: weight count vs total influence vs ensemble")
    print("=" * 78)
    configs = [("single", 0.0, 0.0), ("single", 0.1, 0.0),
               ("single", 0.0, 0.25), ("single", 0.0, 0.5), ("single", 0.0, 1.0),
               ("single", 0.0, 2.0), ("single", 0.1, 0.5),
               ("ensemble", 0.1, 0.0)]
    print("  Tuning seeds 100-119:")
    regularizer_comparison(configs, range(100, 120))
    print()
    # Configs chosen from the tuning run (mu values 0.25-1.0 were identical
    # there, so one stands in for all), plus two trivial baselines, on
    # FRESH seeds — these are the numbers to quote.
    confirm = [("const", 0, 0), ("1nn", 0, 0),
               ("single", 0.0, 0.0), ("single", 0.1, 0.0),
               ("single", 0.0, 0.5), ("single", 0.1, 0.5),
               ("ensemble", 0.1, 0.0)]
    print("  Confirmation seeds 200-219 (fresh splits and training seeds):")
    regularizer_comparison(confirm, range(200, 220))
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 6. A real dataset: the MONK's problems
# ─────────────────────────────────────────────────────────────────────────────

MONKS_METHODS = {
    "λ=0":                     {},
    "λ=0.1":                   {"lam": 0.1},
    "λ=1e-9":                  {"lam": 1e-9},
    "λ=0 + neutral removals":  {"neutral": "remove"},
    "λ=0 + any neutral move":  {"neutral": "any"},
    "λ=0.1 + any neutral move": {"lam": 0.1, "neutral": "any"},
    "λ=0, density 0.3":        {"density": 0.3},
    "λ=0, density 0.15":       {"density": 0.15},
    "λ=0, density 0.05":       {"density": 0.05},
    "λ=1e-9, density 0.3":     {"lam": 1e-9, "density": 0.3},
    "λ=1e-9, density 0.15":    {"lam": 1e-9, "density": 0.15},
    "λ=1e-9, density 0.05":    {"lam": 1e-9, "density": 0.05},
}


def _monks_job(job):
    """One (problem, widths, method, seed) BoolNet run on the official split."""
    problem, widths, method, seed = job
    train_data, test_data = load_monks(problem)
    t0 = time.perf_counter()
    kwargs = {"density": DENSE, **MONKS_METHODS[method]}
    net = train_with_restarts(17, widths, train_data, n_restarts=5,
                              verbose=False, seed=seed, **kwargs)
    tr, te = evaluate(net, train_data, test_data, verbose=False)
    return problem, tuple(widths), method, tr, te, net.complexity(), time.perf_counter() - t0


def monks_comparison(widths_list, methods, seeds, processes=None):
    jobs = [(p, w, m, s) for p in (1, 2, 3) for w in widths_list
            for m in methods for s in seeds]
    results = _parallel_map(_monks_job, jobs, processes)
    table = {}
    for p, w, m, tr, te, cx, dt in results:
        table.setdefault((p, w, m), []).append((tr, te, cx, dt))
    for p in (1, 2, 3):
        train_data, test_data = load_monks(p)
        print(f"  MONK-{p}  ({len(train_data)} train / {len(test_data)} test"
              f"{', 5% train label noise' if p == 3 else ''})")
        for name, model in [("majority label", MajorityLabel(train_data)),
                            ("nearest neighbour", NearestNeighbour(train_data)),
                            ("decision tree (ID3)", DecisionTree(train_data))]:
            tr, te = evaluate(model, train_data, test_data, verbose=False)
            print(f"    {name:34s} train {100*tr:5.1f}%   test {100*te:5.1f}%")
        for w in widths_list:
            for m in methods:
                rows = table[(p, tuple(w), m)]
                tes = [r[1] for r in rows]
                mean = sum(tes) / len(tes)
                se = ((sum((t - mean) ** 2 for t in tes) / (len(tes) - 1)) ** 0.5
                      / len(tes) ** 0.5) if len(tes) > 1 else 0.0
                tr = sum(r[0] for r in rows) / len(rows)
                cx = sum(r[2] for r in rows) / len(rows)
                dt = sum(r[3] for r in rows) / len(rows)
                best = max(tes)
                print(f"    BoolNet {str(w):8s} {m:26s} train {100*tr:5.1f}%   "
                      f"test {100*mean:5.1f}% ± {100*se:4.1f} (best {100*best:5.1f})   "
                      f"|W| {cx:5.1f}   {dt:5.1f}s/run")
    return table


def run_monks_section():
    print("=" * 78)
    print("6. MONK'S PROBLEMS (official train/test splits, 17 one-hot inputs)")
    print("=" * 78)
    monks_comparison([[8, 4], [12, 6]], ["λ=0", "λ=0.1"], range(10))
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 7. Why does λ help the search? Neutral moves, isolated
# ─────────────────────────────────────────────────────────────────────────────

def run_neutral_section():
    """
    Step 16 found that λ=1e-9 trains exactly as well as λ=0.1 on MONK's, and
    concluded by elimination that the gain comes from λ>0 turning
    error-neutral, weight-removing flips into accepted moves. This section
    tests that directly: λ=0 plus ONLY those moves ("neutral removals")
    should match λ=1e-9. "any neutral move" (with a tabu list) asks whether
    a freer plateau walk helps more.
    """
    print("=" * 78)
    print("7. NEUTRAL MOVES: isolating why λ > 0 helps the search (MONK's, [8,4])")
    print("=" * 78)
    monks_comparison([[8, 4]], ["λ=0", "λ=1e-9", "λ=0 + neutral removals",
                                "λ=0 + any neutral move", "λ=0.1",
                                "λ=0.1 + any neutral move"], range(10))
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 8. Sparse initialization: are sparse networks easier to search?
# ─────────────────────────────────────────────────────────────────────────────

def run_sparse_init_section():
    """
    Step 17's hypothesis: λ > 0 trains better mainly because it keeps the
    network sparse throughout. If so, λ=0 started from a sparse network
    should close much of the gap to λ=1e-9. The default init uses each
    input signal with probability 2/3.
    """
    print("=" * 78)
    print("8. SPARSE INIT: initial connection density (MONK's, [8,4])")
    print("=" * 78)
    for density in (None, 0.3, 0.15, 0.05):
        sizes = [BooleanNetwork(17, [8, 4], seed=s, density=density).complexity()
                 for s in range(50)]
        print(f"  density {str(density or '2/3 (dense)'):14s} → "
              f"{sum(sizes)/len(sizes):5.1f} active weights at init")
    monks_comparison([[8, 4]], ["λ=0", "λ=0, density 0.3", "λ=0, density 0.15",
                                "λ=0, density 0.05", "λ=1e-9",
                                "λ=1e-9, density 0.3", "λ=1e-9, density 0.15",
                                "λ=1e-9, density 0.05"], range(10))
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 9. Does sparse initialization hurt the toy benchmarks?
# ─────────────────────────────────────────────────────────────────────────────

DENSITIES = (None, 0.3, 0.15, 0.05)

FIT_CASES = [
    ("XOR (n=2)",          2, xor2,     [4, 4]),
    ("Parity (n=3)",       3, parity,   [4]),
    ("Parity (n=3)",       3, parity,   [6, 4]),
    ("Parity (n=4)",       4, parity,   [4, 4]),
    ("Majority (n=3)",     3, majority, [4, 4]),
]


def _fit_job(job):
    """One single train() run (no restarts) on a full truth table."""
    case_i, density, seed = job
    _, n, fn, widths = FIT_CASES[case_i]
    data, _ = make_dataset(n, fn, observed_fraction=1.0, seed=0)
    rng = random.Random(seed)
    net = BooleanNetwork(n, widths, seed=rng.randint(0, 2**31 - 1), density=density)
    t0 = time.perf_counter()
    train(net, data, verbose=False, seed=rng.randint(0, 2**31 - 1))
    return case_i, density, compute_loss(net, data) == 0, time.perf_counter() - t0


def _gen_job(job):
    case_i, density, lam, seed = job
    _, n, fn, widths, frac = REG_CASES[case_i]
    train_data, test_data = make_dataset(n, fn, observed_fraction=frac, seed=seed)
    net = train_with_restarts(n, widths, train_data, n_restarts=5, verbose=False,
                              seed=seed, lam=lam, density=density)
    tr, te = evaluate(net, train_data, test_data, verbose=False)
    return case_i, density, lam, tr, te


def _dname(d):
    return "dense (2/3)" if d is None else f"{d}"


def run_sparse_toy_section(n_fit=40, gen_seeds=range(200, 220)):
    print("=" * 78)
    print("9. SPARSE INIT ON THE TOY BENCHMARKS")
    print("=" * 78)
    print(f"  (a) Fitting: single train() runs reaching zero loss, out of {n_fit}")
    jobs = [(c, d, s) for c in range(len(FIT_CASES)) for d in DENSITIES
            for s in range(n_fit)]
    res = _parallel_map(_fit_job, jobs)
    head = "".join(f"{_dname(d):>16s}" for d in DENSITIES)
    ghead = "".join(f"{_dname(d):>17s}" for d in DENSITIES)
    print(f"    {'':28s}{head}")
    for c, (desc, n, fn, widths) in enumerate(FIT_CASES):
        cells = ""
        for d in DENSITIES:
            r = [x for x in res if x[0] == c and x[1] == d]
            ok = sum(x[2] for x in r)
            t = sum(x[3] for x in r) / len(r)
            cells += f"{ok:>6d}/{len(r):<3d}{t:5.2f}s"
        print(f"    {desc + ' ' + str(widths):28s}{cells}")
    print()
    print("  (b) Generalization: test accuracy, seeds 200-219, n_restarts=5")
    jobs = [(c, d, lam, s) for c in range(len(REG_CASES)) for d in DENSITIES
            for lam in (0.0, 0.1) for s in gen_seeds]
    res = _parallel_map(_gen_job, jobs)
    for lam in (0.0, 0.1):
        print(f"    λ={lam}")
        print(f"    {'':28s}{ghead}")
        for c, (desc, *_rest) in enumerate(REG_CASES):
            cells = ""
            for d in DENSITIES:
                r = [x for x in res if x[0] == c and x[1] == d and x[2] == lam]
                tes = [x[4] for x in r]
                te = sum(tes) / len(tes)
                se = (sum((t - te) ** 2 for t in tes) / (len(tes) - 1)) ** 0.5 / len(tes) ** 0.5
                cells += f"     {100*te:5.1f} ± {100*se:3.1f}"
            print(f"    {desc:28s}{cells}")
    print("    cells: test% ± standard error over seeds (train accuracy was 99.4-100% everywhere)")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 10. MONK's with configuration chosen on a validation split
# ─────────────────────────────────────────────────────────────────────────────

# Ordered cheapest/simplest first: ties in validation accuracy go to the
# earlier entry. All use the current defaults (sparse init, λ=0).
VAL_CONFIGS = {
    "[8,4]":                 ([8, 4], {}),
    "[8,4] stuck50":         ([8, 4], {"max_stuck": 50, "max_steps": 3000}),
    "[15] stuck50":          ([15],   {"max_stuck": 50, "max_steps": 3000}),
    "[20] stuck50":          ([20],   {"max_stuck": 50, "max_steps": 3000}),
    "[15] stuck50 margin":   ([15],   {"max_stuck": 50, "max_steps": 3000, "margin": True}),
    "[20] stuck50 margin":   ([20],   {"max_stuck": 50, "max_steps": 3000, "margin": True}),
}


def _val_split(train_data, seed, frac=0.75):
    rows = list(train_data.items())
    random.Random(1000 + seed).shuffle(rows)
    cut = int(len(rows) * frac)
    return dict(rows[:cut]), dict(rows[cut:])


def _val_job(job):
    """phase 'val': train on the fit part, score on validation.
    phase 'full': train on the whole official training set, score on test."""
    problem, seed, cfg, phase = job
    train_data, test_data = load_monks(problem)
    if phase == "val":
        train_data, test_data = _val_split(train_data, seed)
    widths, kw = VAL_CONFIGS[cfg]
    t0 = time.perf_counter()
    net = train_with_restarts(17, widths, train_data, n_restarts=3,
                              verbose=False, seed=seed, **kw)
    tr, te = evaluate(net, train_data, test_data, verbose=False)
    return problem, seed, cfg, phase, tr, te, time.perf_counter() - t0


def _mean_se(xs):
    m = sum(xs) / len(xs)
    se = ((sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 / len(xs) ** 0.5
          if len(xs) > 1 else 0.0)
    return m, se


def run_validation_section(seeds=range(10)):
    print("=" * 78)
    print("10. MONK'S WITH CONFIGURATION CHOSEN ON A VALIDATION SPLIT")
    print("=" * 78)
    cfgs = list(VAL_CONFIGS)
    jobs = [(p, s, c, ph) for p in (1, 2, 3) for s in seeds for c in cfgs
            for ph in ("val", "full")]
    res = _parallel_map(_val_job, jobs)
    by = {(p, s, c, ph): (tr, te, dt) for p, s, c, ph, tr, te, dt in res}
    for p in (1, 2, 3):
        train_data, test_data = load_monks(p)
        tree = evaluate(DecisionTree(train_data), train_data, test_data, verbose=False)[1]
        nn = evaluate(NearestNeighbour(train_data), train_data, test_data, verbose=False)[1]
        chosen, tests = [], []
        for s in seeds:
            best = max(cfgs, key=lambda c: (by[(p, s, c, "val")][1], -cfgs.index(c)))
            chosen.append(best)
            tests.append(by[(p, s, best, "full")][1])
        m, se = _mean_se(tests)
        print(f"  MONK-{p}: decision tree {100*tree:.1f}%, nearest neighbour {100*nn:.1f}%")
        print(f"    BoolNet, config chosen on validation:  test {100*m:5.1f}% ± {100*se:.1f}"
              f"   (per seed: {', '.join(f'{100*t:.0f}' for t in tests)})")
        counts = {c: chosen.count(c) for c in cfgs if chosen.count(c)}
        print(f"    chosen: {counts}")
        print(f"    for reference only (NOT used for selection) — each config fixed:")
        for c in cfgs:
            vals = [by[(p, s, c, "val")][1] for s in seeds]
            tes = [by[(p, s, c, "full")][1] for s in seeds]
            trs = [by[(p, s, c, "full")][0] for s in seeds]
            dts = [by[(p, s, c, "full")][2] for s in seeds]
            vm, _ = _mean_se(vals)
            tm, tse = _mean_se(tes)
            print(f"      {c:22s} val {100*vm:5.1f}%   train {100*sum(trs)/len(trs):5.1f}%   "
                  f"test {100*tm:5.1f}% ± {100*tse:.1f}   {sum(dts)/len(dts):6.1f}s/run")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 11. MONK's with configuration chosen by 5-fold cross-validation
# ─────────────────────────────────────────────────────────────────────────────

CV_CONFIGS = ["[8,4]", "[8,4] stuck50", "[15] stuck50", "[20] stuck50"]   # cheapest first


def _cv_folds(train_data, seed, k=5):
    rows = list(train_data.items())
    random.Random(2000 + seed).shuffle(rows)
    return [dict(rows[i::k]) for i in range(k)]


def _cv_job(job):
    """fold f in 0..k-1: train on the other folds, score on fold f.
    fold None: train on the full official training set, score on test."""
    problem, seed, cfg, fold = job
    train_data, test_data = load_monks(problem)
    if fold is not None:
        folds = _cv_folds(train_data, seed)
        test_data = folds[fold]
        train_data = {x: y for i, f in enumerate(folds) if i != fold for x, y in f.items()}
    widths, kw = VAL_CONFIGS[cfg]
    net = train_with_restarts(17, widths, train_data, n_restarts=3,
                              verbose=False, seed=seed * 10 + (fold if fold is not None else 9),
                              **kw)
    tr, te = evaluate(net, train_data, test_data, verbose=False)
    return problem, seed, cfg, fold, te


def run_cv_section(seeds=range(10), k=5):
    print("=" * 78)
    print("11. MONK'S WITH CONFIGURATION CHOSEN BY 5-FOLD CROSS-VALIDATION")
    print("=" * 78)
    jobs = [(p, s, c, f) for p in (1, 2, 3) for s in seeds for c in CV_CONFIGS
            for f in list(range(k)) + [None]]
    res = _parallel_map(_cv_job, jobs)
    acc = {(p, s, c, f): te for p, s, c, f, te in res}
    for p in (1, 2, 3):
        train_data, test_data = load_monks(p)
        tree = evaluate(DecisionTree(train_data), train_data, test_data, verbose=False)[1]
        cv = {(s, c): sum(acc[(p, s, c, f)] for f in range(k)) / k
              for s in seeds for c in CV_CONFIGS}
        chosen, tests = [], []
        for s in seeds:
            best = max(CV_CONFIGS, key=lambda c: (cv[(s, c)], -CV_CONFIGS.index(c)))
            chosen.append(best)
            tests.append(acc[(p, s, best, None)])
        m, se = _mean_se(tests)
        print(f"  MONK-{p}: decision tree {100*tree:.1f}%")
        print(f"    BoolNet, config chosen by 5-fold CV:  test {100*m:5.1f}% ± {100*se:.1f}"
              f"   (per seed: {', '.join(f'{100*t:.0f}' for t in tests)})")
        print(f"    chosen: { {c: chosen.count(c) for c in CV_CONFIGS if chosen.count(c)} }")
        print(f"    does CV rank configs like test does? (reference only, not used for selection)")
        for c in CV_CONFIGS:
            cvm, cvse = _mean_se([cv[(s, c)] for s in seeds])
            tm, tse = _mean_se([acc[(p, s, c, None)] for s in seeds])
            print(f"      {c:16s} CV {100*cvm:5.1f}% ± {100*cvse:.1f}   test {100*tm:5.1f}% ± {100*tse:.1f}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 12. The one-pass Boolean chain rule vs the exact backward pass, in training
# ─────────────────────────────────────────────────────────────────────────────

from bool_net import _score_single_flip

# (name, n_inputs, train/test loader, widths, train() kwargs)
def _toy(fn, n, frac):
    return lambda: make_dataset(n, fn, frac) if frac < 1 else (
        {x: fn(x) for x in all_inputs(n)}, {})

CHAIN_CASES = [
    ("Parity n=3 [6,4]",      3, _toy(parity, 3, 1.0),        [6, 4],    {}),
    ("Parity n=4 [4,4]",      4, _toy(parity, 4, 1.0),        [4, 4],    {}),
    ("Majority n=5 50% [8,4]", 5, _toy(majority, 5, 0.5),     [8, 4],    {}),
    ("MONK-1 [8,4] stuck50",  17, lambda: load_monks(1),      [8, 4],    {"max_stuck": 50}),
    ("MONK-2 [8,4] stuck50",  17, lambda: load_monks(2),      [8, 4],    {"max_stuck": 50}),
    ("MONK-3 [8,4] stuck50",  17, lambda: load_monks(3),      [8, 4],    {"max_stuck": 50}),
    ("Parity n=4 [4,4,4]",    4, _toy(parity, 4, 1.0),        [4, 4, 4], {}),
    ("MONK-2 [8,4,4] stuck50", 17, lambda: load_monks(2),     [8, 4, 4], {"max_stuck": 50}),
]

CHAIN_COUNTERS = [
    "steps",                  # training steps that ran the backward pass
    "sig_rows",               # (hidden signal, error row) pairs examined
    "reach1", "reach2",       # ... whose flip changes ≥1 / ≥2 next-layer neurons
    "sreach2",                # ... ≥2 neurons that are themselves sensitive
    "sens1",                  # ... whose exact sensitivity is 1
    "x_fp", "x_fn",           # XOR chain rule: sensitivity wrong (says 1 / says 0)
    "o_fp", "o_fn",           # OR  chain rule: same
    "x_bad_clean",            # XOR wrong on a row with no ≥2-reach anywhere (must be 0)
    "sig_steps", "sig_flagged",   # (step, hidden signal): any error row with reach≥2?
    "w_bits",                 # (weight, error row) pairs with exact derivative 1
    "wx_fp", "wx_fn", "wo_fp", "wo_fn",   # weight-derivative bits wrong
    "x_set_diff", "o_set_diff",   # steps where the candidate SET differs
    "x_pick_diff", "o_pick_diff", # steps where the flip train() would pick differs
    "x_miss", "o_miss",       # ... because the rule found no improving flip at all
    "x_worse", "o_worse",     # ... and picked a strictly lower-scoring flip
    "cand_exact", "cand_x", "cand_o",   # candidates scored (cost of the step)
]


def _pick(net, masks, objective, current):
    """The flip step 1 of train() would make given these derivative masks
    (same ordering and tie-breaks; candidates scored exactly)."""
    votes = {wid: m.bit_count() for wid, m in
             sorted(masks.items(), key=lambda kv: (kv[1] & -kv[1]))}
    cands = sorted((w for w in votes if net.is_safe_flip(w)),
                   key=votes.get, reverse=True)
    best, best_score = None, 0
    for w in cands:
        sc = _score_single_flip(net, objective, w, current)
        if sc > best_score:
            best, best_score = w, sc
    return best, best_score, len(cands)


def _shadow(net, packed, stats):
    """Wrap net.backward_packed so every training-step call (on the training
    data) also runs the one-pass chain rule and records how it compares.
    The exact result is what training uses, so the trajectory is unchanged."""
    exact_fn = net.backward_packed
    objective = Objective(packed)

    def wrapped(pd, rows=None):
        exact = exact_fn(pd, rows)
        if pd is not packed or rows is None:   # pair pre-filter: pass through
            return exact
        tx, to = [], []
        one_x = net.backward_packed_onepass(pd, rows, "xor", tx)
        one_o = net.backward_packed_onepass(pd, rows, "or", to)
        sens = net.hidden_sensitivity_exact(pd)
        st = stats
        st["steps"] += 1
        dirty = 0
        for t in tx:
            for r2 in t["reach2"]:
                dirty |= r2
        for t, t_or in zip(tx, to):
            for p, sx in enumerate(t["sens"]):
                e = sens[t["layer"]][p] & rows
                sx &= rows
                so = t_or["sens"][p] & rows
                st["sig_rows"] += rows.bit_count()
                st["sig_steps"] += 1
                st["sig_flagged"] += bool(t["reach2"][p] & rows)
                st["reach1"] += (t["reach1"][p] & rows).bit_count()
                st["reach2"] += (t["reach2"][p] & rows).bit_count()
                st["sreach2"] += (t["sreach2"][p] & rows).bit_count()
                st["sens1"] += e.bit_count()
                st["x_fp"] += (sx & ~e).bit_count()
                st["x_fn"] += (e & ~sx).bit_count()
                st["o_fp"] += (so & ~e).bit_count()
                st["o_fn"] += (e & ~so).bit_count()
                st["x_bad_clean"] += ((sx ^ e) & ~dirty).bit_count()
        for wid in net.all_weight_ids():
            e = exact.get(wid, 0)
            x = one_x.get(wid, 0)
            o = one_o.get(wid, 0)
            st["w_bits"] += e.bit_count()
            st["wx_fp"] += (x & ~e).bit_count()
            st["wx_fn"] += (e & ~x).bit_count()
            st["wo_fp"] += (o & ~e).bit_count()
            st["wo_fn"] += (e & ~o).bit_count()
        current = objective(net)
        pe, se, ne = _pick(net, exact, objective, current)
        st["cand_exact"] += ne
        for tag, one in (("x", one_x), ("o", one_o)):
            st[f"{tag}_set_diff"] += set(one) != set(exact)
            p1, s1, n1 = _pick(net, one, objective, current)
            st[f"cand_{tag}"] += n1
            if p1 != pe:
                st[f"{tag}_pick_diff"] += 1
                st[f"{tag}_miss"] += p1 is None and pe is not None
                st[f"{tag}_worse"] += s1 < se
        return exact

    net.backward_packed = wrapped


def _chain_shadow_job(job):
    case_i, seed = job
    name, n, load, widths, kw = CHAIN_CASES[case_i]
    train_data, _ = load()
    packed = PackedData(train_data)
    stats = dict.fromkeys(CHAIN_COUNTERS, 0)
    net = BooleanNetwork(n, widths, seed=seed)
    _shadow(net, packed, stats)
    train(net, packed, verbose=False, seed=seed, **kw)
    return case_i, stats


def _chain_drive_job(job):
    """Train with the derivative masks from `rule` ('exact', 'xor', 'or') —
    every backward call, including the pair pre-filter's. Candidates are
    still scored exactly, so a wrong derivative can only waste a check or
    miss a candidate, never cause a bad update."""
    case_i, seed, rule = job
    name, n, load, widths, kw = CHAIN_CASES[case_i]
    train_data, test_data = load()
    packed = PackedData(train_data)
    net = BooleanNetwork(n, widths, seed=seed)
    if rule != "exact":
        net.backward_packed = (lambda pd, rows=None:
                               net.backward_packed_onepass(pd, rows, rule))
    t0 = time.perf_counter()
    train(net, packed, verbose=False, seed=seed, **kw)
    dt = time.perf_counter() - t0
    tr = 1 - compute_loss(net, packed) / len(packed)
    te = (1 - compute_loss(net, test_data) / len(test_data)) if test_data else None
    return case_i, seed, rule, tr, te, dt, repr(net.get_state())


def _pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   —  "


def run_chain_rule_section(seeds=range(20)):
    print("=" * 78)
    print("12. THE ONE-PASS BOOLEAN CHAIN RULE vs THE EXACT BACKWARD PASS")
    print("=" * 78)
    jobs = [(c, s) for c in range(len(CHAIN_CASES)) for s in seeds]
    res = _parallel_map(_chain_shadow_job, jobs, label="shadowed runs")
    agg = [dict.fromkeys(CHAIN_COUNTERS, 0) for _ in CHAIN_CASES]
    for c, st in res:
        for k, v in st.items():
            agg[c][k] += v
    print("  A. Shadowing: training follows the exact backward pass; at every step")
    print("     the chain rule is run on the same error rows and compared.")
    print("     Hidden-signal sensitivities, per (signal, error row):")
    print(f"    {'case':24s} {'steps':>6s} {'reach≥1':>8s} {'reach≥2':>8s} {'sens≥2':>7s}"
          f" {'XOR wrong':>10s} {'(fp/fn)':>13s} {'OR wrong':>9s} {'(fp/fn)':>13s} {'resim':>6s}")
    tot = dict.fromkeys(CHAIN_COUNTERS, 0)
    for c, (name, *_ ) in enumerate(CHAIN_CASES):
        a = agg[c]
        for k in tot:
            tot[k] += a[k]
        assert a["x_bad_clean"] == 0, "chain rule wrong on a row with no fan-out"
    for name, a in [(n_, agg[c]) for c, (n_, *_ ) in enumerate(CHAIN_CASES)] + [("all cases pooled", tot)]:
        r1 = a["reach1"]
        print(f"    {name:24s} {a['steps']:6d} {_pct(r1, a['sig_rows']):>8s}"
              f" {_pct(a['reach2'], r1):>8s} {_pct(a['sreach2'], r1):>7s}"
              f" {_pct(a['x_fp'] + a['x_fn'], r1):>10s}"
              f"  ({a['x_fp']:5d}/{a['x_fn']:5d}) {_pct(a['o_fp'] + a['o_fn'], r1):>9s}"
              f"  ({a['o_fp']:5d}/{a['o_fn']:5d}) {_pct(a['sig_flagged'], a['sig_steps']):>6s}")
    print("     reach≥1 = flip of the hidden signal changes ≥1 neuron of the next layer")
    print("     (% of all pairs; only these can have a nonzero derivative). Every other")
    print("     column is a % of the reach≥1 pairs: reach≥2 = it changes ≥2 neurons at")
    print("     once (fan-out that reconverges at the output); sens≥2 = ≥2 of them are")
    print("     sensitive; wrong = chain rule ≠ exact. Rows with no reach≥2 anywhere:")
    print(f"     chain rule wrong on {tot['x_bad_clean']} of them (theory: always exact).")
    print("     resim = % of (step, hidden signal) with ≥1 error row where reach≥2: the")
    print("     signals a bit-packed exact hybrid would still have to re-simulate.")
    print()
    print("     Weight derivatives and the step's decision:")
    print(f"    {'case':24s} {'∂ bits':>8s} {'XOR ∂ wrong':>12s} {'OR ∂ wrong':>11s}"
          f" {'XOR pick≠':>10s} {'(miss/worse)':>12s} {'OR pick≠':>9s} {'(miss/worse)':>12s}"
          f" {'scored ex/XOR/OR':>18s}")
    for name, a in [(n_, agg[c]) for c, (n_, *_ ) in enumerate(CHAIN_CASES)] + [("all cases pooled", tot)]:
        wb = a["w_bits"]
        print(f"    {name:24s} {wb:8d} {_pct(a['wx_fp'] + a['wx_fn'], wb):>12s}"
              f" {_pct(a['wo_fp'] + a['wo_fn'], wb):>11s}"
              f" {_pct(a['x_pick_diff'], a['steps']):>10s} ({a['x_miss']:3d}/{a['x_worse']:3d})"
              f"  {_pct(a['o_pick_diff'], a['steps']):>9s} ({a['o_miss']:3d}/{a['o_worse']:3d})"
              f"  {a['cand_exact']:6d}/{a['cand_x']:5d}/{a['cand_o']:5d}")
    print("     ∂ wrong = weight-derivative bits that differ, as % of exact 1-bits;")
    print("     pick≠ = steps where train() would flip a different weight (miss: the")
    print("     rule found no improving flip while exact did; worse: it picked a")
    print("     strictly lower-scoring one); scored = candidates evaluated in total.")
    print()

    print("  B. Driving: train with each rule's derivatives (exact scoring unchanged).")
    jobs = [(c, s, r) for c in range(len(CHAIN_CASES)) for s in seeds
            for r in ("exact", "xor", "or")]
    res = _parallel_map(_chain_drive_job, jobs, label="driven runs")
    by = {}
    for c, s, r, tr, te, dt, w in res:
        by.setdefault((c, r), []).append((s, tr, te, dt, w))
    print(f"    {'case':24s} {'rule':6s} {'fit (train=100%)':>16s} {'train':>7s}"
          f" {'test':>14s} {'s/run':>7s} {'same final net as exact':>24s}")
    for c, (name, *_ ) in enumerate(CHAIN_CASES):
        ex = {s: w for s, *_, w in by[(c, "exact")]}
        for r in ("exact", "xor", "or"):
            rows = by[(c, r)]
            fit = sum(tr == 1 for _, tr, *_ in rows)
            trm = sum(tr for _, tr, *_ in rows) / len(rows)
            tes = [te for _, _, te, *_ in rows if te is not None]
            if tes:
                m, se = _mean_se(tes)
                test = f"{100*m:5.1f}% ± {100*se:3.1f}"
            else:
                test = "—"
            dt = sum(d for *_, d, _ in rows) / len(rows)
            same = sum(w == ex[s] for s, *_, w in rows)
            print(f"    {name if r == 'exact' else '':24s} {r:6s} {fit:7d}/{len(rows):<8d}"
                  f" {100*trm:6.1f}% {test:>14s} {dt:7.2f} {same:15d}/{len(rows)}")
    print()

    print("  C. Cost of one backward call (all 2^6 rows, width 8, density 0.15; per")
    print("     depth, the first seed whose output and hidden sensitivities aren't")
    print("     constant — random deep AND nets usually output a constant):")
    pd = PackedData({x: parity(x) for x in all_inputs(6)})
    print(f"    {'depth':>5s} {'seed':>5s} {'exact (ms)':>11s} {'one-pass (ms)':>14s} {'ratio':>6s}")
    for depth in (2, 3, 4, 6, 8):
        for seed in range(1000):
            net = BooleanNetwork(6, [8] * depth, seed=seed, density=0.15)
            out = net.forward_packed(pd)
            if out in (0, pd.full):
                continue
            if any(m for row in net.hidden_sensitivity_exact(pd) for m in row):
                break
        reps = 50
        t0 = time.perf_counter()
        for _ in range(reps):
            net.backward_packed_resim(pd)
        te_ = (time.perf_counter() - t0) / reps
        t0 = time.perf_counter()
        for _ in range(reps):
            net.backward_packed_onepass(pd)
        to_ = (time.perf_counter() - t0) / reps
        print(f"    {depth:5d} {seed:5d} {1000*te_:11.2f} {1000*to_:14.2f} {te_/to_:5.1f}×")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 13. Exact backward by stem analysis: cost vs re-simulation and one-pass
# ─────────────────────────────────────────────────────────────────────────────

def run_stem_analysis_section(reps=5):
    print("=" * 78)
    print("13. EXACT BACKWARD BY STEM ANALYSIS (backward_packed) — COST")
    print("=" * 78)
    print("  ms per call, all 2^8 rows, density 0.1; per shape, the first seed whose")
    print("  output and hidden sensitivities aren't constant. Results are checked")
    print("  identical to the re-simulating reference on every shape.")
    pd = PackedData({x: parity(x) for x in all_inputs(8)})
    print(f"    {'width':>5s} {'depth':>5s} {'resim':>7s} {'stem':>7s} {'one-pass':>9s}"
          f" {'resim/stem':>11s} {'stems/signals':>14s}")
    for width in (8, 16, 32):
        for depth in (2, 4, 6, 8):
            for seed in range(1000):
                net = BooleanNetwork(8, [width] * depth, seed=seed, density=0.1)
                if net.forward_packed(pd) in (0, pd.full):
                    continue
                if any(m for row in net.hidden_sensitivity_exact(pd) for m in row):
                    break
            st = {}
            assert net.backward_packed(pd, stats=st) == net.backward_packed_resim(pd)
            ts = []
            for fn in (net.backward_packed_resim, net.backward_packed,
                       net.backward_packed_onepass):
                t0 = time.perf_counter()
                for _ in range(reps):
                    fn(pd)
                ts.append(1000 * (time.perf_counter() - t0) / reps)
            print(f"    {width:5d} {depth:5d} {ts[0]:7.2f} {ts[1]:7.2f} {ts[2]:9.2f}"
                  f" {ts[0] / ts[1]:10.1f}× {st.get('stems', 0):6d}/{st['signals']:<6d}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 14. Tree networks: no hidden fan-out, so the chain rule is exact for free
# ─────────────────────────────────────────────────────────────────────────────

TREE_VARIANTS = ["shared", "tree", "tree wide"]


def _tree_widths(widths, variant):
    if variant == "tree wide":
        return [2 * w for w in widths[:-1]] + [widths[-1]]
    return list(widths)


def _tree_job(job):
    """One train() run on a Step 26 case. 'shared' is the ordinary network
    (exact backward by stem analysis); tree variants use the one-pass chain
    rule, which is exact on them by construction."""
    case_i, seed, variant = job
    name, n, load, widths, kw = CHAIN_CASES[case_i]
    train_data, test_data = load()
    packed = PackedData(train_data)
    tree = variant != "shared"
    net = BooleanNetwork(n, _tree_widths(widths, variant), seed=seed, tree=tree)
    fn = net.backward_packed_onepass if tree else net.backward_packed
    timing = [0.0, 0]

    def timed(pd, rows=None):
        t0 = time.perf_counter()
        r = fn(pd, rows)
        timing[0] += time.perf_counter() - t0
        timing[1] += 1
        return r

    net.backward_packed = timed
    n_weights = len(list(net.all_weight_ids()))
    t0 = time.perf_counter()
    train(net, packed, verbose=False, seed=seed, **kw)
    dt = time.perf_counter() - t0
    tr = 1 - compute_loss(net, packed) / len(packed)
    te = (1 - compute_loss(net, test_data) / len(test_data)) if test_data else None
    ms = 1000 * timing[0] / max(timing[1], 1)
    return case_i, seed, variant, tr, te, dt, ms, n_weights, net.complexity()


def run_tree_section(seeds=range(20)):
    print("=" * 78)
    print("14. TREE NETWORKS (no hidden fan-out) vs ORDINARY ('shared') NETWORKS")
    print("=" * 78)
    print("  Step 26's cases and seeds, one train() run each. shared = ordinary")
    print("  network, exact backward by stem analysis; tree = same widths, each")
    print("  hidden neuron read by exactly one neuron of the next layer, one-pass")
    print("  chain-rule backward (exact by construction); tree wide = tree with")
    print("  hidden widths doubled. Δ test = paired difference vs shared, same seed.")
    jobs = [(c, s, v) for c in range(len(CHAIN_CASES)) for s in seeds
            for v in TREE_VARIANTS]
    res = _parallel_map(_tree_job, jobs, label="runs")
    by = {}
    for c, s, v, tr, te, dt, ms, nw, cx in res:
        by[(c, s, v)] = (tr, te, dt, ms, nw, cx)
    print(f"    {'case':24s} {'variant':10s} {'widths':10s} {'#W':>5s} {'fit':>6s} {'train':>7s}"
          f" {'test':>14s} {'Δ test':>13s} {'|W|':>5s} {'bwd ms':>7s} {'s/run':>6s}")
    for c, (name, n, load, widths, kw) in enumerate(CHAIN_CASES):
        for v in TREE_VARIANTS:
            rows = [by[(c, s, v)] for s in seeds]
            fit = sum(r[0] == 1 for r in rows)
            trm = sum(r[0] for r in rows) / len(rows)
            if rows[0][1] is not None:
                m, se = _mean_se([r[1] for r in rows])
                test = f"{100*m:5.1f}% ± {100*se:3.1f}"
                if v == "shared":
                    delta = ""
                else:
                    dm, dse = _mean_se([by[(c, s, v)][1] - by[(c, s, "shared")][1]
                                        for s in seeds])
                    delta = f"{100*dm:+5.1f} ± {100*dse:3.1f}"
            else:
                test, delta = "—", ""
            w = str(_tree_widths(widths, v)).replace(" ", "")
            print(f"    {name if v == 'shared' else '':24s} {v:10s} {w:10s} {rows[0][4]:5d}"
                  f" {fit:3d}/{len(rows):<2d} {100*trm:6.1f}% {test:>14s} {delta:>13s}"
                  f" {sum(r[5] for r in rows)/len(rows):5.1f}"
                  f" {sum(r[3] for r in rows)/len(rows):7.3f} {sum(r[2] for r in rows)/len(rows):6.2f}")
    print("     #W = learnable weights; fit = runs reaching 100% train; |W| = final")
    print("     active weights; bwd ms = mean time of one training-step backward call.")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 15. How far does reconvergence reach? Stem trace lengths vs dominators
# ─────────────────────────────────────────────────────────────────────────────

# Step 26's cases, plus deeper networks (depth 2-3 allows distances 2-3 only).
TRACE_CASES = CHAIN_CASES + [
    ("Parity n=4 [8,8,4,4]",   4, _toy(parity, 4, 1.0),   [8, 8, 4, 4], {}),
    ("MONK-1 [8,8,4,4] stuck50", 17, lambda: load_monks(1), [8, 8, 4, 4], {"max_stuck": 50}),
    ("MONK-2 [8,8,4,4] stuck50", 17, lambda: load_monks(2), [8, 8, 4, 4], {"max_stuck": 50}),
]
TRACE_SNAPSHOTS = ["init", "training", "trained"]


def _trace_counters():
    return {"signals": 0, "stems": 0, "rows": 0, "out": 0, "early": 0,
            "dom_out": 0, "region": 0, "dist": {}, "dom_dist": {}, "by": {},
            "set": 0, "tables": 0, "table_maxd": 0}


def _absorb(net, st, c):
    """Fold one backward call's stem log into counters c."""
    c["signals"] += st.get("signals", 0)
    c["stems"] += st.get("stems", 0)
    c["tables"] += st.get("set_traces", 0)
    for _, _, log in st.get("set_log", ()):
        c["table_maxd"] = max([c["table_maxd"]] + [d for d, _ in log])
    for s, p, log in st["log"]:
        dd, region = net.post_dominator(s, p)
        c["dom_dist"][dd] = c["dom_dist"].get(dd, 0) + 1
        c["dom_out"] += dd == len(net.layers) - s
        c["region"] += region
        for (d, how), n in log.items():
            c["rows"] += n
            c["dist"][d] = c["dist"].get(d, 0) + n
            c["out"] += n * (how == "out")
            c["set"] += n * (how == "set")
            c["early"] += n * (d < dd)
            key = (s, d, how == "out")
            c["by"][key] = c["by"].get(key, 0) + n


def _trace_job(job):
    case_i, seed = job
    name, n, load, widths, kw = TRACE_CASES[case_i]
    train_data, _ = load()
    packed = PackedData(train_data)
    net = BooleanNetwork(n, widths, seed=seed)
    res = {v: _trace_counters() for v in TRACE_SNAPSHOTS}
    st = {"log": []}
    net.backward_packed(packed, stats=st)
    _absorb(net, st, res["init"])
    exact_fn = net.backward_packed

    def logged(pd, rows=None):
        if pd is not packed or rows is None:
            return exact_fn(pd, rows)
        st = {"log": []}
        r = exact_fn(pd, rows, stats=st)
        _absorb(net, st, res["training"])
        return r

    net.backward_packed = logged
    train(net, packed, verbose=False, seed=seed, **kw)
    st = {"log": []}
    exact_fn(packed, stats=st)
    _absorb(net, st, res["trained"])
    return case_i, res


def run_trace_length_section(seeds=range(20)):
    print("=" * 78)
    print("15. HOW FAR DOES RECONVERGENCE REACH? STEM TRACES vs POST-DOMINATORS")
    print("=" * 78)
    print("  A stem is a hidden signal whose flip changes ≥2 live neurons of the next")
    print("  layer on some row. Its trace runs until the change narrows to ≤1 neuron")
    print("  or reaches the output OR. Distance d = layers from the stem to that point")
    print("  (2 is the minimum; the output OR counts as layer depth). init = all")
    print("  training rows at initialization; training = every training step's call")
    print("  (error rows); trained = all training rows after training. 20 seeds.")
    jobs = [(c, s) for c in range(len(TRACE_CASES)) for s in seeds]
    res = _parallel_map(_trace_job, jobs, label="runs")
    agg = [{v: _trace_counters() for v in TRACE_SNAPSHOTS} for _ in TRACE_CASES]
    for c, r in res:
        for v in TRACE_SNAPSHOTS:
            a, b = agg[c][v], r[v]
            for k in a:
                if isinstance(a[k], dict):
                    for d, x in b[k].items():
                        a[k][d] = a[k].get(d, 0) + x
                else:
                    a[k] += b[k]
    print(f"    {'case':26s} {'when':8s} {'stems':>6s} {'rows':>9s} {'d=2':>6s} {'d=3':>6s}"
          f" {'d=4':>6s} {'→out':>6s} {'early':>6s} {'| dom d=2':>9s} {'d=3':>6s} {'d=4':>6s}"
          f" {'dom=out':>8s} {'region':>7s}")
    for c, (name, *_ ) in enumerate(TRACE_CASES):
        for v in TRACE_SNAPSHOTS:
            a = agg[c][v]
            R, S = a["rows"], a["stems"]
            dist = [_pct(a["dist"].get(d, 0), R) for d in (2, 3, 4)]
            dom = [_pct(a["dom_dist"].get(d, 0), S) for d in (2, 3, 4)]
            reg = f"{a['region'] / S:6.2f}" if S else "    — "
            print(f"    {name if v == 'init' else '':26s} {v:8s} {_pct(S, a['signals']):>6s} {R:9d}"
                  f" {dist[0]:>6s} {dist[1]:>6s} {dist[2]:>6s} {_pct(a['out'], R):>6s}"
                  f" {_pct(a['early'], R):>6s}   {dom[0]:>7s} {dom[1]:>6s} {dom[2]:>6s}"
                  f" {_pct(a['dom_out'], S):>8s} {reg:>7s}")
    print("     stems = % of hidden signals (per call); rows = traced (stem, row) pairs;")
    print("     d=… = % of traced rows settling at that distance; →out = % reaching the")
    print("     output OR; early = % settling before the stem's structural post-dominator")
    print("     (never after it: tested). dom d=… = % of stems whose immediate")
    print("     post-dominator is at that distance; dom=out = it is the output OR;")
    print("     region = mean hidden neurons strictly between stem and post-dominator.")
    print()
    print("  By stem layer (depth ≥ 3, during training): % of the layer's traced rows")
    print("  settling at each distance; the last one listed is the output OR.")
    for c, (name, n, load, widths, kw) in enumerate(TRACE_CASES):
        depth = len(widths)
        if depth < 3:
            continue
        by = agg[c]["training"]["by"]
        print(f"    {name}")
        for s in range(depth - 1):
            tot = sum(x for (s2, _, _), x in by.items() if s2 == s)
            cells = []
            for d in range(2, depth - s + 1):
                x = sum(v for (s2, d2, _), v in by.items() if s2 == s and d2 == d)
                cells.append(f"d={d}{' (out)' if d == depth - s else ''}: {_pct(x, tot).strip()}")
            print(f"      stem layer {s}: {tot:7d} rows   " + "   ".join(cells))
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 16. Stage chains with raw-input skips, and masked OR layers
# ─────────────────────────────────────────────────────────────────────────────

from circuits import Circuit, stage_chain_spec, and_twin


def _spec_weights(n, spec):
    """Learnable weights of a Circuit with this spec (without building it)."""
    total, widths = 0, []
    for k, s in enumerate(spec):
        w, skip = s[1], s[2]
        extra = s[3] if len(s) > 3 else ()
        if k == 0:
            sig = n
        else:
            sig = widths[k - 1] + sum(widths[l] for l in extra) + (n if skip else 0)
        total += 2 * sig * w
        widths.append(w)
    return total + spec[-1][1]


def _matched(n, target, family):
    """The member of `family(param)` whose weight count is closest to target
    (ties: the first, i.e. the smallest parameters)."""
    best = None
    for params, spec in family:
        diff = abs(_spec_weights(n, spec) - target)
        if best is None or diff < best[0]:
            best = (diff, params, spec)
    return best[2]


def _arch_spec(n, widths, variant):
    target = 2 * n * widths[0] + sum(2 * a * b for a, b in zip(widths, widths[1:])) + widths[-1]
    if variant.startswith("chain k="):
        k, w = int(variant[8]), int(variant.split("w=")[1])   # "chain k=K w=W"
        return _matched(n, target, [(S, stage_chain_spec(k, S, w))
                                    for S in range(2, 13)])
    layouts = {
        "OR k=1":   "AOA",  "AND twin k=1": "AAA",
        "OR k=2":   "AAOA", "OR mix": "AOAA", "AND twin k=2": "AAAA",
        "OR last":  "AO",   "AND twin last": "AA",
    }
    kinds = layouts[variant]
    return _matched(n, target, [(w, [('and' if c == 'A' else 'or', w, False) for c in kinds])
                                for w in range(2, 25)])


ARCH_VARIANTS = ["shared", "tree",
                 "chain k=1 w=2", "chain k=1 w=4", "chain k=2 w=2", "chain k=2 w=4",
                 "chain k=3 w=2", "chain k=3 w=4",
                 "OR k=1", "AND twin k=1", "OR k=2", "OR mix", "AND twin k=2",
                 "OR last", "AND twin last"]


def _arch_job(job):
    case_i, seed, variant = job
    name, n, load, widths, kw = CHAIN_CASES[case_i]
    train_data, test_data = load()
    packed = PackedData(train_data)
    if variant in ("shared", "tree"):
        net = BooleanNetwork(n, widths, seed=seed, tree=variant == "tree")
        shape = str(widths).replace(" ", "")
    else:
        spec = _arch_spec(n, widths, variant)
        net = Circuit(n, spec, seed=seed)
        shape = "".join(f"{kd[0].upper()}{w}{'+x' if sk else ''} "
                        for kd, w, sk in zip(net.kinds, net.layer_widths, net.skips)).strip()
    n_weights = len(list(net.all_weight_ids()))
    if variant == "tree":
        n_weights = sum(1 for _ in net.all_weight_ids())
    counters = _trace_counters()
    exact_fn = net.backward_packed

    def logged(pd, rows=None):
        if pd is not packed or rows is None:
            return exact_fn(pd, rows)
        st = {"log": []}
        r = exact_fn(pd, rows, stats=st)
        _absorb(net, st, counters)
        return r

    net.backward_packed = logged
    t0 = time.perf_counter()
    train(net, packed, verbose=False, seed=seed, **kw)
    dt = time.perf_counter() - t0
    tr = 1 - compute_loss(net, packed) / len(packed)
    te = (1 - compute_loss(net, test_data) / len(test_data)) if test_data else None
    max_dom = max(counters["dom_dist"]) if counters["dom_dist"] else 0
    return case_i, seed, variant, tr, te, dt, n_weights, shape, counters, max_dom


def run_arch_section(seeds=range(20)):
    print("=" * 78)
    print("16. STAGE CHAINS WITH RAW-INPUT SKIPS, AND MASKED OR LAYERS")
    print("=" * 78)
    print("  Step 26's cases and seeds, one train() run each, all with the exact")
    print("  stem-analysis backward. shared/tree as in Step 28. chain k w = stages of")
    print("  k AND layers of width w closed by a width-1 OR; each later stage reads that")
    print("  bit plus the raw inputs (+x); the number of stages matches the shared")
    print("  network's weight count. OR variants: masked OR layers (O) among AND layers")
    print("  (A), uniform width matched the same way; each has an all-AND twin of the")
    print("  same shape. Δ test = paired difference vs shared, same seed.")
    jobs = [(c, s, v) for c in range(len(CHAIN_CASES)) for s in seeds
            for v in ARCH_VARIANTS]
    res = _parallel_map(_arch_job, jobs, label="runs")
    by = {}
    for c, s, v, tr, te, dt, nw, shape, cnt, md in res:
        by[(c, s, v)] = (tr, te, dt, nw, shape, cnt, md)
    print(f"    {'case / variant':26s} {'shape':24s} {'#W':>4s} {'fit':>6s} {'train':>6s}"
          f" {'test':>13s} {'Δ test':>12s} {'stems':>6s} {'mean d':>6s} {'→out':>6s}"
          f" {'max dom':>7s} {'s/run':>6s}")
    for c, (name, *_ ) in enumerate(CHAIN_CASES):
        print(f"    {name}")
        for v in ARCH_VARIANTS:
            rows = [by[(c, s, v)] for s in seeds]
            fit = sum(r[0] == 1 for r in rows)
            trm = sum(r[0] for r in rows) / len(rows)
            if rows[0][1] is not None:
                m, se = _mean_se([r[1] for r in rows])
                test = f"{100*m:5.1f} ± {100*se:3.1f}"
                if v == "shared":
                    delta = ""
                else:
                    dm, dse = _mean_se([by[(c, s, v)][1] - by[(c, s, "shared")][1]
                                        for s in seeds])
                    delta = f"{100*dm:+5.1f} ± {100*dse:3.1f}"
            else:
                test, delta = "—", ""
            cnt = _trace_counters()
            for r in rows:
                for k_ in ("signals", "stems", "rows", "out"):
                    cnt[k_] += r[5][k_]
                for d, x in r[5]["dist"].items():
                    cnt["dist"][d] = cnt["dist"].get(d, 0) + x
            md = max(r[6] for r in rows)
            mean_d = (sum(d * x for d, x in cnt["dist"].items()) / cnt["rows"]
                      if cnt["rows"] else 0)
            print(f"      {v:24s} {rows[0][4]:24s} {rows[0][3]:4d} {fit:3d}/{len(rows):<2d}"
                  f" {100*trm:5.1f}% {test:>13s} {delta:>12s} {_pct(cnt['stems'], cnt['signals']):>6s}"
                  f" {mean_d:6.2f} {_pct(cnt['out'], cnt['rows']):>6s} {md:7d}"
                  f" {sum(r[2] for r in rows)/len(rows):6.2f}")
    print("     #W = learnable weights; fit = runs reaching 100% train. Trace columns are")
    print("     over training's backward calls (Step 29): stems = % of hidden signals;")
    print("     mean d = mean distance a traced row's change travels; →out = % of traced")
    print("     rows reaching the output OR; max dom = largest post-dominator distance of")
    print("     any stem seen (for chains, at most k+1 by construction).")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 17. Neck skips: later stages also read earlier stages' bits
# ─────────────────────────────────────────────────────────────────────────────

NECK_VARIANTS = ["shared", "chain k=1 w=4",
                 "S=3 D=1", "S=3 D=all", "shared ≈ S=3",
                 "S=5 D=1", "S=5 D=2", "S=5 D=all", "shared ≈ S=5",
                 "k=2 S=3 D=1", "k=2 S=3 D=all"]


def _neck_spec(n, widths, variant):
    """Circuit spec, or None for a BooleanNetwork variant."""
    if variant in ("shared", "shared ≈ S=3", "shared ≈ S=5"):
        return None
    if variant == "chain k=1 w=4":
        return _arch_spec(n, widths, variant)
    k = 2 if variant.startswith("k=2") else 1
    S = int(variant.split("S=")[1][0])
    D = variant.split("D=")[1]
    return stage_chain_spec(k, S, 4, neck_skip=None if D == "all" else int(D))


def _neck_widths(n, widths, variant):
    """Shared-network widths: the case's, or its first width grown to match
    the weight count of the S-stage, D=1 chain."""
    if variant == "shared":
        return list(widths)
    S = int(variant.split("S=")[1][0])
    target = _spec_weights(n, stage_chain_spec(1, S, 4))
    best = None
    for w0 in range(2, 64):
        ws = [w0] + list(widths[1:])
        cnt = _spec_weights(n, [('and', w, False) for w in ws])
        if best is None or abs(cnt - target) < best[0]:
            best = (abs(cnt - target), ws)
    return best[1]


def _traced_run(net, packed, test_data, seed, kw):
    """Train `net`, logging every stem trace of training's backward calls."""
    n_weights = len(list(net.all_weight_ids()))
    counters = _trace_counters()
    exact_fn = net.backward_packed

    def logged(pd, rows=None):
        if pd is not packed or rows is None:
            return exact_fn(pd, rows)
        st = {"log": [], "set_log": []}
        r = exact_fn(pd, rows, stats=st)
        _absorb(net, st, counters)
        return r

    net.backward_packed = logged
    t0 = time.perf_counter()
    train(net, packed, verbose=False, seed=seed, **kw)
    dt = time.perf_counter() - t0
    tr = 1 - compute_loss(net, packed) / len(packed)
    te = (1 - compute_loss(net, test_data) / len(test_data)) if test_data else None
    return tr, te, dt, n_weights, counters


def _neck_job(job):
    case_i, seed, variant = job
    name, n, load, widths, kw = CHAIN_CASES[case_i]
    train_data, test_data = load()
    packed = PackedData(train_data)
    spec = _neck_spec(n, widths, variant)
    if spec is None:
        ws = _neck_widths(n, widths, variant)
        net = BooleanNetwork(n, ws, seed=seed)
        shape = str(ws).replace(" ", "")
    else:
        net = Circuit(n, spec, seed=seed)
        shape = f"{sum(kd == 'or' for kd in net.kinds) + 1} stages"
    tr, te, dt, nw, cnt = _traced_run(net, packed, test_data, seed, kw)
    return case_i, seed, variant, tr, te, dt, nw, shape, cnt


def _print_traced_table(by, variants, seeds, set_cols=False):
    print(f"    {'case / variant':24s} {'shape':12s} {'#W':>4s} {'fit':>6s} {'train':>6s}"
          f" {'test':>13s} {'Δ test':>12s} {'stems':>6s} {'mean d':>6s} {'max d':>5s}"
          f" {'max dom':>7s} {'→out':>6s}" + (f" {'set':>6s} {'tbl d':>5s}" if set_cols else "")
          + f" {'s/run':>6s}")
    for c, (name, *_ ) in enumerate(CHAIN_CASES):
        print(f"    {name}")
        for v in variants:
            rows = [by[(c, s, v)] for s in seeds]
            fit = sum(r[0] == 1 for r in rows)
            trm = sum(r[0] for r in rows) / len(rows)
            if rows[0][1] is not None:
                m, se = _mean_se([r[1] for r in rows])
                test = f"{100*m:5.1f} ± {100*se:3.1f}"
                if v == "shared":
                    delta = ""
                else:
                    dm, dse = _mean_se([by[(c, s, v)][1] - by[(c, s, "shared")][1]
                                        for s in seeds])
                    delta = f"{100*dm:+5.1f} ± {100*dse:3.1f}"
            else:
                test, delta = "—", ""
            cnt = _trace_counters()
            for r in rows:
                for k_ in ("signals", "stems", "rows", "out", "set", "tables"):
                    cnt[k_] += r[5][k_]
                cnt["table_maxd"] = max(cnt["table_maxd"], r[5]["table_maxd"])
                for key in ("dist", "dom_dist"):
                    for d, x in r[5][key].items():
                        cnt[key][d] = cnt[key].get(d, 0) + x
            mean_d = (sum(d * x for d, x in cnt["dist"].items()) / cnt["rows"]
                      if cnt["rows"] else 0)
            max_d = max(cnt["dist"], default=0)
            max_dom = max(cnt["dom_dist"], default=0)
            extra = (f" {_pct(cnt['set'], cnt['rows']):>6s} {cnt['table_maxd']:5d}"
                     if set_cols else "")
            print(f"      {v:22s} {rows[0][4]:12s} {rows[0][3]:4d} {fit:3d}/{len(rows):<2d}"
                  f" {100*trm:5.1f}% {test:>13s} {delta:>12s} {_pct(cnt['stems'], cnt['signals']):>6s}"
                  f" {mean_d:6.2f} {max_d:5d} {max_dom:7d} {_pct(cnt['out'], cnt['rows']):>6s}"
                  f"{extra} {sum(r[2] for r in rows)/len(rows):6.2f}")
    print("     Trace columns over training's backward calls: stems = % of hidden")
    print("     signals traced; mean d / max d = mean and largest distance a traced row")
    print("     travelled; max dom = largest single-neuron post-dominator distance of")
    print("     any traced stem; →out = % of traced rows reaching the output OR.")


def run_neck_skip_section(seeds=range(20)):
    print("=" * 78)
    print("17. NECK SKIPS: LATER STAGES ALSO READ EARLIER STAGES' BITS")
    print("=" * 78)
    print("  Stage chains of k AND layers of width 4 closed by a width-1 OR neck;")
    print("  each later stage's first layer reads the previous neck, the D-1 necks")
    print("  before it (D=all: every earlier neck) and the raw inputs. 'shared ≈ S=s'")
    print("  = an ordinary network whose first layer is widened to the weight count")
    print("  of the s-stage D=1 chain. Step 26's cases and seeds; Δ test = paired vs")
    print("  shared. Expected trace bound: k+1 layers for D=1; for D≥2 none short of")
    print("  the output (a neck's paths can alternate between disjoint necks).")
    jobs = [(c, s, v) for c in range(len(CHAIN_CASES)) for s in seeds
            for v in NECK_VARIANTS]
    res = _parallel_map(_neck_job, jobs, label="runs")
    by = {(c, s, v): tuple(rest) for c, s, v, *rest in res}
    _print_traced_table(by, NECK_VARIANTS, seeds)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 18. Wide necks: stages pass on several bits
# ─────────────────────────────────────────────────────────────────────────────

WIDE_VARIANTS = ["shared",
                 "k=1 b=1", "k=1 b=2", "k=1 b=4", "k=2 b=2", "k=2 b=4",
                 "S=3 k=1 b=1", "S=3 k=1 b=2", "S=3 k=1 b=4", "shared ≈ S=3 b=4"]


def _wide_spec(n, widths, variant):
    """Circuit spec, or None for a BooleanNetwork variant. Stages are width
    4. 'k=K b=B': stage count matched to the case's weights (Step 30);
    'S=3 ...': exactly 3 stages."""
    if variant.startswith("shared"):
        return None
    k = int(variant.split("k=")[1][0])
    b = int(variant.split("b=")[1][0])
    if variant.startswith("S=3"):
        return stage_chain_spec(k, 3, 4, neck=b)
    target = 2 * n * widths[0] + sum(2 * a * c for a, c in zip(widths, widths[1:])) + widths[-1]
    return _matched(n, target, [(S, stage_chain_spec(k, S, 4, neck=b))
                                for S in range(2, 13)])


def _wide_widths(n, widths, variant):
    if variant == "shared":
        return list(widths)
    target = _spec_weights(n, stage_chain_spec(1, 3, 4, neck=4))
    spec = _matched(n, target, [(w0, [('and', w, False) for w in [w0] + list(widths[1:])])
                                for w0 in range(2, 64)])
    return [s[1] for s in spec]


def _wide_job(job):
    case_i, seed, variant = job
    name, n, load, widths, kw = CHAIN_CASES[case_i]
    train_data, test_data = load()
    packed = PackedData(train_data)
    spec = _wide_spec(n, widths, variant)
    if spec is None:
        ws = _wide_widths(n, widths, variant)
        net = BooleanNetwork(n, ws, seed=seed)
        shape = str(ws).replace(" ", "")
    else:
        net = Circuit(n, spec, seed=seed)
        shape = f"{sum(kd == 'or' for kd in net.kinds) + 1} stages"
    tr, te, dt, nw, cnt = _traced_run(net, packed, test_data, seed, kw)
    return case_i, seed, variant, tr, te, dt, nw, shape, cnt


def run_wide_neck_section(seeds=range(20)):
    print("=" * 78)
    print("18. WIDE NECKS: STAGES PASS ON SEVERAL BITS")
    print("=" * 78)
    print("  Stage chains of k AND layers of width 4 closed by an OR neck of b bits;")
    print("  the next stage reads the b bits and the raw inputs. 'k=K b=B': stage")
    print("  count matched to the case's weights (as Step 30); 'S=3': three stages;")
    print("  'shared ≈ S=3 b=4' = the case's network, first layer widened to that")
    print("  chain's weights. Each neck is a cut: a trace reaching it with several")
    print("  bits changed settles from the exact effect of flipping that set, so the")
    print("  bound is k+1 layers for any b. set = % of traced rows settled on a set")
    print("  of ≥2 bits; tbl d = longest trace made to build those set effects.")
    jobs = [(c, s, v) for c in range(len(CHAIN_CASES)) for s in seeds
            for v in WIDE_VARIANTS]
    res = _parallel_map(_wide_job, jobs, label="runs")
    by = {(c, s, v): tuple(rest) for c, s, v, *rest in res}
    _print_traced_table(by, WIDE_VARIANTS, seeds, set_cols=True)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 19. A hand-built exact MONK-2 chain: representation vs search
# ─────────────────────────────────────────────────────────────────────────────

HB_FLIPS = [0, 1, 2, 4, 8, 16, 32, 64]
HB_PROBES = [("chain k=1 w=4 b=2 (S=2)", lambda: stage_chain_spec(1, 2, 4, neck=2)),
             ("chain k=1 w=4 b=4 (S=2)", lambda: stage_chain_spec(1, 2, 4, neck=4)),
             ("chain k=1 w=4 b=4 (S=3)", lambda: stage_chain_spec(1, 3, 4, neck=4)),
             ("chain k=1 w=6 b=3 (S=2)", lambda: stage_chain_spec(1, 2, 6, neck=3)),
             ("shared [8,4,4]",          None)]


def _hb_job(job):
    from monk2_handbuilt import handbuilt_monk2, perturbed, SPEC
    kind, arg, seed = job
    train_data, test_data = load_monks(2)
    if kind == "random":
        net = Circuit(17, SPEC, seed=seed)
        data, kw = train_data, {"max_stuck": 50}
    elif kind == "perturbed":
        net = perturbed(handbuilt_monk2(), arg, random.Random(1000 + seed))
        data, kw = train_data, {"max_stuck": 50}
    else:                                   # representability probe on all 432
        name, make = HB_PROBES[arg]
        net = (BooleanNetwork(17, [8, 4, 4], seed=seed) if make is None
               else Circuit(17, make(), seed=seed))
        data, kw = test_data, {"max_stuck": 200, "max_steps": 2000}
    start = (1 - compute_loss(net, train_data) / len(train_data),
             1 - compute_loss(net, test_data) / len(test_data))
    t0 = time.perf_counter()
    train(net, PackedData(data), verbose=False, seed=seed, **kw)
    dt = time.perf_counter() - t0
    tr = 1 - compute_loss(net, train_data) / len(train_data)
    te = 1 - compute_loss(net, test_data) / len(test_data)
    same = None
    if kind == "perturbed":
        same = net.get_state() == handbuilt_monk2().get_state()
    return kind, arg, seed, start, tr, te, dt, same


def run_handbuilt_section(seeds=range(20)):
    print("=" * 78)
    print("19. A HAND-BUILT EXACT MONK-2 CHAIN: REPRESENTATION VS SEARCH")
    print("=" * 78)
    print("  monk2_handbuilt.py sets by hand a 2-stage chain (k=1, width 6, 3-bit")
    print("  neck carrying the pair XORs X12, X34, X56; 486 weights) that is exact on")
    print("  all 432 MONK-2 inputs. A: train() from random starts in that shape;")
    print("  B: from the hand-built net with n random safe flips (20 draws each);")
    print("  both on the 169 training rows, max_stuck=50 as in Steps 26-32.")
    print("  C: representability probe — train on all 432 inputs (max_stuck=200,")
    print("  max_steps=2000); any 100% fit proves the shape can express MONK-2.")
    jobs = ([("random", None, s) for s in seeds]
            + [("perturbed", f, s) for f in HB_FLIPS for s in seeds]
            + [("probe", i, s) for i in range(len(HB_PROBES)) for s in seeds])
    res = _parallel_map(_hb_job, jobs, label="runs")
    groups = {}
    for kind, arg, seed, start, tr, te, dt, same in res:
        groups.setdefault((kind, arg), []).append((start, tr, te, dt, same))

    def line(label, rows, show_same=False):
        fit = sum(r[1] == 1 for r in rows)
        m_tr = sum(r[1] for r in rows) / len(rows)
        m_te, se = _mean_se([r[2] for r in rows])
        st_tr = sum(r[0][0] for r in rows) / len(rows)
        st_te = sum(r[0][1] for r in rows) / len(rows)
        extra = f" {sum(bool(r[4]) for r in rows):5d}/{len(rows)}" if show_same else ""
        print(f"    {label:28s} {100*st_tr:6.1f}% {100*st_te:6.1f}%  {fit:3d}/{len(rows):<3d}"
              f" {100*m_tr:6.1f}% {100*m_te:6.1f} ± {100*se:3.1f}"
              f" {sum(r[3] for r in rows)/len(rows):6.2f}{extra}")

    hdr = (f"    {'':28s} {'start':>7s} {'start':>7s}  {'fit':>7s} {'train':>7s}"
           f" {'test':>12s} {'s/run':>6s}")
    print("\n  A. Random starts, hand-built shape (train acc. / test acc.)")
    print(hdr)
    line("random init", groups[("random", None)])
    print("\n  B. Starting from the hand-built net, n safe flips")
    print(hdr + f" {'back to hand-built':>18s}")
    for f in HB_FLIPS:
        line(f"{f} flips", groups[("perturbed", f)], show_same=True)
    print("\n  C. Representability probe: trained on all 432 inputs (fit = exact on all 432)")
    print(hdr)
    for i, (name, _) in enumerate(HB_PROBES):
        line(name, groups[("probe", i)])
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 20. SAT: which shapes can represent MONK-2 exactly?
# ─────────────────────────────────────────────────────────────────────────────

SAT_TIME_LIMIT = 600


def _sat_shapes():
    """(label, k, S, w, b, spec): every stage chain up to 540 weights
    (k = 1, 2; 1-4 stages; width 2-8; necks of 1-4 bits), the 2-bit-neck
    series at widths 4-8, and the shared networks of Steps 26-32."""
    shapes, seen = [], set()

    def add(label, key, spec):
        if key not in seen:
            seen.add(key)
            shapes.append((label, key, spec))

    for k in (1, 2):
        for S in (1, 2, 3, 4):
            if S == 1 and k == 2:
                continue
            for w in range(2, 9):
                for b in ((1, 2, 3, 4) if S > 1 else (None,)):
                    spec = stage_chain_spec(k, S, w, neck=b or 1)
                    if _spec_weights(17, spec) <= 540:
                        label = (f"flat w={w}" if S == 1 else f"chain k={k} S={S} w={w} b={b}")
                        add(label, (k, S, w, b), spec)
    for w in range(4, 9):
        add(f"chain k=1 S=2 w={w} b=2", (1, 2, w, 2), stage_chain_spec(1, 2, w, neck=2))
    for ws in ([8, 4], [8, 4, 4]):
        add(f"shared {ws}".replace(" ", "").replace("shared", "shared "), tuple(ws),
            [('and', w, False) for w in ws])
    return shapes


def run_sat_section(time_limit=SAT_TIME_LIMIT, processes=12):
    print("=" * 78)
    print("20. SAT: WHICH SHAPES CAN REPRESENT MONK-2 EXACTLY?")
    print("=" * 78)
    try:
        import pysat  # noqa: F401
    except ImportError:
        print("  skipped: needs python-sat (installed in the project's .venv:")
        print("  run with .venv/bin/python)")
        return
    from sat_repr import solve_many, monk2_solve
    print("  sat_repr.monk2_solve: exact reduction to the 64 inputs with every")
    print("  non-first attribute at its second value, i.e. to 6 input bits; SAT")
    print("  answers are lifted back and checked on all 432 inputs; UNSAT is a")
    print(f"  proof. CaDiCaL 1.9.5, {time_limit} s per shape; TIMEOUT = undecided.")
    shapes = _sat_shapes()
    jobs = sorted(((label, monk2_solve, spec) for label, _, spec in shapes),
                  key=lambda j: _spec_weights(17, j[2]))
    t0 = time.perf_counter()

    def done(key, res):
        print(f"    [{time.perf_counter() - t0:6.0f}s] {key}: {res[0]}", flush=True)

    res = solve_many(jobs, time_limit, processes, on_done=done)
    print()
    print(f"    {'shape':28s} {'#W':>4s}  {'verdict':8s} {'time s':>7s} {'set':>4s}")
    for label, _, spec in sorted(shapes, key=lambda s: (_spec_weights(17, s[2]), s[0])):
        verdict, state, info = res[label]
        t = info.get("solve_s", 0)
        set_w = info.get("set_weights", "")
        print(f"    {label:28s} {_spec_weights(17, spec):4d}  {verdict:8s} {t:7.1f} {set_w!s:>4s}")
    print("     set = weights switched on in the solver's network (not minimized).")
    print()
    return res


# ─────────────────────────────────────────────────────────────────────────────
# 21. Better search on MONK-2: diagnosis, tabu, annealing, mask rewrites
# ─────────────────────────────────────────────────────────────────────────────

SEARCH_SHAPES = [
    ("chain k=2 S=2 w=4 b=2", lambda: stage_chain_spec(2, 2, 4, neck=2)),
    ("chain k=2 S=2 w=4 b=4", lambda: stage_chain_spec(2, 2, 4, neck=4)),
    ("chain k=1 S=3 w=4 b=2", lambda: stage_chain_spec(1, 3, 4, neck=2)),
    ("chain k=1 S=3 w=4 b=4", lambda: stage_chain_spec(1, 3, 4, neck=4)),
    ("hand-built shape (w=6 b=3)", lambda: stage_chain_spec(1, 2, 6, neck=3)),
    ("shared [8,4,4]", lambda: [('and', 8, False), ('and', 4, False), ('and', 4, False)]),
]
SEARCH_METHODS = ["train() ×6 restarts", "tabu", "anneal", "rewrite"]


def _search_job(job):
    import search
    shape_i, method, seed = job
    name, make = SEARCH_SHAPES[shape_i]
    train_data, test_data = load_monks(2)
    pd = PackedData(train_data)
    new = lambda s: Circuit(17, make(), seed=s)
    if method == "diagnose":
        net = new(seed)
        t0 = time.perf_counter()
        train(net, pd, verbose=False, seed=seed, max_stuck=50)
        dt = time.perf_counter() - t0
        d = search.diagnose(net, pd, seed=seed)
        d["time_s"] = dt
        return shape_i, method, seed, d
    if method == "train() ×6 restarts":
        net, r = search.restarted_train(new, pd, 6, seed=seed, max_stuck=50)
    else:
        net = new(seed)
        if method == "tabu":
            r = search.tabu_search(net, pd, kick_draw='shuffle', max_steps=100000, seed=seed)
        elif method == "anneal":
            r = search.anneal(net, pd, max_steps=400000, seed=seed,
                              c_start=8, c_end=100, cycles=1)
        else:
            r = search.rewrite_search(net, pd, kick_draw='shuffle', max_steps=30000, seed=seed,
                                      kick=4, patience=100)
    r["train"] = 1 - compute_loss(net, train_data) / len(train_data)
    r["test"] = 1 - compute_loss(net, test_data) / len(test_data)
    return shape_i, method, seed, r


def run_search_section(seeds=range(20)):
    print("=" * 78)
    print("21. BETTER SEARCH ON MONK-2: DIAGNOSIS, TABU, ANNEALING, MASK REWRITES")
    print("=" * 78)
    print("  Shapes: Step 32's width-4 chains that Step 34 proved can represent MONK-2,")
    print("  the Step 33 hand-built shape, and shared [8,4,4] (also representable).")
    print("  169 training rows; 'fit' = exact on all of them. Budgets ≈ 60 s a run,")
    print("  counted in moves: train() 6 restarts (max_stuck=50), tabu 100k steps,")
    print("  annealing 400k proposals (c = 8→100), rewrites 30k steps (kick 4).")
    jobs = ([(i, "diagnose", s) for i in range(len(SEARCH_SHAPES)) for s in seeds]
            + [(i, m, s) for i in range(len(SEARCH_SHAPES)) for m in SEARCH_METHODS
               for s in seeds])
    res = _parallel_map(_search_job, jobs, label="runs")
    by = {}
    for i, m, s, r in res:
        by.setdefault((i, m), []).append(r)

    print("\n  A. Where one train() run (max_stuck=50) stops: diagnosis of its final state")
    print(f"    {'shape':28s} {'loss':>5s} {'impr.':>6s} {'Δ=0 chg':>8s} {'Δ=0 silent':>10s}"
          f" {'impr. pairs':>11s} {'any pair':>8s} {'walks exit':>10s} {'steps':>6s}")
    for i, (name, _) in enumerate(SEARCH_SHAPES):
        rs = by[(i, "diagnose")]
        n = len(rs)
        mean = lambda k: sum(r[k] for r in rs) / n
        ex = [r["exit_steps"] for r in rs if r["exit_steps"] is not None]
        print(f"    {name:28s} {mean('loss'):5.1f} {mean('improving'):6.1f}"
              f" {mean('neutral_changing'):8.1f} {mean('neutral_silent'):10.1f}"
              f" {mean('improving_pairs'):11.1f} {sum(r['improving_pairs'] > 0 for r in rs):5d}/{n}"
              f" {100 * sum(r['exits'] for r in rs) / (10 * n):9.0f}%"
              f" {sum(ex) / len(ex) if ex else float('nan'):6.1f}")
    print("     impr. = improving single flips; Δ=0 chg / silent = safe flips that keep")
    print("     the loss and do / don't change some output; impr. pairs = improving")
    print("     pairs (exhaustive), any pair = runs with at least one; walks exit = share")
    print("     of 10 random Δ=0 walks (≤200 steps) reaching an improving flip, steps =")
    print("     their mean length.")

    print("\n  B. Exact fits (of 20 seeds) and effort")
    print(f"    {'shape / method':34s} {'fit':>6s} {'train':>7s} {'test':>13s}"
          f" {'moves to fit':>13s} {'s to fit':>9s} {'s/run':>6s}")
    for i, (name, _) in enumerate(SEARCH_SHAPES):
        print(f"    {name}")
        for m in SEARCH_METHODS:
            rs = by[(i, m)]
            fits = [r for r in rs if r["fit"]]
            tr = sum(r["train"] for r in rs) / len(rs)
            te, se = _mean_se([r["test"] for r in rs])
            med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
            ms = med([r["fit_step"] for r in fits])
            ts = med([r["fit_s"] for r in fits])
            print(f"      {m:32s} {len(fits):3d}/{len(rs):<2d} {100*tr:6.1f}%"
                  f" {100*te:5.1f} ± {100*se:3.1f} {ms if ms is not None else '—':>13}"
                  f" {(f'{ts:.1f}' if ts is not None else '—'):>9s}"
                  f" {sum(r['time_s'] for r in rs) / len(rs):6.1f}")
    print("     moves to fit / s to fit: medians over the runs that fit (train(): restarts")
    print("     used). s/run: mean wall time, fits included (they stop early).")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 22. Rewrites at scale: cost per step, the backward pass under fan-out,
#     and accuracy on tasks larger than MONK's
# ─────────────────────────────────────────────────────────────────────────────

SCALE_SECS = 20          # rewrite run per cost point (A)
SCALE_CAP = 240          # wall-time cap per accuracy run, both methods (C)

# (A) one axis varied at a time from the base: 64 inputs, student [32,16],
# 2,000 training rows of a [16,8] teacher.
SCALE_AXES = [
    ("rows", [500, 2000, 8000, 32000]),
    ("width", [8, 16, 32, 64, 128]),
    ("depth", [2, 3, 4, 6]),
    ("inputs", [32, 64, 128, 256, 512]),
]

# (C) name, task, size, train rows, test rows (None = rest of domain), student
SCALE_TASKS = [
    ("11-mux", "mux", 3, 256, None, [8]),
    ("11-mux", "mux", 3, 256, None, [16, 8]),
    ("20-mux", "mux", 4, 2000, 10000, [16]),
    ("20-mux", "mux", 4, 2000, 10000, [32, 16]),
    ("20-mux", "mux", 4, 8000, 10000, [32, 16]),
    ("37-mux", "mux", 5, 8000, 10000, [32]),
    ("37-mux", "mux", 5, 8000, 10000, [64, 32]),
    ("37-mux", "mux", 5, 32000, 10000, [64, 32]),
    ("teacher 64 in [16,8]", "teacher", 64, 1000, 5000, [16, 8]),
    ("teacher 64 in [16,8]", "teacher", 64, 1000, 5000, [32, 16]),
    ("teacher 64 in [16,8]", "teacher", 64, 4000, 5000, [32, 16]),
    ("teacher 128 in [32,16]", "teacher", 128, 4000, 5000, [32, 16]),
    ("teacher 128 in [32,16]", "teacher", 128, 4000, 5000, [64, 32]),
]


def _scale_data(kind, size, n_train, n_test, seed):
    import tasks
    if kind == "mux":
        if n_test is None:
            n_test = 2 ** (size + 2 ** size) - n_train
        tr, te = tasks.multiplexer(size, n_train, n_test, seed=seed)
        return size + 2 ** size, tr, te
    widths = [16, 8] if size <= 64 else [32, 16]
    tr, te, _ = tasks.teacher_task(size, widths, n_train, n_test, seed=seed)
    return size, tr, te


def _students(widths):
    return [('and', w, False) for w in widths]


def _scale_cost_job(job):
    import search
    axis, value, seed = job
    n, rows, widths = 64, 2000, [32, 16]
    if axis == "rows":
        rows = value
    elif axis == "width":
        widths = [value, max(1, value // 2)]
    elif axis == "depth":
        widths = [32] * (value - 1) + [16]
    else:
        n = value
    _, tr, _ = _scale_data("teacher", n, rows, 10, seed)
    pd = PackedData(tr)
    net = Circuit(n, _students(widths), seed=seed)
    p = {}
    t0 = time.perf_counter()
    r = search.rewrite_search(net, pd, kick_draw='shuffle', max_steps=10 ** 9, seed=seed, kick=4,
                              patience=100, max_time=SCALE_SECS, profile=p)
    total = time.perf_counter() - t0
    t0 = time.perf_counter()
    brute = search.brute_sensitivities(net, pd)
    t_brute = time.perf_counter() - t0
    t0 = time.perf_counter()
    exact = net.neuron_sensitivities(pd)[0] == brute
    t_back = time.perf_counter() - t0
    st = p["steps"]
    return axis, value, seed, {
        "ms_step": 1e3 * total / st, "ms_sens": 1e3 * p["sens_s"] / st,
        "ms_masks": 1e3 * p["masks_s"] / st, "scored": p.get("scored", 0) / st,
        "stems": p.get("stems", 0) / max(1, p.get("signals", 0)),
        "train": 1 - r["best"] / len(tr), "exact": exact,
        "ms_brute": 1e3 * t_brute, "ms_back": 1e3 * t_back}


def _stress_job(job):
    import search
    import tasks
    w, d, seed = job
    pd = PackedData(tasks.random_rows(32, 2000, seed=seed))
    net = tasks.sparse_net(32, [16] + [w] * d + [4], fanin=2, seed=seed, outputs=1)
    reps = 3
    t0 = time.perf_counter()
    for _ in range(reps):
        net._forward_cache(pd)
    t_fwd = (time.perf_counter() - t0) / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        net._consumers()
        [[[i for i in range(L.input_width) if L.W[i][j]] for j in range(L.output_width)]
         for L in net.layers]
    t_scan = (time.perf_counter() - t0) / reps
    st = {}
    t0 = time.perf_counter()
    for _ in range(reps):
        sens = net.neuron_sensitivities(pd, st)[0]
    t_back = (time.perf_counter() - t0) / reps
    n_neur = sum(net.layer_widths)
    exact, t_brute = None, None
    if n_neur <= 1100:
        t0 = time.perf_counter()
        exact = search.brute_sensitivities(net, pd) == sens
        t_brute = time.perf_counter() - t0
    cons = net._consumers()
    fan = [len(cons[k][q]) for k in range(len(net.layers) - 1) for q in range(net.layer_widths[k])]
    return w, d, seed, {
        "neurons": n_neur, "fanout": sum(fan) / len(fan), "maxfan": max(fan),
        "stems": st.get("stems", 0) / max(1, st.get("signals", 0)),
        "levels": st.get("levels", 0) / max(1, st.get("stems", 0)),
        "live": sum(x != 0 for l in sens for x in l),
        "ms_back": 1e3 * t_back, "ms_dense": 1e3 * (t_fwd + t_scan),
        "ms_brute": None if t_brute is None else 1e3 * t_brute, "exact": exact}


def _scale_acc_job(job):
    import search
    i, method, seed = job
    name, kind, size, n_train, n_test, widths = SCALE_TASKS[i]
    n, tr, te = _scale_data(kind, size, n_train, n_test, seed)
    pd = PackedData(tr)
    net = Circuit(n, _students(widths), seed=seed)
    t0 = time.perf_counter()
    if method == "rewrite":
        r = search.rewrite_search(net, pd, kick_draw='shuffle', max_steps=10 ** 9, seed=seed, kick=4,
                                  patience=100, max_time=SCALE_CAP)
        steps = r["steps"]
    else:
        train(net, pd, verbose=False, seed=seed, max_stuck=50, max_steps=10 ** 6,
              max_time=SCALE_CAP)
        steps = None
    dt = time.perf_counter() - t0
    err = search.errors_mask(net, pd).bit_count()
    return i, method, seed, {
        "train": 1 - err / len(tr), "fit": err == 0,
        "test": 1 - compute_loss(net, PackedData(te)) / len(te),
        "time_s": dt, "steps": steps,
        "fit_s": r["fit_s"] if method == "rewrite" else None}


def run_scale_section(seeds=range(5)):
    print("=" * 78)
    print("22. REWRITES AT SCALE: COST, FAN-OUT, AND TASKS LARGER THAN MONK'S")
    print("=" * 78)

    print(f"\n  A. Cost of a rewrite step during real runs ({SCALE_SECS} s each, 2 seeds)")
    print("     Base: 64 inputs, student [32,16], 2,000 rows of a random [16,8]")
    print("     teacher; one axis varied at a time. 8 runs in parallel.")
    jobs = [(a, v, s) for a, vs in SCALE_AXES for v in vs for s in (0, 1)]
    res = _parallel_map(_scale_cost_job, jobs, processes=8, label="cost runs")
    by = {}
    for a, v, s, r in res:
        by.setdefault((a, v), []).append(r)
    print(f"    {'axis':7s} {'value':>6s} {'ms/step':>8s} {'backward':>9s} {'masks':>8s}"
          f" {'scored':>7s} {'ms/neur':>8s} {'stems':>6s} {'train':>6s}"
          f" {'exact':>6s} {'brute/back':>11s}")
    for a, vs in SCALE_AXES:
        for v in vs:
            rs = by[(a, v)]
            m = lambda k: sum(r[k] for r in rs) / len(rs)
            print(f"    {a:7s} {v:6d} {m('ms_step'):8.2f} {m('ms_sens'):9.2f} {m('ms_masks'):8.2f}"
                  f" {m('scored'):7.1f} {m('ms_masks') / max(m('scored'), 1e-9):8.3f}"
                  f" {100 * m('stems'):5.1f}% {100 * m('train'):5.1f}%"
                  f" {str(all(r['exact'] for r in rs)):>6s} {m('ms_brute') / m('ms_back'):10.1f}×")
    print("     backward / masks: ms per step in the exact backward pass (it includes")
    print("     the forward pass) and in the greedy mask searches; scored: neurons with")
    print("     a nonzero sensitivity, whose masks are searched; ms/neur: mask search")
    print("     per scored neuron; stems: share of signals whose flip reaches two live")
    print("     readers on some row (traced); train: best accuracy reached; exact: the")
    print("     backward pass equals brute-force re-simulation on the final net;")
    print("     brute/back: how much slower brute force is.")

    print("\n  B. The backward pass under fan-out and depth: random live AND/OR nets")
    print("     (fan-in 2, layers [16, w × d, 4], output reads one neuron, 32 inputs,")
    print("     2,000 rows, 3 seeds).")
    jobs = [(w, d, s) for w in (8, 32, 128, 512) for d in (2, 4, 8) for s in range(3)]
    res = _parallel_map(_stress_job, jobs, processes=8, label="nets")
    by = {}
    for w, d, s, r in res:
        by.setdefault((w, d), []).append(r)
    print(f"    {'w':>4s} {'d':>2s} {'neurons':>8s} {'fan-out':>8s} {'max':>5s} {'stems':>6s}"
          f" {'levels':>7s} {'live':>5s} {'backward':>9s} {'dense':>6s} {'brute':>10s} {'exact':>6s}")
    for (w, d), rs in by.items():
        m = lambda k: sum(r[k] for r in rs) / len(rs)
        br = [r["ms_brute"] for r in rs if r["ms_brute"] is not None]
        ex = [r["exact"] for r in rs if r["exact"] is not None]
        print(f"    {w:4d} {d:2d} {rs[0]['neurons']:8d} {m('fanout'):8.1f} {max(r['maxfan'] for r in rs):5d}"
              f" {100 * m('stems'):5.1f}% {m('levels'):7.1f} {m('live'):5.0f}"
              f" {m('ms_back'):7.1f}ms {100 * m('ms_dense') / m('ms_back'):5.0f}%"
              f" {(f'{sum(br) / len(br):8.0f}ms' if br else '—'):>10s}"
              f" {(str(all(ex)) if ex else '—'):>6s}")
    print("     fan-out: mean readers per hidden neuron (max: the largest); stems: share")
    print("     of signals traced; levels: layers traced per stem; live: neurons with a")
    print("     nonzero sensitivity; dense: share of the backward time spent scanning")
    print("     the dense weight lists (forward pass, readers, required literals).")

    print(f"\n  C. Accuracy on larger tasks: rewrites vs train() (max_stuck=50), both")
    print(f"     capped at {SCALE_CAP} s of wall time, {len(list(seeds))} seeds (data and init).")
    jobs = [(i, m, s) for i in range(len(SCALE_TASKS)) for m in ("train()", "rewrite")
            for s in seeds]
    jobs.sort(key=lambda j: (SCALE_TASKS[j[0]][3], j[1] == "train()"), reverse=True)
    res = _parallel_map(_scale_acc_job, jobs, label="runs")
    by = {}
    for i, m, s, r in res:
        by.setdefault((i, m), []).append(r)
    print(f"    {'task':24s} {'rows':>6s} {'student':>9s} {'method':8s} {'fit':>4s}"
          f" {'train':>6s} {'test':>13s} {'s/run':>6s} {'s to fit':>8s}")
    for i, (name, kind, size, n_train, n_test, widths) in enumerate(SCALE_TASKS):
        for m in ("train()", "rewrite"):
            rs = by[(i, m)]
            te, se = _mean_se([r["test"] for r in rs])
            fs = sorted(r["fit_s"] for r in rs if r["fit_s"] is not None)
            print(f"    {name if m == 'train()' else '':24s} {(n_train if m == 'train()' else ''):>6}"
                  f" {(str(widths) if m == 'train()' else ''):>9s} {m:8s}"
                  f" {sum(r['fit'] for r in rs):2d}/{len(rs)}"
                  f" {100 * sum(r['train'] for r in rs) / len(rs):5.1f}%"
                  f" {100 * te:5.1f} ± {100 * se:3.1f}"
                  f" {sum(r['time_s'] for r in rs) / len(rs):6.0f}"
                  f" {(f'{fs[len(fs) // 2]:.0f}' if fs else '—'):>8s}")
    print("     11-mux test = the other 1,792 rows of its domain; other tests are")
    print("     disjoint random rows. s to fit: median over rewrite runs that fit.")
    run_scale_density_section()


def _density_job(job):
    import search
    n, dens, seed = job
    _, tr, te = _scale_data("teacher", n, 4000, 5000, seed)
    pd = PackedData(tr)
    net = Circuit(n, _students([32, 16]), seed=seed, density=dens)
    p = {}
    r = search.rewrite_search(net, pd, kick_draw='shuffle', max_steps=10 ** 9, seed=seed, kick=4,
                              patience=100, max_time=60, profile=p)
    return n, dens, seed, {"train": 1 - r["best"] / len(tr),
                           "test": 1 - compute_loss(net, PackedData(te)) / len(te),
                           "scored": p.get("scored", 0) / p["steps"]}


def run_scale_density_section():
    print("\n  D. Many inputs: the default init (density 0.05) against density 3/n")
    print("     (teacher [16,8] or [32,16], 4,000 rows, student [32,16], 60 s, 2 seeds).")
    jobs = [(n, d, s) for n in (128, 256, 512) for d in (0.05, 3 / n) for s in (0, 1)]
    res = _parallel_map(_density_job, jobs, processes=12, label="runs")
    print(f"    {'inputs':>6s} {'density':>8s} {'train':>12s} {'test':>12s} {'scored/step':>12s}")
    for k in range(0, len(res), 2):
        (n, d, _, a), (_, _, _, b) = res[k], res[k + 1]
        print(f"    {n:6d} {d:8.4f} {100 * a['train']:5.1f} {100 * b['train']:5.1f}"
              f" {100 * a['test']:5.1f} {100 * b['test']:5.1f}"
              f" {a['scored']:5.1f} {b['scored']:5.1f}")
    print("     two seeds per cell. At density 0.05 a first-layer AND over 512 inputs")
    print("     starts with about 51 literals: always 0, so no neuron has a sensitivity.")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 23. Speed: sparse weight lists, bound-pruned and vectorized mask search,
#     against the Step 36 code (loaded from git), results identical
# ─────────────────────────────────────────────────────────────────────────────

SPEED_REF_COMMIT = "1bd72be"           # Step 36
_SPEED_REFS = {}


def _speed_reference(commit=None):
    """circuits.py and search.py as of `commit` (default SPEED_REF_COMMIT),
    imported as circuits_ref / search_ref (search_ref uses circuits_ref)."""
    import importlib
    import os
    import subprocess
    import sys
    import tempfile
    commit = commit or SPEED_REF_COMMIT
    if commit not in _SPEED_REFS:
        here = os.path.dirname(os.path.abspath(__file__))
        d = tempfile.mkdtemp(prefix=f"boolnet_{commit}_")
        show = lambda f: subprocess.run(["git", "-C", here, "show", f"{commit}:{f}"],
                                        check=True, capture_output=True, text=True).stdout
        tag = commit.replace("-", "_")
        cname, sname = f"circuits_{tag}", f"search_{tag}"
        with open(os.path.join(d, cname + ".py"), "w") as fh:
            fh.write(show("circuits.py"))
        with open(os.path.join(d, sname + ".py"), "w") as fh:
            fh.write(show("search.py").replace("from circuits import", f"from {cname} import"))
        sys.path.insert(0, d)
        _SPEED_REFS[commit] = (importlib.import_module(cname), importlib.import_module(sname))
    return _SPEED_REFS[commit]


def _tmin(fn, reps):
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def _ref_copy(net):
    circuits_ref, _ = _speed_reference()
    ref = circuits_ref.Circuit(net.n_inputs, net.spec, seed=0)
    ref.set_state(net.get_state())
    return ref


def _speed_point(job):
    """One Step 36 cost point: both versions from the same mid-run state."""
    import search
    _, search_ref = _speed_reference()
    axis, value = job
    n, rows, widths = 64, 2000, [32, 16]
    if axis == "rows":
        rows = value
    elif axis == "width":
        widths = [value, max(1, value // 2)]
    elif axis == "depth":
        widths = [32] * (value - 1) + [16]
    else:
        n = value
    _, tr, _ = _scale_data("teacher", n, rows, 10, 0)
    pd = PackedData(tr)
    dens = 3 / n if n >= 256 else DEFAULT_DENSITY        # Step 36 D: live start
    net = Circuit(n, _students(widths), seed=0, density=dens)
    search.rewrite_search(net, pd, kick_draw='shuffle', max_steps=30 if len(widths) > 4 else 100,
                          seed=0, kick=4, patience=100)
    ref = _ref_copy(net)
    out = {"b_old": _tmin(lambda: ref.neuron_sensitivities(pd), 5),
           "b_new": _tmin(lambda: net.neuron_sensitivities(pd), 5),
           "d_old": _tmin(lambda: ref.backward_packed(pd), 2),
           "d_new": _tmin(lambda: net.backward_packed(pd), 2)}
    loss = search.errors_mask(net, pd).bit_count()
    c_old = search_ref.rewrite_cache(ref, pd)
    c_new = search.rewrite_cache(net, pd)

    def old_masks():
        for k, j in search_ref._neurons(ref):
            search_ref.best_rewrite(ref, pd, k, j, c_old)

    def new_masks():
        c_new[4].clear()
        search.best_rewrite_step(net, pd, loss, c_new)

    out["m_old"], out["m_new"] = _tmin(old_masks, 3), _tmin(new_masks, 3)
    S = 60
    t = time.perf_counter()
    ro = search_ref.rewrite_search(ref, pd, max_steps=S, seed=1, kick=4, patience=100)
    t_old = time.perf_counter() - t
    p = {}
    t = time.perf_counter()
    rn = search.rewrite_search(net, pd, kick_draw='shuffle', max_steps=S, seed=1, kick=4, patience=100, profile=p)
    t_new = time.perf_counter() - t
    out["same"] = (net.get_state() == ref.get_state() and rn["steps"] == ro["steps"]
                   and rn["best"] == ro["best"])
    out["s_old"], out["s_new"] = t_old / rn["steps"], t_new / rn["steps"]
    for key in ("sens_s", "masks_s", "kick_s"):
        out[key] = p.get(key, 0) / t_new
    return axis, value, out


def _speed_stress(job):
    import tasks
    w, d = job
    pd = PackedData(tasks.random_rows(32, 2000, seed=0))
    net = tasks.sparse_net(32, [16] + [w] * d + [4], fanin=2, seed=0, outputs=1)
    ref = _ref_copy(net)
    return w, d, {"b_old": _tmin(lambda: ref.neuron_sensitivities(pd), 3),
                  "b_new": _tmin(lambda: net.neuron_sensitivities(pd), 3),
                  "f_old": _tmin(lambda: ref.forward_packed(pd), 3),
                  "f_new": _tmin(lambda: net.forward_packed(pd), 3),
                  "same": ref.neuron_sensitivities(pd)[0] == net.neuron_sensitivities(pd)[0]}


def _speed_identity_job(job):
    """Old and new code from the same seed: same passes, same rewrite run."""
    import search
    circuits_ref, search_ref = _speed_reference()
    name, seed = job
    if name == "monk2":
        n, spec, pd = 17, stage_chain_spec(1, 3, 4, neck=4), PackedData(load_monks(2)[0])
    elif name == "teacher":
        _, tr, _ = _scale_data("teacher", 64, 2000, 10, seed)
        n, spec, pd = 64, [('and', 32, False), ('and', 16, False)], PackedData(tr)
    else:
        _, tr, _ = _scale_data("mux", 4, 2000, 10, seed)
        n, spec, pd = 20, [('and', 32, False), ('or', 16, False), ('and', 8, False)], PackedData(tr)
    a = Circuit(n, spec, seed=seed)
    b = circuits_ref.Circuit(n, spec, seed=seed)
    ok = a.get_state() == b.get_state()
    ra = search.rewrite_search(a, pd, kick_draw='shuffle', max_steps=300, seed=seed, kick=4, patience=30)
    rb = search_ref.rewrite_search(b, pd, max_steps=300, seed=seed, kick=4, patience=30)
    ok &= a.get_state() == b.get_state() and (ra["steps"], ra["best"]) == (rb["steps"], rb["best"])
    ok &= a.neuron_sensitivities(pd)[0] == b.neuron_sensitivities(pd)[0]
    ok &= list(a.backward_packed(pd).items()) == list(b.backward_packed(pd).items())
    ok &= a.forward_packed(pd) == b.forward_packed(pd)
    return name, seed, ok


def run_speed_section():
    import search
    print("=" * 78)
    print("23. SPEED: SPARSE WEIGHT LISTS AND A FASTER MASK SEARCH (RESULTS IDENTICAL)")
    print("=" * 78)
    print(f"  Old = circuits.py / search.py at commit {SPEED_REF_COMMIT} (Step 36), loaded from git.")
    print(f"  NumPy mask scoring: {'on' if search._np is not None and search.USE_NUMPY else 'off'}.")

    print("\n  A. Identity: same seed, old and new code (300 rewrite steps, then forward,")
    print("     sensitivities and all weight derivatives on the final net)")
    jobs = [(nm, s) for nm in ("monk2", "teacher", "20-mux") for s in range(4)]
    res = _parallel_map(_speed_identity_job, jobs, processes=6, label="runs")
    for nm in ("monk2", "teacher", "20-mux"):
        oks = [ok for name, _, ok in res if name == nm]
        print(f"    {nm:8s} identical in {sum(oks)}/{len(oks)} seeds")

    print("\n  B. Speed at the Step 36 cost points (best of several repeats; one at a time)")
    axes = [("rows", [500, 2000, 8000, 32000]), ("width", [8, 16, 32, 64, 128]),
            ("depth", [2, 3, 4, 6]), ("inputs", [32, 64, 128, 256, 512])]
    jobs = [(a, v) for a, vs in axes for v in vs]
    res = _parallel_map(_speed_point, jobs, processes=1, label="points")
    print(f"    {'axis':7s} {'value':>6s} {'backward ms':>17s} {'mask search ms':>19s}"
          f" {'whole step ms':>18s} {'all derivs':>10s} {'same':>5s} {'new step: back/masks/kicks':>27s}")
    for a, v, r in res:
        print(f"    {a:7s} {v:6d} {1e3 * r['b_old']:5.2f}→{1e3 * r['b_new']:5.2f} {r['b_old'] / r['b_new']:4.1f}×"
              f" {1e3 * r['m_old']:6.2f}→{1e3 * r['m_new']:6.2f} {r['m_old'] / r['m_new']:4.1f}×"
              f" {1e3 * r['s_old']:6.2f}→{1e3 * r['s_new']:5.2f} {r['s_old'] / r['s_new']:4.1f}×"
              f" {r['d_old'] / r['d_new']:9.1f}× {str(r['same']):>5s}"
              f"   {100 * r['sens_s']:3.0f}% / {100 * r['masks_s']:3.0f}% / {100 * r['kick_s']:3.0f}%")
    print("     backward: neuron sensitivities (incl. the forward pass); mask search: choosing")
    print("     one step's rewrite from the same cache; whole step: 60 rewrite steps from the")
    print("     same state, per step (same: both runs end in the same state); all derivs: the")
    print("     full weight-derivative backward pass used by train(), tabu and annealing.")
    print("     The 256/512-input points start at density 3/n (Step 36 D) so the nets are live.")

    print("\n  C. The backward and forward passes on the Step 36 fan-out nets")
    jobs = [(w, d) for w in (8, 32, 128, 512) for d in (2, 4, 8)]
    res = _parallel_map(_speed_stress, jobs, processes=1, label="nets")
    print(f"    {'w':>4s} {'d':>2s} {'backward ms':>22s} {'forward ms':>20s} {'same':>5s}")
    for w, d, r in res:
        print(f"    {w:4d} {d:2d} {1e3 * r['b_old']:7.2f}→{1e3 * r['b_new']:6.2f} {r['b_old'] / r['b_new']:5.1f}×"
              f" {1e3 * r['f_old']:6.2f}→{1e3 * r['f_new']:5.2f} {r['f_old'] / r['f_new']:5.1f}×"
              f" {str(r['same']):>5s}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 24. Three more speedups: lazy kicks, row-restricted climbs, batched climbs
# ─────────────────────────────────────────────────────────────────────────────

STEP37_COMMIT = "aaab871"
LAZY_SEEDS_MONK = range(40)
LAZY_SEEDS_SCALE = range(10)
LAZY_CAP = 120


def _lazy_identity_job(job):
    """Step 37 code vs the new code with kick_draw='shuffle' in each
    mask_mode: same seed, same run."""
    import search
    c37, s37 = _speed_reference(STEP37_COMMIT)
    name, seed = job
    if name == "monk2":
        n, spec, pd = 17, stage_chain_spec(1, 3, 4, neck=4), PackedData(load_monks(2)[0])
    elif name == "teacher":
        _, tr, _ = _scale_data("teacher", 64, 8000, 10, seed)
        n, spec, pd = 64, [('and', 32, False), ('or', 16, False), ('and', 8, False)], PackedData(tr)
    else:
        _, tr, _ = _scale_data("mux", 4, 2000, 10, seed)
        n, spec, pd = 20, [('and', 32, False), ('and', 16, False)], PackedData(tr)
    ref = c37.Circuit(n, spec, seed=seed)
    r0 = s37.rewrite_search(ref, pd, max_steps=200, seed=seed, kick=4, patience=30)
    want = (ref.get_state(), r0["steps"], r0["best"])
    ok = {}
    for mode in ("plain", "rows", "batch"):
        net = Circuit(n, spec, seed=seed)
        r = search.rewrite_search(net, pd, kick_draw='shuffle', max_steps=200, seed=seed, kick=4, patience=30,
                                  mask_mode=mode)
        ok[mode] = (net.get_state(), r["steps"], r["best"]) == want
    return name, seed, ok


def _lazy_speed_point(job):
    import random as _random
    import search
    axis, value = job
    n, rows, widths = 64, 2000, [32, 16]
    if axis == "rows":
        rows = value
    elif axis == "width":
        widths = [value, max(1, value // 2)]
    elif axis == "depth":
        widths = [32] * (value - 1) + [16]
    else:
        n = value
    _, tr, _ = _scale_data("teacher", n, rows, 10, 0)
    pd = PackedData(tr)
    dens = 3 / n if n >= 256 else DEFAULT_DENSITY
    net = Circuit(n, _students(widths), seed=0, density=dens)
    search.rewrite_search(net, pd, kick_draw='shuffle', max_steps=30 if len(widths) > 4 else 100,
                          seed=0, kick=4, patience=100)
    st = net.get_state()
    loss = search.errors_mask(net, pd).bit_count()
    cache = search.rewrite_cache(net, pd)
    out = {}
    for mode in ("plain", "rows", "batch"):
        def f():
            cache[4].clear()
            search.best_rewrite_step(net, pd, loss, cache, None, mode)
        out[mode] = _tmin(f, 3)
    wids = list(net.all_weight_ids())
    for draw in ("shuffle", "lazy"):
        rng = _random.Random(0)

        def g():
            net.set_state(st)
            search._kick(net, rng, wids, 4, draw)
        out[draw] = _tmin(g, 5)
    for draw in ("shuffle", "lazy"):
        net.set_state(st)
        p = {}
        t = time.perf_counter()
        r = search.rewrite_search(net, pd, max_steps=100, seed=1, kick=4, patience=100,
                                  kick_draw=draw, profile=p)
        out["step_" + draw] = (time.perf_counter() - t) / r["steps"]
        out["kickshare_" + draw] = p.get("kick_s", 0) / (time.perf_counter() - t)
    return axis, value, out


def _lazy_monk_job(job):
    import search
    shape_i, draw, seed = job
    name, make = SEARCH_SHAPES[shape_i]
    train_data, test_data = load_monks(2)
    pd = PackedData(train_data)
    net = Circuit(17, make(), seed=seed)
    r = search.rewrite_search(net, pd, max_steps=30000, seed=seed, kick=4, patience=100,
                              kick_draw=draw)
    return shape_i, draw, seed, {
        "fit": r["fit"], "steps": r["steps"], "time_s": r["time_s"],
        "train": 1 - compute_loss(net, train_data) / len(train_data),
        "test": 1 - compute_loss(net, test_data) / len(test_data)}


def _lazy_scale_job(job):
    import search
    i, draw, seed = job
    name, kind, size, n_train, n_test, widths = SCALE_TASKS[i]
    n, tr, te = _scale_data(kind, size, n_train, n_test, seed)
    pd = PackedData(tr)
    net = Circuit(n, _students(widths), seed=seed)
    r = search.rewrite_search(net, pd, max_steps=10 ** 9, seed=seed, kick=4, patience=100,
                              max_time=LAZY_CAP, kick_draw=draw)
    err = search.errors_mask(net, pd).bit_count()
    return i, draw, seed, {"fit": err == 0, "train": 1 - err / len(tr), "steps": r["steps"],
                           "test": 1 - compute_loss(net, PackedData(te)) / len(te)}


def _two_prop(a, n_a, b, n_b):
    """Difference of two proportions and its standard error."""
    pa, pb = a / n_a, b / n_b
    return pb - pa, math.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)


def run_lazy_section():
    print("=" * 78)
    print("24. THREE MORE SPEEDUPS: LAZY KICKS, ROW-RESTRICTED AND BATCHED CLIMBS")
    print("=" * 78)

    print(f"\n  A. Identity with Step 37 ({STEP37_COMMIT}, from git): kick_draw='shuffle',")
    print("     each mask_mode, 200 rewrite steps from the same seed")
    jobs = [(nm, s) for nm in ("monk2", "teacher", "20-mux") for s in range(4)]
    res = _parallel_map(_lazy_identity_job, jobs, processes=6, label="runs")
    for mode in ("plain", "rows", "batch"):
        print(f"    mask_mode={mode:5s}: identical in {sum(r[2][mode] for r in res)}/{len(res)} runs")

    print("\n  B. Speed at the Step 36 cost points (one at a time). Mask search: one step's")
    print("     choice from the same cache. Kick: one kick of 4 flips. Step: 100 rewrite")
    print("     steps from the same state, per step (lazy kicks: a different trajectory).")
    axes = [("rows", [500, 2000, 8000, 32000]), ("width", [8, 32, 128]),
            ("depth", [2, 6]), ("inputs", [128, 512])]
    jobs = [(a, v) for a, vs in axes for v in vs]
    res = _parallel_map(_lazy_speed_point, jobs, processes=1, label="points")
    print(f"    {'axis':7s} {'value':>6s} {'mask ms: plain':>15s} {'rows':>12s} {'batch':>12s}"
          f" {'kick ms: shuffle':>17s} {'lazy':>12s} {'step ms: shuffle':>17s} {'lazy':>12s}"
          f" {'kick share':>11s}")
    for a, v, r in res:
        print(f"    {a:7s} {v:6d} {1e3 * r['plain']:15.2f}"
              f" {1e3 * r['rows']:6.2f} {r['plain'] / r['rows']:4.1f}×"
              f" {1e3 * r['batch']:6.2f} {r['plain'] / r['batch']:4.1f}×"
              f" {1e3 * r['shuffle']:17.2f} {1e3 * r['lazy']:6.3f} {r['shuffle'] / r['lazy']:4.0f}×"
              f" {1e3 * r['step_shuffle']:17.2f} {1e3 * r['step_lazy']:6.2f}"
              f" {r['step_shuffle'] / r['step_lazy']:4.1f}×"
              f" {100 * r['kickshare_shuffle']:4.0f}%→{100 * r['kickshare_lazy']:2.0f}%")

    print(f"\n  C. Do lazy kicks change accuracy? MONK-2, Step 35 shapes and settings")
    print(f"     (30k rewrite steps, kick 4, patience 100), {len(LAZY_SEEDS_MONK)} seeds per shape:")
    print("     equal step budgets, so only the kicks' random draws differ.")
    jobs = [(i, d, s) for i in range(len(SEARCH_SHAPES)) for d in ("shuffle", "lazy")
            for s in LAZY_SEEDS_MONK]
    res = _parallel_map(_lazy_monk_job, jobs, label="runs")
    by = {}
    for i, d, s, r in res:
        by.setdefault((i, d), []).append(r)
    print(f"    {'shape':28s} {'fits: shuffle':>13s} {'lazy':>6s} {'test: shuffle':>16s} {'lazy':>13s}"
          f" {'s/run: shuffle':>15s} {'lazy':>6s}")
    tot = {"shuffle": [0, 0], "lazy": [0, 0]}
    tests = {"shuffle": [], "lazy": []}
    for i, (name, _) in enumerate(SEARCH_SHAPES):
        a, b = by[(i, "shuffle")], by[(i, "lazy")]
        ta, sa = _mean_se([r["test"] for r in a])
        tb, sb = _mean_se([r["test"] for r in b])
        for d, rs in (("shuffle", a), ("lazy", b)):
            tot[d][0] += sum(r["fit"] for r in rs)
            tot[d][1] += len(rs)
            tests[d] += [r["test"] for r in rs]
        print(f"    {name:28s} {sum(r['fit'] for r in a):7d}/{len(a)} {sum(r['fit'] for r in b):3d}/{len(b)}"
              f" {100 * ta:9.1f} ± {100 * sa:3.1f} {100 * tb:6.1f} ± {100 * sb:3.1f}"
              f" {sum(r['time_s'] for r in a) / len(a):15.1f} {sum(r['time_s'] for r in b) / len(b):6.1f}")
    dfit, sefit = _two_prop(tot["shuffle"][0], tot["shuffle"][1], tot["lazy"][0], tot["lazy"][1])
    ta, sa = _mean_se(tests["shuffle"])
    tb, sb = _mean_se(tests["lazy"])
    print(f"    all shapes: fits {tot['shuffle'][0]}/{tot['shuffle'][1]} vs {tot['lazy'][0]}/{tot['lazy'][1]}"
          f" (lazy − shuffle = {100 * dfit:+.1f} ± {100 * sefit:.1f} points);"
          f" test {100 * ta:.1f} vs {100 * tb:.1f} ({100 * (tb - ta):+.1f} ± {100 * math.hypot(sa, sb):.1f})")

    print(f"\n  D. The Step 36 tasks at equal wall time ({LAZY_CAP} s cap), {len(LAZY_SEEDS_SCALE)} seeds")
    jobs = [(i, d, s) for i in range(len(SCALE_TASKS)) for d in ("shuffle", "lazy")
            for s in LAZY_SEEDS_SCALE]
    jobs.sort(key=lambda j: SCALE_TASKS[j[0]][3], reverse=True)
    res = _parallel_map(_lazy_scale_job, jobs, label="runs")
    by = {}
    for i, d, s, r in res:
        by.setdefault((i, d), []).append(r)
    print(f"    {'task':24s} {'rows':>6s} {'student':>9s} {'fits: shuffle':>13s} {'lazy':>6s}"
          f" {'test: shuffle':>16s} {'lazy':>13s} {'steps: shuffle':>15s} {'lazy':>8s}")
    tot = {"shuffle": [0, 0], "lazy": [0, 0]}
    diffs = []
    for i, (name, kind, size, n_train, n_test, widths) in enumerate(SCALE_TASKS):
        a, b = by[(i, "shuffle")], by[(i, "lazy")]
        ta, sa = _mean_se([r["test"] for r in a])
        tb, sb = _mean_se([r["test"] for r in b])
        diffs.append((tb - ta, math.hypot(sa, sb)))
        for d, rs in (("shuffle", a), ("lazy", b)):
            tot[d][0] += sum(r["fit"] for r in rs)
            tot[d][1] += len(rs)
        ms = lambda rs: sorted(r["steps"] for r in rs)[len(rs) // 2]
        print(f"    {name:24s} {n_train:6d} {str(widths):>9s} {sum(r['fit'] for r in a):7d}/{len(a)}"
              f" {sum(r['fit'] for r in b):3d}/{len(b)}"
              f" {100 * ta:9.1f} ± {100 * sa:3.1f} {100 * tb:6.1f} ± {100 * sb:3.1f}"
              f" {ms(a):15d} {ms(b):8d}")
    dfit, sefit = _two_prop(tot["shuffle"][0], tot["shuffle"][1], tot["lazy"][0], tot["lazy"][1])
    print(f"    all tasks: fits {tot['shuffle'][0]}/{tot['shuffle'][1]} vs {tot['lazy'][0]}/{tot['lazy'][1]}"
          f" (lazy − shuffle = {100 * dfit:+.1f} ± {100 * sefit:.1f} points); tasks where test differs")
    print(f"    by more than 2 standard errors: {sum(abs(d) > 2 * se for d, se in diffs if se > 0)}"
          f" of {len(diffs)}. steps: median per run (fits stop early).")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 25. Why rewrites slow down past 128 inputs: a diagnosis
# ─────────────────────────────────────────────────────────────────────────────

STALL_CHECKPOINTS = (30, 60, 120, 240, 480)


def _stall_curve_job(job):
    """Learning curve of one rewrite run: best train accuracy at checkpoints."""
    import search
    import tasks
    n, tw, seed = job
    tr, te, _ = tasks.teacher_task(n, tw, 4000, 5000, seed=seed)
    pd = PackedData(tr)
    net = Circuit(n, _students([32, 16]), seed=seed)
    trace, p = [], {}
    r = search.rewrite_search(net, pd, max_steps=10 ** 9, seed=seed, kick=4, patience=100,
                              max_time=STALL_CHECKPOINTS[-1], trace=trace, profile=p)
    curve = []
    for c in STALL_CHECKPOINTS:
        b = [t for t in trace if t[0] <= c]
        curve.append(1 - (b[-1][2] if b else len(tr)) / len(tr))
    gains = [a[2] - b[2] for a, b in zip(trace, trace[1:])]
    return n, str(tw), seed, {
        "curve": curve, "test": 1 - compute_loss(net, PackedData(te)) / len(te),
        "steps": r["steps"], "last": trace[-1][0] if trace else 0.0,
        "kicks": p.get("kicks", 0) / max(1, r["steps"]),
        "gain": sum(gains) / len(gains) if gains else 0.0}


def _stall_state_job(job):
    """Run 240 s, then measure the final state: live neurons, blind rows,
    teacher terms, and multi-start climbs."""
    import search
    import tasks
    n, tw, seed = job
    tr, _, teacher = tasks.teacher_task(n, tw, 4000, 10, seed=seed)
    pd = PackedData(tr)
    net0 = Circuit(n, _students([32, 16]), seed=seed)
    live0 = sum(1 for l in net0.neuron_sensitivities(pd)[0] for s in l if s)
    net = Circuit(n, _students([32, 16]), seed=seed)
    search.rewrite_search(net, pd, max_steps=10 ** 9, seed=seed, kick=4, patience=100,
                          max_time=240)
    sens, aug, outs = net.neuron_sensitivities(pd)
    y = net.forward_packed(pd)
    wrong = y ^ pd.y_mask
    cover = 0
    for l in sens:
        for s in l:
            cover |= s
    loss = wrong.bit_count()
    # every layer-0 neuron rewritten to every teacher term
    T = teacher.layers[0]
    terms = [set(T.reqs()[j]) for j in range(T.output_width)]
    st = net.get_state()
    t_best = loss
    for j in range(net.layer_widths[0]):
        for t in terms:
            search._apply_mask(net, 0, j, t)
            t_best = min(t_best, search.errors_mask(net, pd).bit_count())
            net.set_state(st)
    # climbs from every single literal, every neuron
    cache = search.rewrite_cache(net, pd)
    m_best, m_neurons = loss, 0
    for k, j in search._neurons(net):
        if k == 'out':
            continue
        res = search.best_rewrite(net, pd, k, j, cache, multistart=True)
        if res is not None and res[0] < loss:
            m_neurons += 1
            m_best = min(m_best, res[0])
    return n, str(tw), seed, {
        "live0": live0, "loss": loss, "blind": (wrong & ~cover).bit_count(),
        "teacher_best": t_best, "multi_best": m_best, "multi_neurons": m_neurons}


STALL_FIXES = [
    ("plain climbs", {}),
    ("live init (density 3/n)", {"init": True}),
    ("multi-start, all literals", {"multistart": True}),
    ("multi-start, top 4", {"multistart": 4}),
    ("live init + top 4", {"init": True, "multistart": 4}),
    ("multi-start at restarts", {"multistart": "restart"}),
    ("live init + at restarts", {"init": True, "multistart": "restart"}),
]


def _stall_fix_job(job):
    import search
    import tasks
    n, tw, rows, fi, seed = job
    _, opts = STALL_FIXES[fi]
    tr, te, _ = tasks.teacher_task(n, tw, rows, 5000, seed=seed)
    pd = PackedData(tr)
    dens = 3 / n if opts.get("init") else DEFAULT_DENSITY
    net = Circuit(n, _students([32, 16]), seed=seed, density=dens)
    p = {}
    r = search.rewrite_search(net, pd, max_steps=10 ** 9, seed=seed, kick=4, patience=100,
                              max_time=240, multistart=opts.get("multistart", False), profile=p)
    err = search.errors_mask(net, pd).bit_count()
    return (n, str(tw), rows, fi), seed, {
        "fit": err == 0, "train": 1 - err / len(tr),
        "test": 1 - compute_loss(net, PackedData(te)) / len(te), "steps": r["steps"],
        "ms": p.get("multistart_steps", 0), "mh": p.get("multistart_hits", 0)}


def run_stall_section():
    print("=" * 78)
    print("25. WHY REWRITES SLOW DOWN PAST 128 INPUTS: A DIAGNOSIS")
    print("=" * 78)
    print("  Student [32,16] (all AND), 4,000 training rows of a random teacher, 5,000 test")
    print("  rows; rewrites with lazy kicks (kick 4, patience 100).")

    print(f"\n  A. Inputs × teacher size: best train accuracy over time (4 seeds, "
          f"{STALL_CHECKPOINTS[-1]} s)")
    jobs = [(n, tw, s) for n in (64, 128, 256) for tw in ([16, 8], [32, 16]) for s in range(4)]
    res = _parallel_map(_stall_curve_job, jobs, label="runs")
    by = {}
    for n, tw, s, r in res:
        by.setdefault((n, tw), []).append(r)
    print(f"    {'inputs':>6s} {'teacher':>8s}  " + " ".join(f"{c:>5d}s" for c in STALL_CHECKPOINTS)
          + f" {'test':>6s} {'steps':>7s} {'kicks':>6s} {'last gain':>10s} {'errors/gain':>11s}")
    for (n, tw), rs in by.items():
        k = len(rs)
        cur = [sum(r["curve"][i] for r in rs) / k for i in range(len(STALL_CHECKPOINTS))]
        print(f"    {n:6d} {tw:>8s}  " + " ".join(f"{100 * c:6.1f}" for c in cur)
              + f" {100 * sum(r['test'] for r in rs) / k:6.1f} {sum(r['steps'] for r in rs) / k:7.0f}"
              + f" {100 * sum(r['kicks'] for r in rs) / k:5.0f}% {sum(r['last'] for r in rs) / k:9.0f}s"
              + f" {sum(r['gain'] for r in rs) / k:11.2f}")
    print("     kicks: share of steps with no improving rewrite; last gain: when the run last")
    print("     improved (mean); errors/gain: mean errors removed per improvement.")

    print("\n  B. The state after 240 s (4 seeds): is anything wrong with it?")
    jobs = [(n, tw, s) for n, tw in ((64, [32, 16]), (128, [32, 16]), (256, [16, 8]),
                                     (256, [32, 16])) for s in range(4)]
    res = _parallel_map(_stall_state_job, jobs, label="runs")
    print(f"    {'inputs':>6s} {'teacher':>8s} {'seed':>4s} {'live at init':>12s} {'errors':>7s}"
          f" {'blind':>6s} {'teacher term':>13s} {'multi-start':>12s} {'neurons':>8s}")
    for n, tw, s, r in res:
        print(f"    {n:6d} {tw:>8s} {s:4d} {r['live0']:12d} {r['loss']:7d} {r['blind']:6d}"
              f" {r['teacher_best']:13d} {r['multi_best']:12d} {r['multi_neurons']:8d}")
    print("     live at init: neurons with a nonzero sensitivity at the start (of 48); blind:")
    print("     wrong rows no single neuron decides (no one-neuron rewrite can fix them);")
    print("     teacher term: best errors after setting one layer-0 neuron to one of the")
    print("     teacher's own terms; multi-start: best errors after one rewrite climbed from")
    print("     every single literal too (the plain climb found none below 'errors'), and")
    print("     in how many neurons it found one.")

    print("\n  C. Cheap fixes, 240 s, 8 seeds each")
    tasks_ = [(128, [32, 16], 4000), (256, [16, 8], 4000)]
    jobs = [(n, tw, rows, fi, s) for n, tw, rows in tasks_ for fi in range(len(STALL_FIXES))
            for s in range(8)]
    jobs += [(256, [32, 16], 4000, fi, s) for fi in (0, 1, 5, 6) for s in range(8)]
    jobs += [(128, [32, 16], 16000, 0, s) for s in range(8)]
    res = _parallel_map(_stall_fix_job, jobs, label="runs")
    by = {}
    for key, s, r in res:
        by.setdefault(key, []).append(r)
    print(f"    {'task':24s} {'variant':28s} {'fits':>5s} {'train':>12s} {'test':>12s}"
          f" {'steps':>7s} {'multi-start hits':>17s}")
    for key, rs in by.items():
        n, tw, rows, fi = key
        tr, trs = _mean_se([r["train"] for r in rs])
        te, tes = _mean_se([r["test"] for r in rs])
        ms = sum(r["ms"] for r in rs)
        hits = f"{sum(r['mh'] for r in rs)}/{ms}" if ms else "—"
        print(f"    {f'{n} in, {tw}, {rows} rows':24s} {STALL_FIXES[fi][0]:28s}"
              f" {sum(r['fit'] for r in rs):2d}/{len(rs)}"
              f" {100 * tr:5.1f} ± {100 * trs:3.1f} {100 * te:5.1f} ± {100 * tes:3.1f}"
              f" {sum(r['steps'] for r in rs) / len(rs):7.0f} {hits:>17s}")
    print("     multi-start hits: stuck steps where the extra climbs found an improving")
    print("     rewrite, of all stuck steps where they ran.")
    print("    Paired by seed against plain climbs (same data, teacher and, without the live")
    print("    init, same start): change in points, seeds better / worse on test")
    for key, rs in by.items():
        n, tw, rows, fi = key
        ref = by.get((n, tw, rows, 0))
        if fi == 0 or ref is None:
            continue
        dtr, dtrs = _mean_se([a["train"] - b["train"] for a, b in zip(rs, ref)])
        dte = [a["test"] - b["test"] for a, b in zip(rs, ref)]
        m, se = _mean_se(dte)
        print(f"    {f'{n} in, {tw}, {rows} rows':24s} {STALL_FIXES[fi][0]:28s}"
              f" train {100 * dtr:+5.1f} ± {100 * dtrs:3.1f}  test {100 * m:+5.1f} ± {100 * se:3.1f}"
              f"  {sum(d > 0 for d in dte)} / {sum(d < 0 for d in dte)}")
    print()



# ─────────────────────────────────────────────────────────────────────────────
# 26. Multi-neuron rewrites: two neurons of a layer together (README Step 40)
# ─────────────────────────────────────────────────────────────────────────────

JOINT_GATE_TASKS = [(64, [32, 16]), (128, [32, 16]), (256, [16, 8]), (256, [32, 16])]
JOINT_GATE_STEPS = 8000          # a step budget, so the end states reproduce
JOINT_GATE_MIN_HITS = 8          # go: pairs improve at least this many stuck states
JOINT_GATE_MAX_COST = 20         # ... at most this many plain steps per pair step


def _tmin_fresh(make, fn, reps=3):
    """Best time of fn(x) over reps, each on a fresh x = make() (untimed)."""
    best, out = float("inf"), None
    for _ in range(reps):
        x = make()
        t = time.perf_counter()
        out = fn(x)
        best = min(best, time.perf_counter() - t)
    return best, out


def _joint_measure(net, pd):
    """One state: the plain step, a multi-start step and the pair step, each
    timed on its own fresh StepInput."""
    import search
    rc = lambda: search.rewrite_cache(net, pd)
    t_back, r0 = _tmin_fresh(lambda: None, lambda _: rc())
    loss = (r0.base ^ r0.y).bit_count()
    t_plain, plain = _tmin_fresh(rc, lambda c: search.best_update(c, loss))
    t_multi, multi = _tmin_fresh(rc, lambda c: search.best_update(c, loss, multistart=True), 1)
    p8 = {}
    t_pair8, pair8 = _tmin_fresh(rc, lambda c: search._pair_step(c, loss, search.JointOpts(),
                                                                   p8 if not p8 else None))
    pu = {}
    t_pairu, pairu = _tmin_fresh(rc, lambda c: search._pair_step(
        c, loss, search.JointOpts(budget=10 ** 9), pu if not pu else None), 1)
    pa = {}                          # every sensitive neuron, every pair
    t_paira, paira = _tmin_fresh(rc, lambda c: search._pair_step(
        c, loss, search.JointOpts(pool=10 ** 9, budget=10 ** 9), pa), 1)
    nl = lambda rw: loss if rw is None else rw.new_loss
    return {"errors": loss, "plain": nl(plain), "multi": nl(multi), "pair8": nl(pair8),
            "pair": nl(pairu), "pair_edits": 0 if pairu is None else len(pairu.edits),
            "pair8_edits": 0 if pair8 is None else len(pair8.edits),
            "ms_back": 1000 * t_back, "ms_plain": 1000 * (t_back + t_plain),
            "ms_multi": 1000 * t_multi, "ms_pair8": 1000 * t_pair8, "ms_pair": 1000 * t_pairu,
            "pair_all": nl(paira), "pair_all_edits": 0 if paira is None else len(paira.edits),
            "ms_pair_all": 1000 * t_paira, "traced_all": pa.get("pairs_traced", 0),
            "searched_all": pa.get("pairs_searched", 0),
            "traced": pu.get("pairs_traced", 0), "skipped": pu.get("pairs_skipped", 0),
            "searched": pu.get("pairs_searched", 0), "searched8": p8.get("pairs_searched", 0)}


def _joint_state_job(job):
    import search
    import tasks
    kind, n, tw, seed = job
    if kind == "teacher":
        tr, _, _ = tasks.teacher_task(n, tw, 4000, 10, seed=seed)
        pd = PackedData(tr)
        net = Circuit(n, _students([32, 16]), seed=seed)
        search.rewrite_search(net, pd, max_steps=JOINT_GATE_STEPS, seed=seed, kick=4, patience=100)
    else:
        pd = PackedData(load_monks(2)[0])
        net = Circuit(17, SEARCH_SHAPES[5][1](), seed=seed)
        search.rewrite_search(net, pd, max_steps=30000, seed=seed, kick=4, patience=100)
        if search.errors_mask(net, pd) == 0:
            return job, None
    return job, _joint_measure(net, pd)


JOINT_TUNE = [None] + [(t, p, b) for t in ("stuck", "restart", "always")
                       for p in (4, 8) for b in (4, 16)]
JOINT_TUNE_TASKS = [("MONK-2 shared [8,4,4]", 60), ("teacher 128 in [32,16]", 120)]
JOINT_TUNE_SEEDS = range(100, 104)


def _joint_gate_summary(res):
    """Gate 0's counts over the teacher states where the plain step finds
    nothing: `hits` = improved by a pair rewrite that changes two neurons
    (a one-edit result is a single mask the plain climb missed, counted in
    `hits_any` only); `hits8`, `hits8_any` the same at budget 8; `cost` =
    mean (plain + pair step at budget 8) / plain step over all teacher
    states, `cost_max` its max; `go` per the plan's thresholds."""
    g = {"stuck": 0, "hits": 0, "hits_any": 0, "hits8": 0, "hits8_any": 0}
    ratios = []
    for (kind, *_), r in res:
        if kind != "teacher" or r is None:
            continue
        ratios.append((r["ms_plain"] + r["ms_pair8"]) / r["ms_plain"])
        if r["plain"] < r["errors"]:
            continue
        g["stuck"] += 1
        better, better8 = r["pair"] < r["errors"], r["pair8"] < r["errors"]
        g["hits_any"] += better
        g["hits"] += better and r["pair_edits"] >= 2
        g["hits8_any"] += better8
        g["hits8"] += better8 and r["pair8_edits"] >= 2
    g["cost"] = sum(ratios) / len(ratios) if ratios else 0.0
    g["cost_max"] = max(ratios, default=0.0)
    g["go"] = g["hits"] >= JOINT_GATE_MIN_HITS and g["cost"] <= JOINT_GATE_MAX_COST
    return g


def _joint_tune_scores(by, n_tasks, n_cfg):
    """{config: mean over tasks of (mean errors / plain's mean errors)}; on a
    task where plain fits every seed, a config scores 1 if it does too and
    infinity otherwise."""
    scores = {}
    for ci in range(n_cfg):
        ratio = []
        for ti in range(n_tasks):
            m = sum(r["errors"] for r in by[(ti, ci)]) / len(by[(ti, ci)])
            base = sum(r["errors"] for r in by[(ti, 0)]) / len(by[(ti, 0)])
            ratio.append(m / base if base else (1.0 if m == 0 else float("inf")))
        scores[ci] = sum(ratio) / len(ratio)
    return scores


def _joint_tune_job(job):
    import search
    import tasks
    ti, ci, seed = job
    cfg = JOINT_TUNE[ci]
    if ti == 0:
        pd = PackedData(load_monks(2)[0])
        net = Circuit(17, SEARCH_SHAPES[5][1](), seed=seed)
    else:
        tr, _, _ = tasks.teacher_task(128, [32, 16], 4000, 10, seed=seed)
        pd = PackedData(tr)
        net = Circuit(128, _students([32, 16]), seed=seed)
    kw = {} if cfg is None else {"joint": cfg[0], "joint_pool": cfg[1], "joint_budget": cfg[2]}
    p = {}
    r = search.rewrite_search(net, pd, max_steps=10 ** 9, seed=seed, kick=4, patience=100,
                              max_time=JOINT_TUNE_TASKS[ti][1], profile=p, **kw)
    return ti, ci, seed, {"errors": search.errors_mask(net, pd).bit_count(), "steps": r["steps"],
                          "pair_steps": p.get("pair_steps", 0), "pair_hits": p.get("pair_hits", 0),
                          "pair_s": p.get("pair_s", 0.0)}


def _joint_cfg_name(cfg):
    return "plain (no pairs)" if cfg is None else f"{cfg[0]:7s} pool {cfg[1]} budget {cfg[2]:2d}"


def run_joint_section(parts="AB"):
    print("=" * 78)
    print("26. MULTI-NEURON REWRITES: TWO NEURONS OF A LAYER TOGETHER")
    print("=" * 78)
    if "A" in parts:
        print(f"\n  A. Gate 0: end states of {JOINT_GATE_STEPS}-step rewrite runs (teachers, student")
        print("     [32,16], 4,000 rows, 4 seeds) and of 30k-step MONK-2 shared [8,4,4] runs that")
        print("     did not fit (seeds 0-7). Per state: best errors after one plain step, one")
        print("     multi-start step (every single literal) and one pair step (pool 6, all pairs;")
        print("     'b8': budget 8). ms: plain = backward + single climbs; the others on top.")
        jobs = [("teacher", n, tw, s) for n, tw in JOINT_GATE_TASKS for s in range(4)]
        jobs += [("monk", 17, None, s) for s in range(8)]
        res = _parallel_map(_joint_state_job, jobs, processes=8, label="runs")
        stuck = [r for (kind, *_), r in res
                 if kind == "teacher" and r is not None and r["plain"] >= r["errors"]]
        print(f"    {'task':24s} {'seed':>4s} {'errors':>6s} {'plain':>6s} {'multi':>6s}"
              f" {'pair':>6s} {'b8':>5s} {'edits':>5s} {'ms plain':>8s} {'multi':>7s} {'pair':>7s}"
              f" {'b8':>6s} {'traced':>6s} {'skip':>4s} {'srch':>4s} {'srch8':>5s}")
        for (kind, n, tw, s), r in res:
            name = f"teacher {n} in {tw}" if kind == "teacher" else "MONK-2 shared [8,4,4]"
            if r is None:
                print(f"    {name:24s} {s:4d}  fit — no state")
                continue
            print(f"    {name:24s} {s:4d} {r['errors']:6d} {r['plain']:6d} {r['multi']:6d}"
                  f" {r['pair']:6d} {r['pair8']:5d} {r['pair_edits']:5d} {r['ms_plain']:8.1f}"
                  f" {r['ms_multi']:7.1f} {r['ms_pair']:7.1f} {r['ms_pair8']:6.1f}"
                  f" {r['traced']:6d} {r['skipped']:4d} {r['searched']:4d} {r['searched8']:5d}")
        g = _joint_gate_summary(res)
        print(f"    pairs improved {g['hits']} of {g['stuck']} states where the plain step found"
              f" nothing ({g['hits8']} with budget 8); pair step / plain step = {g['cost']:.1f}×"
              f" (mean over the teacher states; max {g['cost_max']:.1f}×)")
        print(f"     counting two-neuron rewrites only; with one-edit results (a single mask the")
        print(f"     plain climb missed, found via the pair search): {g['hits_any']}"
              f" ({g['hits8_any']} with budget 8). Times: Python path (no NumPy), 8 runs in parallel.")
        print("    every sensitive neuron in the pool, all pairs ('edits': neurons changed):")
        print(f"    {'task':24s} {'seed':>4s} {'errors':>6s} {'pair':>6s} {'edits':>5s}"
              f" {'traced':>6s} {'srch':>5s} {'ms':>8s}")
        for (kind, n, tw, s), r in res:
            if r is not None:
                name = f"teacher {n} in {tw}" if kind == "teacher" else "MONK-2 shared [8,4,4]"
                print(f"    {name:24s} {s:4d} {r['errors']:6d} {r['pair_all']:6d}"
                      f" {r['pair_all_edits']:5d} {r['traced_all']:6d} {r['searched_all']:5d}"
                      f" {r['ms_pair_all']:8.1f}")
        print(f"    full pool: the best pair result improves and changes two neurons in"
              f" {sum(r['pair_all'] < r['errors'] and r['pair_all_edits'] >= 2 for r in stuck)}"
              f" of {len(stuck)} teacher states, one neuron in"
              f" {sum(r['pair_all'] < r['errors'] and r['pair_all_edits'] == 1 for r in stuck)};"
              f" multi-start singles in {sum(r['multi'] < r['errors'] for r in stuck)}")
        print(f"    gate (≥ {JOINT_GATE_MIN_HITS} states, ≤ {JOINT_GATE_MAX_COST}×): "
              + ("GO" if g["go"] else "NO GO"))
    if "B" in parts:
        print(f"\n  B. Tuning on seeds {JOINT_TUNE_SEEDS[0]}-{JOINT_TUNE_SEEDS[-1]}: best train errors at"
              " equal wall time (16 runs in parallel)")
        jobs = [(ti, ci, s) for ti in range(len(JOINT_TUNE_TASKS)) for ci in range(len(JOINT_TUNE))
                for s in JOINT_TUNE_SEEDS]
        jobs.sort(key=lambda j: -j[0])
        res = _parallel_map(_joint_tune_job, jobs, processes=16, label="runs")
        by = {}
        for ti, ci, s, r in res:
            by.setdefault((ti, ci), []).append(r)
        head = "".join(f" {f'{nm} ({cap} s)':>36s}" for nm, cap in JOINT_TUNE_TASKS)
        print(f"    {'variant':28s}{head} {'score':>6s}")
        print(f"    {'':28s}" + f" {'errors':>14s} {'steps':>7s} {'pair hits':>13s}" * 2)
        scores = _joint_tune_scores(by, len(JOINT_TUNE_TASKS), len(JOINT_TUNE))
        for ci, cfg in enumerate(JOINT_TUNE):
            row = ""
            for ti in range(len(JOINT_TUNE_TASKS)):
                rs = by[(ti, ci)]
                m, se = _mean_se([r["errors"] for r in rs])
                hits = f"{sum(r['pair_hits'] for r in rs)}/{sum(r['pair_steps'] for r in rs)}"
                row += f" {m:7.1f} ± {se:4.1f} {sum(r['steps'] for r in rs) / len(rs):7.0f} {hits:>13s}"
            print(f"    {_joint_cfg_name(cfg):28s}{row} {scores[ci]:6.3f}")
        print("     score: mean over the two tasks of (mean errors / plain's mean errors);")
        print("     pair hits: pair updates applied / pair steps run.")
        best = min((ci for ci in scores if ci), key=lambda ci: (scores[ci], ci))
        print(f"    chosen: {_joint_cfg_name(JOINT_TUNE[best])} (score {scores[best]:.3f})")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# 27. Swap moves in the greedy climb (README Step 41)
# ─────────────────────────────────────────────────────────────────────────────

# Everything below was fixed before the first run.
SWAP_KNOWN_SEEDS = range(4)      # Step 40's states: seen before, they check the build
SWAP_KNOWN = {                   # (inputs, teacher): [(errors, after one step with swaps)]
    (64, (32, 16)): [(125, 124), (234, 234), (74, 74), (190, 190)],
    (128, (32, 16)): [(280, 280), (359, 359), (562, 559), (439, 439)],
    (256, (16, 8)): [(432, 401), (362, 362), (261, 261), (469, 467)],
    (256, (32, 16)): [(505, 501), (676, 674), (215, 208), (587, 586)],
}
SWAP_FRESH_SEEDS = range(4, 8)   # A: the states the rule is judged on
SWAP_MIN_HITS = 8                # go: swaps beat the plain step on at least this many
SWAP_MAX_COST = 2.0              # ... at a mean cost of at most this many plain steps
SWAP_TASKS = [(128, [32, 16]), (256, [16, 8]), (256, [32, 16])]      # Step 39 C
SWAP_SECS = 240
SWAP_VERSIONS = [None, "always", "stuck"]
SWAP_TUNE_SEEDS = range(100, 104)
SWAP_JUDGE_SEEDS = range(200, 216)
SWAP_JUDGED = None               # C: the version B chose (set after B, before C)
SWAP_PROCESSES = 8


def _pin_worker(cpus):
    import os
    os.sched_setaffinity(0, {cpus.get()})


def _pinned_map(fn, jobs, label="runs"):
    """_parallel_map with each of SWAP_PROCESSES workers pinned to a physical
    core of its own (the fastest ones), so that everything one job times or
    compares runs on the same core. Where that isn't possible: unpinned."""
    import os
    import sys
    from multiprocessing import Pool, Queue
    try:
        cores = {}
        for c in sorted(os.sched_getaffinity(0)):
            d = f"/sys/devices/system/cpu/cpu{c}/"
            sib = open(d + "topology/thread_siblings_list").read()
            cores.setdefault(sib, (-int(open(d + "cpufreq/cpuinfo_max_freq").read()), c))
        cpus = [c for _, c in sorted(cores.values())[:SWAP_PROCESSES]]
    except (OSError, AttributeError):
        cpus = []
    if len(cpus) < SWAP_PROCESSES:
        return _parallel_map(fn, jobs, SWAP_PROCESSES, label)
    q = Queue()
    for c in cpus:
        q.put(c)
    out, t0 = [None] * len(jobs), time.perf_counter()
    with Pool(SWAP_PROCESSES, _pin_worker, (q,)) as pool:
        todo = [(fn, i, j) for i, j in enumerate(jobs)]
        for done, (i, r) in enumerate(pool.imap_unordered(_indexed, todo), 1):
            out[i] = r
            print(f"\r    [{done}/{len(jobs)} {label}, {time.perf_counter() - t0:5.0f}s]",
                  end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return out


def _drop_reclimb(lits, req1, req0, full, is_and, current, forbid, arr):
    """(mask, score): from the better of the two plain ends, take each
    literal out in turn, ban it and let the plain climb run on; keep the best
    result (ties: the lowest literal) and repeat while that helps. A banned
    literal is replaced by the constant that changes nothing, so the climb
    never adds it."""
    import search
    mask, sc = search._best_mask(lits, req1, req0, full, is_and, current, forbid, arr)
    lits = list(lits)
    const = full if is_and else 0
    if arr is not None:
        arr = arr.copy()
        row = search._np.frombuffer(const.to_bytes(arr.shape[1] * 8, "little"),
                                    dtype=search._np.uint64)
    while True:
        best = None
        for p in sorted(mask):
            keep, lits[p] = lits[p], const
            if arr is not None:
                keep_row = arr[p].copy()
                arr[p] = row
            m, s = search._best_mask(lits, req1, req0, full, is_and, current, forbid, arr,
                                     only_from=[mask - {p}])
            lits[p] = keep
            if arr is not None:
                arr[p] = keep_row
            if best is None or s > best[1]:
                best = (m, s)
        if best is None or best[1] <= sc:
            return mask, sc
        mask, sc = best


def _drop_step(step_in, loss):
    """The lowest errors after one step of drop-and-re-climb rewrites (loss if
    none improves), searching neurons in bound order as best_update does."""
    import search
    full, wrong = step_in.full, step_in.base ^ step_in.y
    neurons = [(k, j) for k, sk in enumerate(step_in.sens) for j, c in enumerate(sk) if c]
    order = sorted([((wrong & ~step_in.sens[k][j]).bit_count(), i, k, j)
                    for i, (k, j) in enumerate(neurons)] + [(0, len(neurons), "out", None)])
    best = loss
    for lb, _, k, j in order:
        if lb >= best:
            break
        lits, cur, sens, is_and, mask, forbid = search._neuron_job(step_in, k, j)
        arr = search._literal_array(step_in, k, lits, full.bit_length())
        want = (cur ^ wrong) & full
        _, sc = _drop_reclimb(lits, sens & want, sens & ~want & full, full, is_and, mask,
                              forbid, arr)
        best = min(best, lb + sens.bit_count() - sc)
    return best


def _swap_state_job(job):
    """An 8,000-step end state (as in Step 40): the errors after one step of
    each kind, and what the whole step costs (ms, backward pass included),
    with NumPy scoring and on the Python path."""
    import search
    import tasks
    n, tw, seed, full_multi = job
    pd = PackedData(tasks.teacher_task(n, tw, 4000, 10, seed=seed)[0])
    net = Circuit(n, _students([32, 16]), seed=seed)
    search.rewrite_search(net, pd, max_steps=JOINT_GATE_STEPS, seed=seed, kick=4, patience=100)
    rc = lambda: search.rewrite_cache(net, pd)
    t_back, r0 = _tmin_fresh(lambda: None, lambda _: rc(), 5)
    loss = (r0.base ^ r0.y).bit_count()

    def step(**kw):
        def run(c):
            rw = search.best_update(c, loss, **kw)
            return loss if rw is None else rw.new_loss
        return run
    kinds = {"plain": (step(), 5), "swaps": (step(swaps=True), 5),
             "drop": (lambda c: _drop_step(c, loss), 3), "top4": (step(multistart=4), 3)}
    if full_multi:
        kinds["multi"] = (step(multistart=True), 1)
    res = {"errors": loss}
    use = search.USE_NUMPY
    for path, on in (("np", True), ("py", False)):
        search.USE_NUMPY = on
        for name, (fn, reps) in kinds.items():
            if path == "py" and name == "multi":
                continue
            t, e = _tmin_fresh(rc, fn, reps)
            if res.setdefault(name, e) != e:
                raise AssertionError(f"{name}: NumPy and Python paths differ")
            res[path, name] = 1000 * (t_back + t)
    search.USE_NUMPY = use
    return n, tuple(tw), seed, res


def _swap_gate(rows, path="np"):
    """The rule of A over the fresh states' results: swaps must beat the plain
    step on SWAP_MIN_HITS states, and a whole step with swaps must cost at
    most SWAP_MAX_COST plain steps on average (NumPy scoring: what the
    training runs use)."""
    cost = [r[path, "swaps"] / r[path, "plain"] for r in rows]
    g = {"hits": sum(r["swaps"] < r["plain"] for r in rows), "cost": sum(cost) / len(cost)}
    g["go"] = g["hits"] >= SWAP_MIN_HITS and g["cost"] <= SWAP_MAX_COST
    return g


def _swap_train_job(job):
    """All versions of one task and seed, one after the other on one core, in
    an order that rotates with the seed."""
    import search
    import tasks
    ti, seed, versions, secs = job
    n, tw = SWAP_TASKS[ti]
    tr, te, _ = tasks.teacher_task(n, tw, 4000, 5000, seed=seed)
    pd, pt = PackedData(tr), PackedData(te)
    out = {}
    r0 = seed % len(versions)
    for v in list(versions[r0:]) + list(versions[:r0]):
        net, p = Circuit(n, _students([32, 16]), seed=seed), {}
        r = search.rewrite_search(net, pd, max_steps=10 ** 9, seed=seed, kick=4, patience=100,
                                  max_time=secs, swaps=v, profile=p)
        err = search.errors_mask(net, pd).bit_count()
        out[v] = {"errors": err, "train": 1 - err / len(tr), "fit": err == 0,
                  "test": 1 - compute_loss(net, pt) / len(te), "steps": r["steps"],
                  "kicks": p.get("kicks", 0), "swap_steps": p.get("swap_steps", 0),
                  "swap_hits": p.get("swap_hits", 0)}
    return ti, seed, out


def _swap_verdict(diffs):
    """The rule of C. diffs: per task, the paired changes in test accuracy
    (swaps - plain). The average is the mean of the task means, its standard
    error sqrt(sum of the tasks' squared ones) / tasks. Swaps win if the
    average is at least 2 standard errors above zero and no task is more
    than 2 of its own below."""
    ms = [_mean_se(d) for d in diffs]
    avg = sum(m for m, _ in ms) / len(ms)
    se = math.sqrt(sum(s * s for _, s in ms)) / len(ms)
    return {"tasks": ms, "avg": avg, "se": se,
            "win": avg > 0 and avg >= 2 * se and all(m >= -2 * s for m, s in ms)}


def _swap_train_table(by, versions):
    print(f"    {'task':20s} {'version':8s} {'fits':>6s} {'errors':>14s} {'train':>12s}"
          f" {'test':>12s} {'steps':>7s} {'kicks':>6s} {'swap hits':>13s}")
    for ti, (n, tw) in enumerate(SWAP_TASKS):
        for v in versions:
            rs = by[ti, v]
            e, es = _mean_se([r["errors"] for r in rs])
            tr, trs = _mean_se([100 * r["train"] for r in rs])
            te, tes = _mean_se([100 * r["test"] for r in rs])
            st = sum(r["steps"] for r in rs)
            ss = sum(r["swap_steps"] for r in rs)
            hits = f"{sum(r['swap_hits'] for r in rs)}/{ss}" if ss else "—"
            print(f"    {f'{n} in {tw}':20s} {v or 'plain':8s} {sum(r['fit'] for r in rs):3d}/{len(rs):2d}"
                  f" {e:7.1f} ± {es:4.1f} {tr:5.1f} ± {trs:3.1f}  {te:5.1f} ± {tes:3.1f}"
                  f" {st / len(rs):7.0f} {100 * sum(r['kicks'] for r in rs) / st:5.0f}% {hits:>13s}")


def _swap_train(seeds, versions):
    jobs = [(ti, s, versions, SWAP_SECS) for s in seeds for ti in range(len(SWAP_TASKS))]
    by = {}
    for ti, s, out in _pinned_map(_swap_train_job, jobs, label="task-seeds"):
        for v, r in out.items():
            by.setdefault((ti, v), []).append(r)
    return by


def run_swap_section(parts="A"):
    print("=" * 78)
    print("27. SWAP MOVES IN THE GREEDY CLIMB")
    print("=" * 78)
    if "A" in parts:
        print(f"\n  A. State check: {JOINT_GATE_STEPS}-step end states, student [32,16], 4,000 rows")
        jobs = [(n, tw, s, False) for n, tw in JOINT_GATE_TASKS for s in SWAP_KNOWN_SEEDS]
        known = _pinned_map(_swap_state_job, jobs, label="known states")
        bad = [(n, tw, s, r["errors"], r["swaps"]) for n, tw, s, r in known
               if (r["errors"], r["swaps"]) != SWAP_KNOWN[n, tw][s]]
        _swap_print_states(known)
        if bad:
            print(f"    THE BUILD IS WRONG: these differ from the plan's table: {bad}")
            return
        print("    all 16 match the plan's table; now the fresh seeds, which decide:")
        jobs = [(n, tw, s, True) for n, tw in JOINT_GATE_TASKS for s in SWAP_FRESH_SEEDS]
        fresh = _pinned_map(_swap_state_job, jobs, label="fresh states")
        _swap_print_states(fresh)
        g = _swap_gate([r for *_, r in fresh])
        print(f"    rule: swaps improve {g['hits']} of {len(fresh)} fresh states (need"
              f" {SWAP_MIN_HITS}); a step with swaps costs {g['cost']:.2f} plain steps"
              f" (at most {SWAP_MAX_COST:g}): " + ("GO" if g["go"] else "STOP"))
    if "B" in parts:
        print(f"\n  B. Choosing: seeds {SWAP_TUNE_SEEDS[0]}-{SWAP_TUNE_SEEDS[-1]}, {SWAP_SECS} s a run")
        by = _swap_train(SWAP_TUNE_SEEDS, SWAP_VERSIONS)
        _swap_train_table(by, SWAP_VERSIONS)
        scores = _joint_tune_scores({(ti, SWAP_VERSIONS.index(v)): rs
                                     for (ti, v), rs in by.items()},
                                    len(SWAP_TASKS), len(SWAP_VERSIONS))
        for ci, v in enumerate(SWAP_VERSIONS):
            print(f"    errors relative to plain, mean over tasks: {v or 'plain':8s} {scores[ci]:.3f}")
        ci = min(range(1, len(SWAP_VERSIONS)), key=lambda c: (scores[c], c))
        print(f"    goes on to C: {SWAP_VERSIONS[ci]!r}")
    if "C" in parts:
        if SWAP_JUDGED is None:
            raise RuntimeError("set SWAP_JUDGED to the version B chose")
        print(f"\n  C. Judging {SWAP_JUDGED!r}: seeds {SWAP_JUDGE_SEEDS[0]}-{SWAP_JUDGE_SEEDS[-1]},"
              f" {SWAP_SECS} s a run")
        by = _swap_train(SWAP_JUDGE_SEEDS, [None, SWAP_JUDGED])
        _swap_train_table(by, [None, SWAP_JUDGED])
        diffs = [[100 * (a["test"] - b["test"]) for a, b in
                  zip(by[ti, SWAP_JUDGED], by[ti, None])] for ti in range(len(SWAP_TASKS))]
        v = _swap_verdict(diffs)
        print("    change in test accuracy against plain, paired by seed (points):")
        for (n, tw), d, (m, se) in zip(SWAP_TASKS, diffs, v["tasks"]):
            print(f"    {f'{n} in {tw}':20s} {m:+6.2f} ± {se:4.2f}   better / worse:"
                  f" {sum(x > 0 for x in d)} / {sum(x < 0 for x in d)}")
        print(f"    {'average':20s} {v['avg']:+6.2f} ± {v['se']:4.2f}   "
              + ("SWAPS WIN" if v["win"] else "SWAPS DO NOT WIN"))
    print()


def _swap_print_states(res):
    kinds = [k for k in ("swaps", "drop", "top4", "multi") if k in res[0][3]]
    print(f"    {'inputs':>6s} {'teacher':>8s} {'seed':>4s} {'errors':>6s} {'plain':>6s}"
          + "".join(f" {k:>6s}" for k in kinds) + f" {'ms plain':>9s}"
          + "".join(f" {'×' + k:>7s}" for k in kinds) + "   (Python path)")
    for n, tw, s, r in res:
        rel = lambda p, k: (f"{r[p, k] / r[p, 'plain']:7.2f}" if (p, k) in r else f"{'—':>7s}")
        print(f"    {n:6d} {str(list(tw)):>8s} {s:4d} {r['errors']:6d} {r['plain']:6d}"
              + "".join(f" {r[k]:6d}" for k in kinds) + f" {r['np', 'plain']:9.2f}"
              + "".join(f" {rel('np', k)}" for k in kinds)
              + f" {r['py', 'plain']:9.2f}" + "".join(f" {rel('py', k)}" for k in kinds))
    rs = [r for *_, r in res]
    for k in kinds:
        line = (f"    {k:6s} improves {sum(r[k] < r['plain'] for r in rs):2d} of {len(rs)} states,"
                f" removes {sum(r['plain'] - r[k] for r in rs):4d} errors")
        for p, name in (("np", "NumPy"), ("py", "Python")):
            if (p, k) in rs[0]:
                c = [r[p, k] / r[p, "plain"] for r in rs]
                line += f"; {name} step cost mean {sum(c) / len(c):.2f}, max {max(c):.2f}"
        print(line)


# ─────────────────────────────────────────────────────────────────────────────
# 28. Linked pairs: an idle neuron and one that reads it (README Step 42)
# ─────────────────────────────────────────────────────────────────────────────

# Everything below was fixed before the first run.
LINK_KNOWN_SEEDS = range(4)      # Step 40's states: the trial saw them, they check the build
LINK_KNOWN = (15, 1467)          # the trial there: states improved, errors removed
LINK_FRESH_SEEDS = range(8, 12)  # A: the states the rule is judged on
LINK_MIN_HITS = 12               # go: linked pairs improve at least this many
LINK_MAX_COST = 5.0              # ... and a whole stuck step costs at most this many plain steps
LINK_SECS = 240
LINK_VERSIONS = {"plain": {}, "weighted": {"weighted": "stuck"}, "linked": {"linked": "stuck"}}
LINK_B1 = [("teacher", n, tw) for n, tw in SWAP_TASKS] + [("complement", 128, [32, 16])]
LINK_B1_SEEDS = range(200, 208)
LINK_B2 = [("two-layer", 64, [24, 4])]
LINK_B2_SEEDS = range(200, 216)


def _linked_data(kind, n, tw, n_test, seed):
    import tasks
    if kind == "two-layer":
        return tasks.two_layer_task(4000, n_test, seed=seed, n=n)[:2]
    make = tasks.teacher_task if kind == "teacher" else tasks.complement_teacher_task
    return make(n, tw, 4000, n_test, seed=seed)[:2]


def _linked_state_job(job):
    """An 8,000-step end state (as in Step 40): the errors after a whole
    stuck step of each kind, and its time (ms): the backward pass, the plain
    step, and then the search tried when that finds nothing. The Python path
    must give the same errors; it is not timed."""
    import search
    n, tw, seed, full_multi = job
    pd = PackedData(_linked_data("teacher", n, tw, 10, seed)[0])
    net = Circuit(n, _students([32, 16]), seed=seed)
    search.rewrite_search(net, pd, max_steps=JOINT_GATE_STEPS, seed=seed, kick=4, patience=100)
    loss = search.errors_mask(net, pd).bit_count()
    nl = lambda rw: loss if rw is None else rw.new_loss
    then = {"plain": lambda c: loss,
            "linked": lambda c: nl(search.linked_step(c, loss)),
            "link no w": lambda c: nl(search.linked_step(c, loss, use_w=False)),
            "weighted": lambda c: nl(search.weighted_step(c, loss)),
            "drop": lambda c: _drop_step(c, loss)}
    if full_multi:
        then["multi"] = lambda c: nl(search.best_update(c, loss, multistart=True))

    def step(more):
        def run(_):
            c = search.rewrite_cache(net, pd)
            return min(nl(search.best_update(c, loss)), more(c))
        return run
    res = {"errors": loss}
    for name, more in then.items():
        t, res[name] = _tmin_fresh(lambda: None, step(more), 1 if name == "multi" else 5)
        res["np", name] = 1000 * t
    use, search.USE_NUMPY = search.USE_NUMPY, False
    for name in ("plain", "linked", "link no w", "weighted"):
        if step(then[name])(None) != res[name]:
            raise AssertionError(f"{name}: NumPy and Python paths differ")
    search.USE_NUMPY = use
    c = search.rewrite_cache(net, pd)
    rw = search.linked_step(c, loss)
    res["kind"] = "—" if rw is None else search._linked_kind(c, rw)
    res["idle"] = [len(i) for i in search._idle_neurons(c)]
    return n, tuple(tw), seed, res


def _linked_gate(rows):
    """The rule of A over the fresh states' results."""
    cost = [r["np", "linked"] / r["np", "plain"] for r in rows]
    g = {"hits": sum(r["linked"] < r["plain"] for r in rows), "cost": sum(cost) / len(cost)}
    g["go"] = g["hits"] >= LINK_MIN_HITS and g["cost"] <= LINK_MAX_COST
    return g


def _linked_print_states(res):
    kinds = [k for k in ("linked", "link no w", "weighted", "drop", "multi") if k in res[0][3]]
    print(f"    {'inputs':>6s} {'teacher':>8s} {'seed':>4s} {'plain':>6s}"
          + "".join(f" {k:>9s}" for k in kinds) + f" {'kind':>8s} {'idle':>8s} {'ms plain':>9s}"
          + "".join(f" {'×' + k:>10s}" for k in kinds))
    for n, tw, s, r in res:
        if r["plain"] < r["errors"]:
            print(f"    (not stuck: the plain step goes from {r['errors']} to {r['plain']})")
        print(f"    {n:6d} {str(list(tw)):>8s} {s:4d} {r['plain']:6d}"
              + "".join(f" {r[k]:9d}" for k in kinds) + f" {r['kind']:>8s} {str(r['idle']):>8s}"
              + f" {r['np', 'plain']:9.2f}"
              + "".join(f" {r['np', k] / r['np', 'plain']:10.2f}" for k in kinds))
    rs = [r for *_, r in res]
    for k in kinds:
        c = [r["np", k] / r["np", "plain"] for r in rs]
        print(f"    {k:9s} improves {sum(r[k] < r['plain'] for r in rs):2d} of {len(rs)} states,"
              f" removes {sum(r['plain'] - r[k] for r in rs):4d} of"
              f" {sum(r['plain'] for r in rs)} errors; whole stuck step: mean"
              f" {sum(c) / len(c):.2f} plain steps, max {max(c):.2f}")


def _linked_train_job(job):
    """The rule list, then all versions of one task and seed, one after the
    other on one core, in an order that rotates with the seed."""
    import search
    from baselines import RuleList
    (kind, n, tw), seed, secs = job
    tr, te = _linked_data(kind, n, tw, 5000, seed)
    pd, pt = PackedData(tr), PackedData(te)
    acc = lambda net, p: 1 - (net.forward_packed(p) ^ p.y_mask).bit_count() / p.n_rows
    t = time.perf_counter()
    rl = RuleList(tr)
    out = {"rules": {"secs": time.perf_counter() - t, "train": acc(rl, pd), "test": acc(rl, pt),
                     "size": len(rl.rules)}}
    names = list(LINK_VERSIONS)
    r0 = seed % len(names)
    for v in names[r0:] + names[:r0]:
        net, p = Circuit(n, _students([32, 16]), seed=seed), {}
        r = search.rewrite_search(net, pd, max_steps=10 ** 9, seed=seed, kick=4, patience=100,
                                  max_time=secs, profile=p, **LINK_VERSIONS[v])
        c = search.rewrite_cache(net, pd)
        out[v] = {"errors": (c.base ^ c.y).bit_count(), "train": acc(net, pd),
                  "test": acc(net, pt), "fit": r["fit"], "secs": r["fit_s"] or r["time_s"],
                  "steps": r["steps"], "idle": len(search._idle_neurons(c)[0]),
                  **{k: p.get(k, 0) for k in
                     ("kicks", "weighted_steps", "weighted_hits", "linked_steps", "linked_hits",
                      "linked_no_idle", "linked_new", "linked_block", "linked_replace")}}
    return (kind, n, tuple(tw)), seed, out


def _linked_train(name, specs, seeds):
    jobs = [(spec, s, LINK_SECS) for s in seeds for spec in specs]
    by = {}
    for spec, s, out in _pinned_map(_linked_train_job, jobs, label="task-seeds"):
        by.setdefault(spec, []).append((s, out))
    print(f"    {'task':24s} {'version':8s} {'fits':>5s} {'errors':>13s} {'train %':>11s}"
          f" {'test %':>12s} {'secs':>5s} {'steps':>6s} {'kicks':>5s} {'stuck hits':>12s}")
    for spec, rs in by.items():
        label = f"{spec[0]} {spec[1]} {list(spec[2])}"
        for v in LINK_VERSIONS:
            r = [o[v] for _, o in rs]
            tr, tr_se = _mean_se([100 * x["train"] for x in r])
            te, te_se = _mean_se([100 * x["test"] for x in r])
            e, e_se = _mean_se([x["errors"] for x in r])
            tot = lambda k: sum(x[k] for x in r)
            hits = f"{tot(v + '_hits')}/{tot(v + '_steps')}" if v != "plain" else "—"
            print(f"    {label:24s} {v:8s} {tot('fit'):2d}/{len(r):2d} {e:6.1f} ± {e_se:4.1f}"
                  f" {tr:5.1f} ± {tr_se:3.1f} {te:5.2f} ± {te_se:4.2f} {tot('secs') / len(r):5.0f}"
                  f" {tot('steps') / len(r):6.0f} {100 * tot('kicks') / max(1, tot('steps')):4.0f}%"
                  f" {hits:>12s}")
            if v == "linked":
                print(f"    {'':24s} linked hits: new {tot('linked_new')}, block"
                      f" {tot('linked_block')}, replace {tot('linked_replace')}; stuck steps with"
                      f" no idle first-layer neuron {tot('linked_no_idle')}/{tot('linked_steps')};"
                      f" idle at the end {[x['idle'] for x in r]}")
        r = [o["rules"] for _, o in rs]
        print(f"    {label:24s} {'rules':8s} {'':5s} {'':13s} {100 * _mean_se([x['train'] for x in r])[0]:5.1f}"
              f"       {100 * _mean_se([x['test'] for x in r])[0]:5.2f} ± {100 * _mean_se([x['test'] for x in r])[1]:4.2f}"
              f" {max(x['secs'] for x in r):5.2f}s max, {sum(x['size'] for x in r) / len(r):.1f} rules")
        for s, o in rs:
            print(f"      seed {s}: test % " + ", ".join(f"{v} {100 * o[v]['test']:.2f}"
                                                         for v in list(LINK_VERSIONS) + ["rules"]))
    verdicts = {}
    for other in ("plain", "weighted"):
        diffs = [[100 * (o["linked"]["test"] - o[other]["test"]) for _, o in rs]
                 for rs in by.values()]
        v = verdicts[other] = _swap_verdict(diffs)
        print(f"    linked - {other}, test accuracy, paired by seed (points):")
        for spec, d, (m, se) in zip(by, diffs, v["tasks"]):
            print(f"      {f'{spec[0]} {spec[1]} {list(spec[2])}':24s} {m:+6.2f} ± {se:4.2f}"
                  f"   better / worse: {sum(x > 0 for x in d)} / {sum(x < 0 for x in d)}")
        print(f"      {'average':24s} {v['avg']:+6.2f} ± {v['se']:4.2f}   "
              + ("passes" if v["win"] else "does not pass"))
    print(f"    {name}: linked pairs " + ("WIN" if verdicts["plain"]["win"] else "DO NOT WIN")
          + "; " + ("the link gets the credit" if verdicts["plain"]["win"] and
                    verdicts["weighted"]["win"] else "the link gets no separate credit"))


def run_linked_section(parts="A"):
    print("=" * 78)
    print("28. LINKED PAIRS: AN IDLE NEURON AND ONE THAT READS IT")
    print("=" * 78)
    if "A" in parts:
        print(f"\n  A. State check: {JOINT_GATE_STEPS}-step end states, student [32,16], 4,000 rows")
        jobs = [(n, tw, s, False) for n, tw in JOINT_GATE_TASKS for s in LINK_KNOWN_SEEDS]
        known = _pinned_map(_linked_state_job, jobs, label="known states")
        _linked_print_states(known)
        same = all(r["errors"] == SWAP_KNOWN[n, tw][s][0] for n, tw, s, r in known)
        got = (sum(r["linked"] < r["plain"] for *_, r in known),
               sum(r["plain"] - r["linked"] for *_, r in known))
        print(f"    the states {'are' if same else 'ARE NOT'} Step 40's; linked pairs improve"
              f" {got[0]} and remove {got[1]} (the trial: {LINK_KNOWN[0]} and {LINK_KNOWN[1]})")
        if not same:
            return
    if "F" in parts:
        print("\n  A. The fresh seeds, which decide:")
        jobs = [(n, tw, s, True) for n, tw in JOINT_GATE_TASKS for s in LINK_FRESH_SEEDS]
        fresh = _pinned_map(_linked_state_job, jobs, label="fresh states")
        _linked_print_states(fresh)
        g = _linked_gate([r for *_, r in fresh])
        print(f"    rule: linked pairs improve {g['hits']} of {len(fresh)} fresh states (need"
              f" {LINK_MIN_HITS}); a whole stuck step costs {g['cost']:.2f} plain steps"
              f" (at most {LINK_MAX_COST:g}): " + ("GO" if g["go"] else "STOP"))
    if "B" in parts:
        print(f"\n  B1. Rule-shaped tasks, seeds {LINK_B1_SEEDS[0]}-{LINK_B1_SEEDS[-1]},"
              f" {LINK_SECS} s a run")
        _linked_train("B1", LINK_B1, LINK_B1_SEEDS)
        print(f"\n  B2. The two-layer task, seeds {LINK_B2_SEEDS[0]}-{LINK_B2_SEEDS[-1]},"
              f" {LINK_SECS} s a run", flush=True)
        _linked_train("B2", LINK_B2, LINK_B2_SEEDS)
    print()


if __name__ == "__main__":
    run_convergence_section()
    run_complexity_section()
    run_representability_section()
    run_regularization_section()
    run_regularizer_section()
    run_monks_section()
    run_neutral_section()
    run_sparse_init_section()
    run_sparse_toy_section()
    run_validation_section()
    run_cv_section()
    run_chain_rule_section()
    run_stem_analysis_section()
    run_tree_section()
    run_trace_length_section()
    run_arch_section()
    run_neck_skip_section()
    run_wide_neck_section()
    run_handbuilt_section()
    run_sat_section()
    run_search_section()
    run_scale_section()
    run_speed_section()
    run_lazy_section()
    run_stall_section()
