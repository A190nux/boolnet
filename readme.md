[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25398597.svg)](https://doi.org/10.5281/zenodo.25398597)

# Boolean Neural Network
### A from-scratch neural network where every weight, neuron, and operation is Boolean

## Summary

boolnet is a neural network built entirely from Boolean logic. Each neuron is an AND over a chosen set of inputs, every layer reads both `x` and `¬x` so no negative weights are needed, and the output is an OR of the last layer. A weight is one bit: whether a neuron reads that input. No real‑valued copy of the weights sits behind the bits. Training changes only bits, and the loss is the number of wrong rows.

Without real numbers there is no gradient, but there is an exact analogue. The Boolean derivative of the output with respect to a weight is 1 on exactly the rows where flipping that weight flips the output. Along one path these derivatives chain by AND, which gives a one‑pass backward sweep like backprop's. The sweep can go wrong only where a flip changes two or more neurons of the next layer at once, because their paths meet again further on, and about 1 in 6 hidden flips that change anything do that. So the backward pass runs the sweep, flags those flips as it goes, and follows each one forward only until its effect narrows to one neuron or reaches the output. This is stem analysis from circuit testing. The result is exact (tests check it bit for bit against re‑simulating every signal) and costs 1.1–2.9× the one‑pass sweep in the sizes measured.

The trainer uses these derivatives to propose flips and scores each candidate by its true error count. On the MONK's problems, with the configuration chosen by 5‑fold cross‑validation on the training set and test scored once, it beats an ID3‑style decision tree on MONK‑1 and on noisy MONK‑3, and loses on MONK‑2. MONK‑2's rule, "exactly two of the six attributes take their first value", is a counting concept.

That loss left open whether the network couldn't represent MONK‑2 or couldn't find it. A SAT solver settles this for a given shape: the weights become variables and the gates become clauses, so a solution is a working network and UNSAT is a proof that none exists. The answer was both. The 2‑layer [8,4] shape that cross‑validation chose in 9 of 10 seeds cannot compute MONK‑2. The 3‑layer [8,4,4] can, yet training in it reached only 87% train and 77% test.

Where the shape can represent the rule, the gap is search, so the search changed. A neuron mask rewrite uses the exact per‑row derivatives to find the rows where one neuron decides the output, takes the value it should have there from the label, and replaces the neuron's whole input set with the one that matches best. On [8,4,4] this raises MONK‑2 test accuracy from 77.3% to 95.5%, above the tree's 86.6%. With the configuration chosen by cross‑validation, as above, rewrites beat the tree on all three problems and get 92.5% on MONK‑2 (Step 43).

Step 43 tested the earlier conclusions again on fresh data. Most of the larger tasks used since Step 36 turn out to need only one layer. On MONK‑2, how well a network does on new rows depends mostly on how few weights it needs, and a narrow first layer finds small networks best: over 40 random training sets, `[8,16]` averages 97.5% of the unseen rows. On 40 others the tree averages 66.5%.

**Key results**
- **Exact backward pass:** 1.1–2.9× the cost of the one‑pass sweep in the sizes measured, and 11× faster than re‑simulation at width 32, depth 8 (Step 27).
- **MONK's, 5‑fold CV, test accuracy over 10 seeds:** mask rewrites get 99.7 ± 0.3 on MONK‑1, 92.5 ± 1.1 on MONK‑2 and 94.9 ± 0.7 on noisy MONK‑3 (Step 43), against the tree's 92.6, 86.6 and 89.8. The flip trainer gets 98.1 ± 1.0, 82.5 ± 1.8 and 96.9 ± 0.5 (Step 25).
- **Representability:** SAT proves that no [8,4] network computes MONK‑2, while an [8,4,4] one does (Step 34), and so does an [8,8] one (Step 43).
- **Search:** across six shapes that can represent MONK‑2, mask rewrites fit its training set exactly in 39 of 120 runs, against 0 of 120 for the flip trainer, and reach 92–96% test (Step 35).
- **Generalization:** among exact fits of one MONK‑2 training set, the weights left after pruning and the accuracy on unseen rows correlate at −0.92. Small networks generalize, and a narrow first layer finds them most often (Step 43).

---

## What This Project Is

This project builds a **neural network entirely out of Boolean logic** — from first principles, from scratch, motivated by a single question:

> *Can Boolean algebra be differentiated?*

The answer is yes — not in the calculus sense, but through the **Boolean derivative**, a well‑defined operator that tells you whether flipping a variable changes a function's output. From that single insight, we reconstructed the entire neural network training pipeline, culminating in a fully Boolean backpropagation algorithm.

| Neural Network concept | Boolean equivalent we built |
|---|---|
| Real-valued weight `w ∈ ℝ` | Binary weight `w ∈ {0, 1}` |
| Weighted sum of inputs | AND of selected inputs |
| Activation function (ReLU, sigmoid) | Already binary — no activation needed |
| Dense layer (n → L) | AND-layer: weight matrix `W` of shape `(n × L)` |
| Negative weights | Complement augmentation `[x, ¬x]` |
| Gradient `∂L/∂w` | Boolean derivative `∂f/∂w ∈ {0, 1}` |
| **Backpropagation** | **Single backward pass using Boolean chain rule** |
| SGD weight update | Flip the best weight (or multiple at once) |
| Hidden layers | Stack AND-layers |
| Train/test split | Partial truth table observation |
| Generalization | Accuracy on unseen input combinations |

The result is a system that learns unknown Boolean functions from labeled examples, using the same conceptual loop as a real neural network: **forward pass → measure loss → compute derivatives via backprop → update parameters → repeat.**

---

## Background: The Key Insight

### Can Boolean functions be differentiated?

Classical calculus differentiation requires a continuous domain — you need to take a limit as a value approaches another infinitesimally. Boolean variables live on `{0, 1}`, so there is no "between." Traditional derivatives are undefined.

But an analog exists: the **Boolean derivative** (also called the Boolean difference).

For a Boolean function `f` and a variable `v`, the Boolean derivative at input `x` is:

```
∂f/∂v  =  f(v=0, x)  XOR  f(v=1, x)
```

The result is `1` if flipping `v` changes the output of `f` at that input, and `0` if `v` is irrelevant there. This is a perfect analog of the gradient: it identifies which variables are *responsible* for the current output.

### The Boolean Chain Rule

While the raw Boolean derivative works for a single weight, a network with many layers needs to compute all derivatives efficiently. The key is the **Boolean chain rule**:

If a signal flows from `x` through an intermediate `g` to final output `f`, then:

```
∂f/∂x  =  ∂f/∂g  AND  ∂g/∂x
```

The logical AND replaces the multiplication of real gradients. In words: *the output flips when `x` flips iff flipping `x` flips `g` AND flipping `g` flips the output.*

This chain rule lets us propagate sensitivity signals backward through the network in a single pass, exactly like standard backpropagation — but using pure logic instead of calculus.

*Caveat, measured in Step 26:* along a single path the rule is exact, but when one signal reaches the output by several paths at once, the paths must be combined, and no single combination is always right. XOR over paths (the GF(2) linear rule) is exact only when no flip changes two or more downstream neurons at once. In these networks about 1 in 6 effective flips does. Since Step 27 the exact backward pass detects those flips during the same sweep and resolves them locally (stem analysis), instead of re‑simulating every signal.

---

## Progress: What We Built, Step by Step

### Step 1 — Single-function debugging with Boolean derivatives

**Problem:** Given `f(x, y, z) = (x AND y) OR (NOT z)`, input `(0, 0, 1)` gives output `0` but should give `1`. Which input should be flipped?

**Solution:** Compute `∂f/∂x`, `∂f/∂y`, `∂f/∂z` at the error point:

```
∂f/∂x = f(x=0) XOR f(x=1) = 0 XOR 0 = 0  →  flipping x does nothing
∂f/∂y = f(y=0) XOR f(y=1) = 0 XOR 0 = 0  →  flipping y does nothing
∂f/∂z = f(z=0) XOR f(z=1) = 1 XOR 0 = 1  →  flip z to fix the output ✓
```

This works because `x` and `y` are both `0`, making the `AND` term dead regardless. Only `z` matters. Exactly like a neural network where some weights are in a saturated region and their gradients are zero.

---

### Step 2 — Learning Boolean functions from a truth table

**Problem:** Given only input/output examples (not the function itself), can the network discover the underlying function?

This is the full neural network scenario: an unknown function generates training data, and the model must learn to replicate it.

**Approach — Sum of Products (SOP) representation:**

The hypothesis is represented as a set of AND-terms ORed together:

```
f(x) = w₀·T₀(x)  OR  w₁·T₁(x)  OR  ...  OR  wₖ·Tₖ(x)
```

where each `Tᵢ` is one candidate AND-term (e.g., `x0∧x2`, `x1`, `x0∧x1∧x3`) and each weight `wᵢ ∈ {0,1}` controls whether that term is included in the function.

**Training loop (mirrors neural network training exactly):**

```
1. Forward pass  — evaluate f on all training rows
2. Find errors   — rows where f(x) ≠ target(x)
3. Bool deriv    — ∂f/∂wᵢ at the first error point
4. Score         — which weight flip fixes the most errors globally?
5. Update        — flip the best weight
6. Repeat
```

**Example — learning majority(x, y, z):**

Starting from `f = 0` (all weights zero), the learner:
- Step 1: adds term `x0∧x1` (fixes 2 errors)
- Step 2: adds term `x1∧x2` (fixes 1 error)
- Result: `f = x0∧x1 OR x1∧x2` — partially correct, then hits a local minimum

**Problems discovered (same as real NNs):**
- **Greedy local minima**: a locally good step can trap the learner
- **XOR/parity failure**: SOP with one OR-of-AND layer is equivalent to a single-layer perceptron — it provably cannot represent XOR *(Step 43: the failure was real, but not for this reason. These terms can't read `¬x` yet. Once they can, in Step 5, one layer represents any Boolean function, XOR included.)*

---

### Step 3 — Partial data: train/test split

**Problem:** The previous model trained on all `2^n` truth table rows — perfect, complete knowledge. Real-world data is never complete.

**Solution:** Added a `make_dataset()` function that:
1. Takes the full truth table
2. Shuffles it randomly
3. Splits it into **train** (observed) and **test** (held-out) sets
4. Trains only on the train set
5. Reports both train accuracy and test accuracy separately

**Key observation — the same phenomena as real neural networks appeared immediately:**

```
Fraction of data  Train acc  Test acc  What happened
─────────────────────────────────────────────────────────────
100%              88%        N/A       Stuck in local minimum
 75%             100%        50%       Overfit — memorized training rows
 50%             100%        50%       Overfit more aggressively
 25%             100%        67%       Simpler hypothesis → better generalization
```

The 25% run actually *generalized better* than the 50% run — with fewer examples to memorize, it was forced into a simpler, more general hypothesis. This is the **bias-variance tradeoff** appearing naturally.

---

### Step 4 — Redesigning the parameter representation

**The scaling problem with SOP:**

The original model pre-enumerated all `2^n − 1` AND-terms as candidates, with one weight per term:

```
n=3  →      7 parameters
n=10 →  1,023 parameters
n=20 →  1,048,575 parameters
n=100 → ~10³⁰ parameters  (completely intractable)
```

This is doubly exponential and breaks for any real-world input size.

**The solution: weight matrix representation**

Instead of enumerating all possible AND-terms, each neuron gets a **binary mask over the inputs** that it learns:

```
Weight matrix W of shape (input_width × L)

           neuron₀  neuron₁  neuron₂  neuron₃
    x₀  [    1        0        1        0    ]
    x₁  [    0        1        1        0    ]
    x₂  [    0        1        0        1    ]

Neuron 0 computes: x₀             (mask 1,0,0)
Neuron 1 computes: x₁ ∧ x₂        (mask 0,1,1)
Neuron 2 computes: x₀ ∧ x₁        (mask 1,1,0)
Neuron 3 computes: x₂             (mask 0,0,1)
```

Parameter count is now **O(n × L)** — linear in both inputs and layer width:

```
n=3,   L=4  →   12 parameters
n=10,  L=8  →   80 parameters
n=100, L=8  →  800 parameters
```

`L` becomes a **hyperparameter** analogous to layer width in a neural network.

**The derivative now targets individual matrix entries:**

```
∂f/∂W[i][j]  =  f(W[i][j]=0, x)  XOR  f(W[i][j]=1, x)
```

- Flipping `W[i][j]` from `0→1` makes neuron `j` stricter (requires input `i`)
- Flipping `W[i][j]` from `1→0` makes neuron `j` looser (stops requiring input `i`)

---

### Step 5 — Complement augmentation (enabling negation)

**The problem:** AND-neurons with binary weights can only enforce "input must be 1." They cannot express "input must be 0." This means they can't represent any function involving negation — which rules out XOR, NAND, and many others.

**The solution — complement augmentation:**

Before feeding data into any layer, append the bitwise complement of every input:

```
x = (1, 0, 1)  →  augment(x) = (1, 0, 1, 0, 1, 0)
                                  originals   complements
```

The augmented input has width `2n` instead of `n`. Now a neuron can enforce "x₁ must be 0" by connecting to `¬x₁` (the complement) instead of `x₁`. This is exactly equivalent to allowing **negative weights** in a real neural network.

Augmentation is applied:
- At the input (before the first layer)
- Between every pair of hidden layers (so each layer can negate any previous layer's neuron output)

---

### Step 6 — Multi-layer architecture

**Why one layer isn't enough:**

A single AND-OR layer is equivalent to a single-layer perceptron. It can only represent **linearly separable** Boolean functions. XOR and parity are not linearly separable — they fundamentally require at least one hidden layer.

*(Step 43: this is wrong. With Step 5's complements, one AND layer and the output OR can write down any truth table, with one neuron for every row that should be 1. XOR takes two neurons, and training finds them in 20 of 20 runs. A second layer can make a network smaller, but no function needs it.)*

**The full architecture:**

```
Input x  (n bits)
  │
  ▼  augment → [x, ¬x]  (2n bits)
  │
  ▼  Layer 0: W₀  (2n × L₀)  →  h₀  (L₀ bits)
  │
  ▼  augment → [h₀, ¬h₀]  (2·L₀ bits)
  │
  ▼  Layer 1: W₁  (2·L₀ × L₁)  →  h₁  (L₁ bits)
  │
  ▼  augment → ...
  │
  ▼  Layer k: Wₖ  →  hₖ  (Lₖ bits)
  │
  ▼  Output weights  out_w  (Lₖ bits, binary)
  │
  ▼  OR of { hₖ[j]  where  out_w[j] = 1 }
  │
output  (1 bit)
```

The output weight vector `out_w` is a learnable final layer — it selects which last-layer neurons contribute to the final answer. This is equivalent to a dense output layer of width 1 in a real network.

**Everything in code maps 1:1 to neural network concepts:**

```python
# Forward pass: augment → AND-layer → augment → AND-layer → OR
h = augment(x)
for k, layer in enumerate(self.layers):
    h = layer.forward(h)          # AND-neurons
    if k < len(self.layers) - 1:
        h = augment(h)            # give next layer the ability to negate
return int(any(self.out_w[j] and h[j] for j in range(len(h))))
```

---

### Step 7 — Fixing dead neurons (contradiction‑free initialization)

**The problem:** Random initialization frequently produced neurons like `x₀ ∧ ¬x₀` — a logical contradiction that is always 0. These "dead neurons" waste capacity and produce zero gradient, analogous to the **dying ReLU** problem.

**The fix:** For each neuron, we build its column by randomly choosing for every original signal `x_i` one of the three allowed (non-contradictory) patterns:

- `(0,0)` — ignore `x_i`
- `(1,0)` — require `x_i = 1`
- `(0,1)` — require `x_i = 0`

The only forbidden combination is `(1,1)`. This guarantees every neuron is satisfiable from the start, while maintaining a uniform distribution over all valid masks.

---

### Step 8 — Escaping local minima

The greedy single‑flip training often got stuck in local minima where no one weight change reduces the loss. We introduced several mechanisms to escape:

- **Pair‑flip search:** When stuck, try flipping two weights at once — two co‑dependent changes can open an escape route. A cheap candidate filter (only pairs that flip the output on a single error row) keeps it practical.
- **Random perturbation:** If nothing helps, flip a small random set of safe weights (increasingly many after repeated failures) — analogous to simulated annealing.
- **Random restarts:** Train multiple networks from different seeds and keep the best one — a common trick in non‑convex optimization.

With these additions, the network reliably learned XOR and other previously unreachable functions — though parity turned out to need one more fix before "reliably" was actually true. See Step 10.

---

### Step 9 — True Boolean backpropagation (the chain rule in action)

The brute‑force derivative computation (evaluate each weight by two full forward passes) scaled as `O(W × N)`. We replaced it with a **backward algorithm** that computes all `∂f/∂w` for an input `x` without needing a separate forward pass per weight (see item 4 below for the actual scaling — it's cheaper than brute force, but not quite the strict linear‑in‑network‑size single pass a real backprop achieves).

**How it works:**

1. **Forward pass with caching** — stores every layer’s input and output.
2. **Output sensitivity** — for the final OR gate, determine which last‑layer neurons, if toggled, would flip the answer.
3. **Backward propagation through AND‑layers** — for a neuron `y = AND(req)`, the sensitivity to an input `x_i` is `1` iff all other required inputs are `1` (so `y` depends on `x_i`). The sensitivity to a weight `W[i]` is `1` iff all other required inputs are `1` and `x_i = 0` (so flipping the weight would change `y`).
4. **Handling complement augmentation** — flipping a signal `h[p]` toggles both `x_in[p]` and `x_in[p+m]`. For each original signal we simulate this flip by re‑running only the downstream part of the network — this is *not* strictly a single pass (it's roughly `O(depth)` re‑simulations per layer). *[Correction, Step 12: the `O(depth² × L²)` estimate below undercounted by a factor of `L` — it missed that the resimulation itself is looped over once per original signal in the previous layer. Measured and derived cost is `O(depth² × width³)`, matching the comparison table further down.]*
5. **Candidate filtering** — `backward(x)` on a misclassified row tells us which weights have derivative `1`, i.e. which weights *could possibly* fix that row in isolation. This is only ever used as a cheap filter to narrow down candidates — see Step 10 for why treating it as anything more than a filter (e.g. "the weight with the most votes across error rows") is a bug.

This is a **pure Boolean backpropagation** — no floating‑point numbers, no gradient approximations, just logical AND and XOR. The training loop uses this backprop to narrow down candidate flips instead of brute‑force scoring every weight in the network.

---

### Step 10 — A scoring bug that masqueraded as convergence

Step 9 gave us `backward(x)`, which is exact — verified against brute force (flip a weight, run `forward()`, compare) across networks up to 3 hidden layers deep, 0 mismatches out of 60,000+ checks. The bug wasn't in the derivative math. It was in how the training loop *used* the derivatives.

**The original selection rule:** for every misclassified row, collect the weights with derivative `1` (via `backward()`), and tally *votes* — how many error rows each weight would fix. Flip whichever weight has the most votes.

**Why that's wrong:** a weight's derivative being `1` on an error row only says the output *would* flip on that row, in isolation. It says nothing about what the same flip does to rows that were already correct. A flip with 3 votes on error rows can simultaneously break 4 previously‑correct rows — a net loss *increase* that the vote count reports as a "good" move.

**What this caused in practice:** an infinite 2‑cycle. One run (parity, `n=3`, layers `[6,4]`) got trapped flipping the exact same weight back and forth forever:

```
Step 25 | Loss 4 → flip layer(1,1,1), "fixes 3 errors" → actually breaks 2 correct rows → Loss 3
Step 26 | Loss 3 → flip layer(1,1,1) back, "fixes 2 errors" → actually breaks 3 correct rows → Loss 4
Step 27 | Loss 4 → same flip as step 25 → Loss 3
  ... repeats indefinitely
```

Worse: because the vote‑counting rule always found a "positive" flip in this cycle, `stuck_counter` reset to `0` every step. The pair‑flip / perturbation / restart mechanisms from Step 8 are correctly implemented and do score by true loss — but they never got triggered here, because the loop never registered as "stuck." The escape hatches worked; they just never opened.

This directly undercut the "✅ Fixed" claim this document previously made about XOR/parity. Concretely, running the documented setup (`train_with_restarts`, 10 restarts × 500 steps) on parity (`n=3`, `[6,4]`) across 10 random seeds:

```
Before fix:  2/10 seeds converged to zero training loss
```

Not "consistently learns," despite the claim.

**The fix:** keep `backward()`'s output as a cheap *candidate filter* (Step 9, item 5), but score each candidate by its actual effect on total training loss — flip, `compute_loss()`, unflip — exactly the same principle the pair‑flip search (Step 8) already used correctly:

```python
def _score_flip(net, data, wid):
    old = compute_loss(net, data)
    net.flip_weight(wid)
    new = compute_loss(net, data)
    net.flip_weight(wid)
    return old - new   # positive = flipping this weight actually reduces loss
```

The single‑flip step now flips the candidate with the best score, only if that score is positive.

**Verification after the fix**, 20 fresh random seeds per function, same `train_with_restarts` settings:

```
Function                    Before      After
──────────────────────────────────────────────
Parity (n=3), layers [6,4]   2/10       20/20
Parity (n=3), layers [4]      —         20/20   (was silently stuck at 62% train acc)
XOR (n=2),   layers [4,4]   10/10       20/20
Majority (n=3), [4,4]         —         20/20
```

Training also got *faster* in wall‑clock time on the standard benchmarks (e.g. parity `[6,4]`: 4.08s → 0.34s) despite each step now doing more work per candidate — because no steps are wasted looping in a cycle anymore.

**One side effect worth noting:** now that training actually reaches zero loss reliably, overfitting on small held‑out splits is more visible, not less. Majority (`n=5`, 75/25 split) went from 100% train / 50% test to 100% train / 12.5% test — the model has more room to memorize now that it isn't stuck. This is expected given Known Problem #5 below (no regularization yet), not a new issue.

---

### Step 11 — Removing dead, misleading sensitivity code

Step 10 fixed the scoring bug but left something noted as a loose end: `_backward_layer` computed a `sens_in` value by OR‑combining `input_derivative_local(i, j, ...)` across every neuron `j` sharing input wire `i`. That combination rule is only valid when wire `i` feeds a single downstream neuron. When one wire fans out to several neurons whose outputs later interact — e.g. get XORed together further downstream — OR‑combining their individual single‑flip sensitivities can give the wrong answer: flipping the wire can leave the true final output unchanged even though each path looks sensitive in isolation. (This is the same *reconvergent fanout* problem classical digital‑circuit sensitivity analysis has always had to deal with — see the comparison section below.)

The reason this never caused a visible bug: `sens_in` was computed and passed to `_sens_through_augmentation`, which never actually read it — that function recomputes sensitivity by direct resimulation instead, which sidesteps the problem entirely by being exact rather than compositional. So the invalid computation was dead code. It just happened to be dead code sitting one accidental refactor away from becoming a real bug, and the comment on `_sens_through_augmentation` claimed it "uses cached forward values to avoid recomputing from scratch," which was also inaccurate — it does the opposite, and that's the correct choice, just misdescribed.

**The fix:** removed the `sens_in` computation from `_backward_layer` entirely (it returns just `weight_derivs` now), dropped the now‑unused `raw_output` and `cache` parameters that had been threaded through `_backward_layer` and `_sens_through_augmentation` without ever being read, and rewrote the comments to accurately describe what the resimulation step does and why. `input_derivative_local` (the correct, single‑neuron‑local primitive itself) is kept as a building block, now documented as currently unused rather than silently orphaned.

Re‑ran both verification suites after the change: the brute‑force weight‑derivative check (0/60,000+ mismatches, unchanged) and the 20‑seed convergence stress test (20/20 across parity, XOR, majority, unchanged). Pure cleanup, no behavior change — the value of doing it is in preventing a future bug, not fixing a present one.

---

### Step 12 — Fresh numbers, a verified complexity claim, and the `[4,4]` question

With seeding now fully reproducible (Step 10) and no known correctness bugs left open (Step 11), three things were worth nailing down with actual data rather than restating prior claims. See `test.py` for the full harness; all numbers below come from running it.

**1. Reran the headline benchmarks with more seeds.** 30 fresh seeds each, `train_with_restarts`, full truth table, same architectures already cited in this document:

```
Function                    Result
─────────────────────────────────────
XOR (n=2),   layers [4,4]   30/30 seeds → zero training loss
Parity (n=3), layers [4]    30/30 seeds → zero training loss
Parity (n=3), layers [6,4]  30/30 seeds → zero training loss
```

Consistent with Step 10's 20/20, at a larger sample. This replaces any earlier "converges reliably" language with an actual, reproducible count — rerun `test.py` yourself and you'll get the same numbers (same seeds).

**2. The complexity claim needed correcting — in the code, not just here.** `bool_net.py`'s module docstring still described training as computing every derivative "in a single backward pass per input sample," language that reads as *proportional to network size*, the way real backprop is. That was never true after Step 9 introduced resimulation, and this document's own comparison table below already said `O(depth² × width³)` — but that number had never actually been measured, only derived. It's now been checked empirically: timing `backward()` while sweeping width (8→64, depth fixed) and depth (4→24, width fixed) and fitting a log‑log slope gives measured exponents in the high‑2s for width and high‑1s for depth (2.6–2.9 and 1.7–1.9 across two independent machines), both climbing toward 3 and 2 respectively as the swept dimension grows (the fitted slope starts below the asymptotic value at small sizes, because `Σ(depth−k) ≈ depth²/2 − depth/2` still has a non‑negligible linear term there — see `test.py` section 2 for the full sweep). Unlike the convergence counts above, these are wall‑clock timings, not seeded computations — expect the exact decimals to vary by machine; the trend toward `width³`/`depth²` is what should reproduce. That confirms `O(depth² × width³)`, not a linear‑in‑size single pass. The module docstring has been rewritten accordingly.

**3. Is `[4,4]` genuinely too small to represent 4‑input parity exactly?** No — it's representable, it just has a lower per‑restart success rate than giving it more capacity or more restart budget:

```
Config                        Per-restart success rate (20 independent trials, full data)
────────────────────────────────────────────────────────────────────────────────────────
[4, 4]      (baseline)         5/20
[6, 4]      (wider layer 0)    4/20
[8, 8]      (much wider)      10/20
[4, 4, 4]   (extra depth)      4/20
```

`[4,4]` isn't an outlier next to `[6,4]` or `[4,4,4]` — extra depth alone doesn't help here, and extra width helps only when it's substantial (`[8,8]`, not `[6,4]`). That pattern — succeeds sometimes, comparable to other modest configs, meaningfully improved only by a much wider net — is the signature of a harder search landscape, not an unrepresentable function. The direct test: does the existing `train_with_restarts` machinery already handle this at its current default?

```
train_with_restarts(..., layer_widths=[4,4], n_restarts=10)   13/15 seeds → zero loss
train_with_restarts(..., layer_widths=[4,4], n_restarts=20)   15/15 seeds → zero loss
```

So: `[4,4]` is sufficient capacity for exact 4‑input parity. The earlier open question resolves as "needs more restarts," not "needs a different architecture" — raising `n_restarts` from 10 to 20 was enough to close the gap entirely in this sample. Worth noting this is restart‑budget evidence, not a representability proof; a config that fails across every restart tried is still consistent with a very lucky init being required, not strictly impossible.

---

### Step 13 — Boolean regularization (the Occam's razor penalty)

Once training reliably reached zero loss (Step 10), overfitting stopped being hidden: the net would memorize the training rows with roughly 45–50 active weights for a 5‑input function that needs only a handful. The objective is now:

```
objective = training_errors + λ × (number of active weights)
```

`train(..., lam=λ)` and `train_with_restarts(..., lam=λ)` use it in four places:

1. **Flip scoring:** single and pair candidates are scored by the change in the objective, not just in errors.
2. **Best‑state restore:** `train` restores the lowest‑objective state it saw, so a late random perturbation can't leave the net worse than its best.
3. **Final `prune()` pass:** a greedy pass removes any active weight whose removal lowers the objective. With λ < 1, that means "drop every connection that doesn't cost a training error."
4. **Restart selection:** with λ > 0, `train_with_restarts` runs every restart (an equally accurate but simpler net may come later) and keeps the one with the lowest objective.

`lam=0` is the default and behaves exactly as before. This was checked against weight‑level fingerprints of trained networks from the pre‑change code, and it's now pinned by a regression test.

**Results** (`test.py` section 4). Each of 8 seeds uses a different train/test split and a different training seed; `n_restarts=5`.

```
Function / split          λ=0                      λ=0.1                    λ=0.5
                          train  test  |W|         train  test  |W|         train  test  |W|
Majority n=5, 75%         99.5%  56.2%  46.6       100%   59.4%  18.4       92.2%  56.2%  10.2
Majority n=5, 50%         100%   57.0%  45.5       100%   60.9%  11.5       92.2%  60.2%   6.9
AtLeastTwo n=5, 50%       100%   64.1%  51.9       100%   68.0%   6.5       96.9%  66.4%   4.1
custom n=4, 50%           100%   57.8%  25.8       100%   64.1%   6.8       92.2%  64.1%   4.4
custom n=4, 75%           100%   68.8%  23.9       100%   90.6%   8.4       96.9%  71.9%   7.1
```

What this shows:

- **λ=0.1 is a clear improvement in every case.** Networks are 2.5–8× smaller with no loss of training accuracy, and test accuracy goes up 3–22 points. The biggest gain is `custom` at 75%, where the true function is genuinely small.
- **λ=0.5 overshoots.** It starts giving up training rows (92–97%) to get a smaller net, and test accuracy doesn't improve on λ=0.1. That's expected: once whole networks are compared, any λ accepts one extra training error in exchange for more than 1/λ fewer weights.
- **Majority is still near chance (≈60%).** A threshold function has no small description as an AND‑of‑ANDs over this architecture's literals, so "fewest weights" isn't the right bias for it. Fewer weights helps, but it isn't enough on its own.
- **Caveats:** the test sets are small (8–16 rows), so these are trends, not tight estimates. λ > 0 also costs 2–10× more wall‑clock time, because every restart runs and the pruning pass re‑checks the whole dataset for each weight. Bit‑packing (Future Plans #1) is the natural fix for that.

Parity is deliberately left out of this comparison. Every input that differs from a held‑out parity row by one bit has the opposite label, so any simplicity bias predicts it wrong: 4‑input parity on a 75% split gets 100% train / 0% test, with or without λ. That's the right answer for an Occam learner, not a bug.

---

### Step 14 — Bit‑packing the dataset (forward *and* backward)

Profiling showed about 87% of training time inside `compute_loss`. Every candidate flip is scored against the full dataset, and that meant one Python `forward()` per row. Now:

- **`PackedData`** stores the dataset column‑wise: input *i* becomes one integer whose bit *r* is that input's value on row *r*, and the labels are stored the same way. It's built once per `train()` call.
- **`forward_packed`:** an AND‑neuron's output over the whole dataset is `&` of its required inputs' masks. That's one big‑int operation per connection, however many rows there are. The loss is `popcount(output ^ labels)`.
- **`backward_packed`** runs the backward pass for every error row at once. This stays exact because every step of `backward()` (local AND derivatives, and re‑simulating a flipped signal through the downstream layers) acts on each row independently, so it can act on all rows' bits together. Each weight gets a mask of the rows where its derivative is 1, and its vote count is `popcount(mask)`. The pair search reuses these masks instead of re‑running backward on every error row.

**No behavior change, verified two ways.**
1. Across 30 trained networks (6 function/architecture/split configs × 5 seeds), the weights match the per‑row implementation bit for bit. That includes tie‑breaks: votes are inserted in the order the old per‑row loop used (first error row where the derivative is 1, then canonical weight order).
2. New tests compare `forward_packed`, `compute_loss` and `backward_packed` against per‑row `forward()`/`backward()` and brute force on random networks, including 128‑row datasets, so the masks are wider than a machine word. The per‑row functions stay in the code as the reference.

**Speed:** 3 seeds × `train_with_restarts(n_restarts=5)`, wall‑clock on one machine.

```
Case                    λ     per-row (before)   bit-packed   speedup
Majority n=5, 75%       0          12.37s           6.93s       1.8×
AtLeastTwo n=5, 50%     0           0.39s           0.15s       2.6×
custom n=4, 75%         0           0.45s           0.04s      11×
Parity n=4, full        0          26.84s          10.61s       2.5×
Majority n=5, 75%       0.1        31.86s           2.18s      14.6×
AtLeastTwo n=5, 50%     0.1         7.38s           0.78s       9.5×
custom n=4, 75%         0.1         1.68s           0.43s       3.9×
Parity n=4, full        0.1        41.88s           9.99s       4.2×
```

The λ>0 runs gain the most, because pruning is almost entirely loss evaluations. That was Step 13's cost caveat, now mostly paid off.

**Where the remaining time goes.** In the λ=0 majority case, about 80% is now the pair‑search pre‑filter. For each of O(active²) candidate pairs it flips both weights, runs a per‑row `forward()` on the first error row, and calls a full‑network `has_contradiction()`. Bit‑packing doesn't touch that loop. The obvious fixes are a single‑row `forward_packed`, a contradiction check limited to the two flipped neurons, and incremental re‑evaluation of only the neurons a flip affects. Those are the next target. The `O(depth² × width³)` re‑simulation inside backward is still there too; it's now paid once per step instead of once per error row. *(The pair pre‑filter was fixed in Step 21.)*

---

### Step 15 — A smoothness regularizer, an ensemble, and two baselines (mostly a negative result)

Step 13's weight‑count penalty helped, but it is a crude idea of "simple". This step tested two alternatives, and tuned and confirmed them on separate seeds.

**1. Total influence (`mu`).** `I(f) = E_x[ #{i : f(x) ≠ f(x⊕eᵢ)} ]` is the expected number of input bits whose flip changes the output. It is the Boolean derivative `∂f/∂xᵢ` averaged over inputs and summed over variables: the Boolean version of a smoothness or Lipschitz penalty. It is measured on *all* inputs, not just training rows, so it constrains the network's behavior on unseen rows. Bit‑packed, flipping `xᵢ` on every row at once is just swapping the `xᵢ`/`¬xᵢ` masks, so it costs `n+1` packed forward passes. `train(..., mu=μ)` adds `μ × I(f)` to the objective and finishes with `polish()`, a greedy pass over all safe single flips (additions as well as removals).

**2. Ensemble.** `train_ensemble()` returns the majority vote of 9 independently trained networks.

**3. Live‑weight counting was checked and dropped.** After λ=0.1 training, 30/30 networks had zero weights outside the output's cone of influence: pruning a dead weight never costs an error, so `prune()` already removes them all. Counting only live weights would change nothing.

**Method.** Configs were tuned on seeds 100–119, then the chosen ones were run on fresh seeds 200–219 (new splits and new training seeds). Only the fresh‑seed numbers are quoted below. μ = 0.25, 0.5 and 1.0 gave identical results on the tuning seeds, so μ=0.5 stands in for all of them. A one‑flip change in influence is far too small to outweigh a training error, so in practice μ only acts as a tie‑breaker among networks that fit the data equally well.

**Results** (test accuracy, mean ± standard error over 20 seeds; `test.py` section 5):

```
                         majority  nearest   none   λ=0.1   μ=0.5   λ=0.1   ensemble(9)
                         label     neighbour                        +μ=0.5  λ=0.1
Majority n=5, 75%         41.2      49.4     52.5   55.0    49.4    51.9    53.8   (±2–3)
Majority n=5, 50%         44.1      58.8     55.9   60.0    53.1    58.1    59.7   (±1–2)
AtLeastTwo n=5, 50%       82.5      77.5     72.5   71.6    83.1    75.0    71.2   (±1–2)
AtLeastThree n=6, 50%     65.8      69.4     65.9   70.5    68.6    68.6    69.1   (±1–1.6)
custom n=4, 50%           48.8      63.1     55.0   71.2    53.1    61.9    65.0   (±3–4.5)
custom n=4, 75%           55.0      66.2     62.5   87.5    66.2    92.5    87.5   (±4–6)
```

What this shows:

- **The influence penalty is essentially a "predict the common label" bias.** Its one clear win (AtLeastTwo, 72→83%) only matches the trivial predict‑the‑majority‑label baseline (82.5%). That function is 1 on 26 of 32 inputs. Minimizing influence over the whole domain is cheapest when the unseen region is constant, because a constant region contributes no influence except at its boundary with the training rows. On balanced targets (majority, custom) it pushes learned influence further *below* the target's (e.g. 1.36 vs 1.88) and hurts test accuracy. That makes it the wrong notion of smoothness here, and **not recommended**. The code stays in, tested, as a documented negative result.
- **λ=0.1 remains the best general default.** It is best or tied for best on 5/6 cases, and it beats nearest neighbour where the target has a small description (custom: 71 vs 63, 87.5 vs 66). λ=0.1+μ=0.5 scored 92.5% on custom 75%, but that is within one standard error of λ=0.1 and worse everywhere else.
- **The ensemble adds nothing** over a single λ=0.1 network on these sizes. It is kept as a cheap tool.
- **Nobody learns majority from 16–24 rows.** Every method, including nearest neighbour, is near chance. The majority‑label baseline is even *below* 50%, because when a balanced function is split, the held‑out rows lean toward the label that is rarer in training. Some targets just don't have enough data here.
- **AND/OR circuits don't beat nearest neighbour across the board.** On AtLeastTwo, both trivial baselines beat every circuit learner. This is the honest bar future changes have to clear.

---

### Step 16 — A real dataset: the MONK's problems

Toy truth tables can only say so much. The MONK's problems (Thrun et al., 1991; UCI ML Repository, CC BY 4.0) are the classic benchmark for exactly this kind of learner. There are 6 categorical attributes (432 possible inputs), each problem has a fixed official train/test split, and the test set is the entire domain. `datasets.py` one‑hot encodes the attributes into **17 Boolean inputs** (34 after complement augmentation), far more than anything trained so far. A test checks the loaded labels against the documented target concepts:

```
MONK-1: (a1 = a2) or (a5 = 1)                          → a 4-term DNF over the one-hot bits
MONK-2: exactly two of {a1..a6} equal 1                → threshold-like, like majority
MONK-3: (a5 = 3 and a4 = 1) or (a5 ≠ 4 and a2 ≠ 3)     → 2-term DNF, 5% label noise in train
```

The baselines are in `baselines.py`, with no sklearn dependency. The decision tree is an ID3‑style binary tree over the one‑hot bits; it is not the multiway ID3 used in the original 1991 comparison, so published ID3 figures don't transfer.

**Results** (`test.py` section 6). BoolNet uses `train_with_restarts(n_restarts=5)` over 10 training seeds and shows mean ± standard error (and the best seed). The baselines are deterministic.

```
                      majority  nearest   decision   BoolNet [8,4]              BoolNet [12,6]
                      label     neighbour tree       λ=0          λ=0.1         λ=0.1
MONK-1        train    50.0     100       100        79.8         92.7          93.0
              test     50.0      83.8      92.6      76.9 ± 5.8   88.8 ± 2.9    86.5 ± 2.7   (best: 100)
MONK-2        train    62.1     100       100        65.0         75.4          77.4
              test     67.1      72.2      86.6      67.2 ± 0.4   66.5 ± 0.8    67.8 ± 0.8
MONK-3        train    50.8     100       100        80.3         94.7          93.2
(noisy)       test     47.2      87.5      89.8      80.3 ± 7.0   96.6 ± 0.8    93.8 ± 2.3   (best: 100)
```

What this shows:

- **MONK-3 is a genuine win.** At 96.6% ± 0.8, BoolNet beats both the tree (89.8%) and nearest neighbour (87.5%) by a margin well outside the error bar. Its ~95% training accuracy is what you'd hope for with 5% label noise: it mostly *declines to memorize* the 6 noisy rows that the tree and nearest neighbour fit exactly.
- **MONK-1 is limited by the search, not the model.** Individual seeds reach 100% test accuracy, which is the exact concept, but training accuracy averages 93%. The search often fails to fit the training data at all, even though a small network that fits it perfectly exists. The tree's 92.6% is ahead of the mean.
- **MONK-2 fails, like majority did.** BoolNet stays at the 67% you get from always predicting the common label and can't even fit the training data. "Exactly two of six" has no compact AND‑of‑ANDs form.
- **Wider is worse and 6–8× slower.** `[12,6]` searches a bigger space and does no better than `[8,4]` on any problem. *(Step 43: with Step 35's rewrites this turns around for MONK‑2. `[16,8,8]` fits its training set in 27 of 40 runs and `[8,4,4]` in 3, at no loss on unseen rows.)*

**A fix along the way: `train()` now always returns its best state.** Previously, with λ=0, a run that never reached zero loss returned whatever state it ended in, often right after a random perturbation had made things worse. It now restores the lowest‑loss state it saw. A test pins this down by recording the loss at every step: the old code fails it (seed 2 ended at 18 errors after having reached 16). Runs that reach zero loss were never affected, so every convergence count in this README is unchanged. Re‑running Steps 13 and 15 changed a single cell, by 0.2 points.

**Correcting the first hypothesis.** λ=0.1's big training‑accuracy advantage on MONK's (93% vs 80%) is **not** from that best‑state restore: the restore alone moved λ=0 from 77.4% to 79.8% training. λ=1e‑9 reproduces λ=0.1's numbers exactly, so the weight penalty's size doesn't matter. By elimination, the cause is how flips are scored:

- The restore now applies to both settings.
- Both run every restart, since neither reaches zero loss.
- The final prune can't raise training error.

With λ > 0, a flip that changes no training row's prediction but removes a weight scores +λ instead of 0, so it's accepted as progress. With λ = 0 the search sees no improving flip, counts itself stuck, falls back to random perturbations, and gives up after 5. So on MONK's the penalty matters less as an Occam prior than as **a way for the search to keep moving when the error count is flat**. *(Step 17 tested this directly and found it is only part of the story.)*

**What this points to next:** the search, not the objective. Seeds that reach 100% on MONK-1 exist, but the search finds them unreliably, and bigger networks make it worse. Candidate directions:
- deliberate neutral moves (accept zero‑change flips, with a tabu list to avoid cycling);
- a smarter escape than random perturbation;
- more restarts now that each one is cheap;
- the pair‑search speedup from Step 14, which these 34‑input layers make much more pressing.

---

### Step 17 — Neutral moves, isolated: only part of why λ helps the search

Step 16 concluded, by elimination, that λ > 0 trains better on MONK's because it turns error‑neutral, weight‑removing flips into accepted moves. `train(..., neutral=...)` tests that directly. When no candidate strictly improves the objective, it accepts a neutral one instead of falling through to pair search or random perturbation:

- `"remove"` accepts only neutral removals: exactly the extra move λ > 0 allows.
- `"any"` accepts any neutral flip that isn't in a 20‑entry tabu list of recent flips.

It is off by default, so default behavior is unchanged (verified by fingerprint).

**Results** (`test.py` section 7; MONK's, `[8,4]`, 10 seeds; train accuracy / test accuracy / final active weights):

```
                            MONK-1                 MONK-2                 MONK-3 (noisy)
λ=0                         79.8 / 76.9 /  99      65.0 / 67.2 / 111      80.3 / 80.3 / 106
λ=0 + neutral removals      85.5 / 80.4 /  99      64.9 / 67.2 / 113      87.0 / 88.9 / 104
λ=0 + any neutral move      86.0 / 79.1 / 100      65.0 / 67.1 / 113      87.0 / 88.9 / 104
λ=1e-9                      92.7 / 88.8 /  14      75.4 / 67.0 /  23      94.7 / 96.6 / 12
λ=0.1                       92.7 / 88.8 /  14      75.4 / 66.5 /  22      94.7 / 96.6 / 12
```

What this shows:

- **Neutral moves explain part of the gap, not all of it.** On MONK‑1 and MONK‑3 they recover about half of λ's training‑accuracy gain (+6–7 of +13–14 points). On MONK‑2 they recover none of it. Step 16's by‑elimination conclusion was incomplete.
- **The size column shows the rest.** With neutral moves the networks still end with about 100 active weights; with any λ > 0 they end with 12–23. Neutral removals only fire when the search is stuck. λ instead prefers removals at *every* step, whenever two flips fix the same number of errors, so the network stays small throughout training. **Working hypothesis (not yet isolated): sparse networks are easier to search.**
- **Adding neutral moves to λ > 0 is a no‑op.** Every single flip changes the weight count by ±1, so with λ > 0 no flip ever scores exactly 0, and the rows are identical. A tiny λ already supersedes the neutral‑move option; it stays in the code (tested, off by default) as a documented result.

**Next, if the sparsity hypothesis holds:**
- **Initialize sparser.** Each neuron currently includes each input signal (as `x` or `¬x`) with probability 2/3, so networks start dense, at roughly 100 weights on MONK's.
- **Make λ = 1e‑9 the default.** It costs essentially nothing in fit, and it would be a deliberate behavior change.

---

### Step 18 — Sparse initialization: where the search starts is what matters

Step 17's hypothesis was that sparse networks are easier to search. `BooleanNetwork(..., density=d)` tests it from the other direction: start sparse instead of relying on λ to make the network sparse. `density` is the probability that a neuron uses each input signal (as `x` or `¬x`). The original init corresponds to 2/3 and is still the default (`density=None` keeps its exact random sequence, which a test pins). On MONK's `[8,4]`, the default starts with about 115 active weights; density 0.3 starts with 56, 0.15 with 33, and 0.05 with 20.

**Results** (`test.py` section 8; 10 seeds; test accuracy mean ± standard error, with train accuracy in parentheses):

```
                         MONK-1                  MONK-2                  MONK-3 (noisy)
decision tree            92.6        (100)       86.6        (100)       89.8        (100)
λ=0, default init        76.9 ± 5.8  (79.8)      67.2 ± 0.4  (65.0)      80.3 ± 7.0  (80.3)
λ=0, density 0.3         97.6 ± 1.3  (99.2)      71.8 ± 1.9  (80.0)      96.6 ± 0.3  (95.7)
λ=0, density 0.15        97.1 ± 1.2  (98.5)      76.2 ± 1.2  (85.7)      95.9 ± 0.4  (96.3)
λ=0, density 0.05        98.7 ± 1.0  (99.6)      79.9 ± 1.2  (87.3)      96.0 ± 0.6  (96.1)
λ=1e-9, default init     88.8 ± 2.9  (92.7)      67.0 ± 0.8  (75.4)      96.6 ± 0.8  (94.7)
λ=1e-9, density 0.05     99.0 ± 1.0  (99.6)      79.4 ± 2.1  (88.3)      95.7 ± 0.9  (97.0)
```

What this shows:

- **Sparse initialization is the biggest single improvement so far.** MONK‑1 goes from 77% to about 99% test, clearly beating the decision tree (92.6%), so the network now usually recovers the exact concept. MONK‑2, which looked hopeless (stuck at the 67% of predicting the common label), climbs to about 80%. That beats nearest neighbour (72.2%) but is still behind the tree (86.6%). MONK‑3 holds its ~96%, now without needing λ.
- **The hypothesis was close but not quite right.** With a sparse start, λ=0 ends with 40–90 active weights, yet it trains as well as λ=1e‑9, which ends with about 15. So what matters is *starting* sparse, not *staying* sparse. A plausible reason: a dense AND‑neuron is false on almost every row, so almost no single flip changes its output and backprop finds few useful candidates. A sparse neuron fires often, so the derivative signal is rich. *(Step 21 measured this and confirmed it.)*
- **λ is now mostly redundant for fitting.** Its training advantage at the default init (Steps 16–17) disappears once the start is sparse. It still makes the final network 3–4× smaller, which makes the learned formula much easier to read.
- **Cost:** sparse MONK‑2 runs are 5–7× slower (150–220 s), because the search keeps making progress instead of giving up early.

**Not yet checked:** whether a sparse start hurts the toy benchmarks. Parity in particular needs neurons with many literals, which a sparse start has to build up one flip at a time. That has to be measured before `density` gets a new default, which would also be a deliberate behavior change.

---

### Step 19 — Sparse initialization doesn't hurt the toy benchmarks

Before changing any default, Step 18's open question had to be answered: does a sparse start hurt the small problems, especially parity, whose neurons need many literals? (`test.py` section 9.)

**Fitting** (single `train()` runs, no restarts, full truth table; runs reaching zero loss out of 40):

```
                          default   0.3     0.15    0.05
XOR (n=2)    [4,4]        40        40      40      40
Parity (n=3) [4]          39        40      38      39
Parity (n=3) [6,4]        34        35      37      37
Parity (n=4) [4,4]         7        13       3       7
Majority (n=3) [4,4]      35        38      34      37
```

**Generalization** (Step 15's cases, confirmation seeds 200–219, `n_restarts=5`; test accuracy ± standard error; training accuracy was 99.4–100% everywhere):

```
                        λ=0                                               λ=0.1
                        default     0.3         0.15        0.05          default     0.3         0.15        0.05
Majority n=5, 75%       52.5±2.7    51.2±2.9    51.2±2.4    48.1±2.3      55.0±3.1    53.1±2.5    55.0±3.1    54.4±2.9
Majority n=5, 50%       55.9±1.9    57.8±1.4    57.8±2.0    57.5±1.8      60.0±1.2    61.6±1.5    61.9±1.8    59.4±1.5
AtLeastTwo n=5, 50%     72.5±2.2    70.9±2.5    68.8±2.6    67.8±1.7      71.6±1.9    72.5±1.7    72.2±1.9    72.2±1.5
AtLeastThree n=6, 50%   65.9±1.1    67.7±1.3    66.4±1.8    66.7±1.5      70.5±0.9    69.8±1.3    70.6±1.2    69.1±0.9
custom n=4, 50%         55.0±3.4    59.4±4.4    64.4±4.1    56.2±3.7      71.2±4.1    71.2±4.1    70.0±4.4    65.6±4.0
custom n=4, 75%         62.5±6.2    73.8±5.0    73.8±5.9    78.8±5.2      87.5±5.9    96.2±3.8    97.5±2.5    91.2±4.9
```

What this shows:

- **No meaningful harm.** Fitting rates are unchanged within noise. The parity‑4 column (7 / 13 / 3 / 7 of 40) bounces around; none of those differences are significant at 40 runs. Almost every generalization difference is within 1–2 standard errors.
- **The one consistent signal is positive.** `custom` at 75% improves at every sparse density, with or without λ (best: 97.5% ± 2.5 vs 87.5% ± 5.9 at λ=0.1, density 0.15).
- **This is expected at this scale.** With only 2–6 input signals per layer, "dense" and "sparse" neurons differ by just a literal or two. Density only bites at MONK's scale (17 inputs), where the default init starts each neuron with about 11 literals.

Together with Step 18, this makes a sparse default safe, and a large improvement wherever inputs are wide. Changing the default would be a deliberate behavior change: it changes the golden fingerprint, and every number measured with the dense default would then describe the old default.

---

### Step 20 — Sparse initialization is now the default

Based on Steps 18–19, `BooleanNetwork`, `train_with_restarts` and `train_ensemble` now default to `density=0.05` (`bool_net.DEFAULT_DENSITY`). Each neuron starts with roughly one literal and the search builds up from there. Among the densities tested, 0.05 was best on MONK‑1 and MONK‑2 and neutral on the toy benchmarks.

**This is a deliberate behavior change.** Every number in Steps 1–19 was measured with the original dense init (density 2/3), and those numbers stay as they are, as a record of what was measured. To reproduce them:

- `density=None` selects the original init with its exact random sequence. A test pins it to a fingerprint taken from the very first version of the code.
- `test.py` sections 1–8 pass `density=None` explicitly, so rerunning them still reproduces the README's numbers. The 30‑run behavior fingerprint used throughout this README is unchanged under `density=None`.
- The golden‑fingerprint test now pins both behaviors: dense (`density=None`) and the new sparse default.

Expect results under the new default to look like Step 18's sparse rows, e.g. MONK‑1 ≈ 99% test vs 77% before. Expect training to sometimes take longer, because the search keeps making progress instead of stalling.

---

### Step 21 — Pair search ~5× faster, and why dense starts were dead

**The bottleneck.** Profiling a sparse‑default MONK‑2 run (124 s) put about 100 s in the pair‑flip pre‑filter. For every pair of candidate weights it flipped both, ran a per‑row `forward()` on the first error row, ran a full‑network `has_contradiction()` scan, and flipped them back: 2.66 M of each in one run. A further ~8 s went to recomputing the unchanged "before" objective for every candidate scored.

**The fix** (`_pair_prefilter`) makes three changes. All are exact:

1. **Output check via backprop.** After flipping the first weight `wa`, one single‑row `backward_packed()` gives `∂f/∂w_b` for *every* second weight at once. The joint flip changes the output iff `out(wa) XOR ∂f/∂w_b ≠ original output`. That's one backward pass per `wa` instead of one forward pass per pair, and it's exact because backward is exact (verified against brute force since Step 9).
2. **Contradiction check in O(1).** A flip touches one (neuron, signal) pair, so the network's conflict count after flipping `w_b` is the count after `w_a`, minus that pair's old conflict bit, plus its new one.
3. **Cached "before" objective** in single‑ and pair‑flip scoring.

The original pre‑filter is kept as `_pair_prefilter_reference`. A test checks the two give identical candidate lists, in the same order, on random networks, including ones that already contain a contradiction. A deliberately broken conflict count makes that test fail. End‑to‑end training fingerprints match the previous commit in all four combinations of dense or sparse start and λ = 0 or 0.1, including a MONK‑1 run. Training decisions are unchanged.

**Speed** (`train_with_restarts(n_restarts=3)`, sparse default; old and new code run side by side on the same machine):

```
MONK-1     3.6 s → 0.7 s   (5.1×)
MONK-2    39.8 s → 7.1 s   (5.6×)
MONK-3     8.0 s → 1.7 s   (4.7×)
Parity‑4  11.4 s → 2.7 s   (4.2×, 10 seeds × 10 restarts)
```

**Why dense starts were dead, now measured.** While benchmarking, dense‑init MONK's runs finished in a fraction of a second. They weren't fast; they were *giving up*. Here is what a run looks like at step 1, and how often a single `train()` run gives up within 6 steps without fitting (40 runs each):

```
                     layer‑0 neuron fires on   candidate weights at step 1   gave up within 6 steps
MONK‑1  dense (2/3)          0.1% of rows               1.9                        27/40
        sparse (0.05)       39.7%                      59.2                         0/40
MONK‑2  dense (2/3)          0.1%                       3.8                        28/40
        sparse (0.05)       39.6%                      67.8                         0/40
MONK‑3  dense (2/3)          0.1%                       3.2                        27/40
        sparse (0.05)       39.8%                      55.3                         1/40
```

A dense AND‑neuron with about 11 of 17 signals required is false on essentially every row. So almost no single or pair flip changes any output, backprop returns a handful of candidates, nothing improves, and after 5 random perturbations the run stops. Two‑thirds of dense runs on MONK's were dead on arrival. This confirms Step 18's explanation for why sparse starts work. It also *plausibly* explains Steps 16–17: with so few candidates, λ's weight‑removing moves and the neutral moves may have mattered mainly by keeping otherwise dead runs moving. That part is untested.

(Small cleanup found along the way: `train()` computed the error mask twice per step; it now computes it once. No behavior change, fingerprint verified.)

---

### Step 22 — MONK‑2: the search has two blind spots (and a failed fix)

MONK‑2 ("exactly two of a1..a6 equal 1") was the one benchmark where BoolNet still trailed the decision tree (~80% vs 86.6%). The first question was whether that is a capacity, search or generalization problem.

**It's representable.** Hand‑built networks compute MONK‑2 with **0 errors** on all 432 inputs:
- `[15]` is the 15‑term DNF: one AND‑neuron per pair, e.g. `a1=1 ∧ a2=1 ∧ ¬a3=1 ∧ ¬a4=1 ∧ ¬a5=1 ∧ ¬a6=1`.
- `[6,15]` has layer 0 pass the six `ak=1` bits through, and layer 1 form the pairs.

**But the search can't find it even with every answer given.** Trained on the *full* 432‑row table, so generalization plays no part (3 seeds × 3 restarts, `max_steps=1000`):

```
[8,4]    67.1  67.1  67.1        ← exactly "always output 0" (142/432 rows are positive)
[16,8]   69.9  67.1  79.2
[6,15]   32.9  32.9  32.9        ← exactly "always output 1"
[15]     91.7  91.7  90.7
[20]     91.2  90.3  32.9
```

**Diagnosis: two mirror‑image traps.** Both come from what the Boolean derivative is: *would flipping this one weight, alone, flip the output?* Redundancy hides that.

1. **AND gated on a dead signal** (`[8,4]`, `[16,8]`). At init, one layer‑0 neuron fired on 0% of rows. With one‑hot inputs, requiring two values of the same attribute (e.g. `a1=1 ∧ a1=2`) can never be true, which is a contradiction the `x ∧ ¬x` check can't see. The initial network outputs 1 on far too many rows. The quickest loss reduction is to make every output neuron require that dead neuron: steps 1–4 do exactly that, gaining 44 + 38 + 10 + 4 errors, and arrive at "always 0". From there, **only 3 of 304 possible flips change anything at all**, so the run stops after 5 random perturbations. Every step was a genuine loss improvement, so greedy search will always walk into this.
2. **OR saturation** (`[6,15]`, one `[20]` run). At init the `[6,15]` net outputs 1 on all 432 rows, with **at least 4 active output neurons on every row**. Turning one neuron off can't change an OR that three others still hold at 1, so **0 of 399 weights have a nonzero derivative**. The run is dead at step 1. Wider final layers make this more likely, which also helps explain why bigger networks kept doing worse (Steps 16, 18).

**Failed fix: a dead‑neuron penalty (removed from the code).** The idea was to make trap 1 impossible: add a cost larger than the entire dataset's loss for every neuron that fires on no training row. Then killing a neuron is never accepted, reviving one is always rewarded, and an unneeded neuron can still be dropped legitimately by disconnecting it at the output (a move backprop can see and undo). It was implemented inside `Objective`, so single flips, pairs, neutral moves and polishing all respected it:

```python
# Objective.__call__, with dead_penalty=True
out, dead = net.forward_packed_dead(self.pd)   # packed forward that also counts
                                               # neurons firing on zero rows
v = popcount((out ^ y) & full) + (n_rows + 1) * dead
```

Full‑table fit, same setup as above (without → with the penalty):

```
[8,4]    67.1  67.1  67.1   →   72.7  74.1  68.1
[16,8]   69.9  67.1  79.2   →   83.1  77.8  69.9
[6,15]   32.9  32.9  32.9   →   32.9  32.9  32.9
[15]     91.7  91.7  90.7   →   76.4  76.2  79.2
[20]     91.2  90.3  32.9   →   88.2  76.9  32.9
```

It helped the two‑layer nets a little, did nothing for OR saturation (it can't: no neuron there is dead), and made the one‑layer nets clearly *worse*. It was never close to fitting a function that is known to be representable. It treated a symptom of trap 1 only, so it was removed rather than kept as an option.

**What the failure points to.** Both traps are plateaus on which the loss can't tell a useful move from a useless one. Real‑valued networks don't have this problem, because the gradient still says *how close* a unit is to switching. The next experiment adds that missing signal: a "Boolean margin", measuring how far each wrong row is from flipping, used as a tie‑breaker so it never trades away an actual error. This is the same idea as the make/break counts in WalkSAT‑style SAT solvers.

---

### Step 23 — A Boolean margin, and the escape budget: the first exact fit of MONK‑2

**The margin** (`train(..., margin=True)`, single‑layer networks only for now; prototype). For each misclassified row, it counts how far the row is from being fixed:

- **False positive** (output 1, label 0): the number of connected output neurons firing on the row. All of them must be switched off, and switching one off is progress even while the OR still outputs 1. This targets OR saturation.
- **False negative** (output 0, label 1): over all neurons, the fewest required literals that are false on the row, plus 1 if that neuron isn't connected to the output. That is the neuron closest to firing.

The sum over error rows is added to the objective with a weight small enough that a whole dataset's worth of margin is worth less than one training error. It is a strict tie‑breaker: it never trades away an actual error (a test checks this). On a plateau, backprop returns few or no candidates, because every derivative is 0. So when the margin is on and no backprop candidate improves, every safe flip is scored too.

**First result: mixed.** Full‑domain MONK‑2 fit (all 432 rows; 3 seeds × 3 restarts, `max_steps=1000`):

```
[15]   without margin   91.7  91.7  90.7
       with margin      87.0  87.7  89.4        (~4× slower)
[20]   without margin   91.2  90.3  32.9
       with margin      94.0  81.0  79.6        ← escapes the "always 1" trap, but not uniformly better
```

**Why: no run used its step budget.** Traces show every run ended *stuck* after 6–81 steps. The margin does give direction: a `[15]` start that is dead without it, stuck at 290 errors from step 1, reaches 136 with it. But it descends more greedily into a strict local minimum, where no single flip improves errors *or* margin. `train()` then allows only **5** consecutive random perturbations before giving up. That limit was hard‑coded; it is now `train(..., max_stuck=5)`, with the default unchanged (fingerprint verified).

**With `max_stuck=50`** (`max_steps=3000`; same seeds):

```
                          max_stuck=5            max_stuck=50
[15]   without margin     91.7  91.7  90.7   →   92.6  94.0  94.0
       with margin        87.0  87.7  89.4   →   96.8  92.1  94.9
[20]   without margin     91.2  90.3  32.9   →   94.7  96.3  97.2
       with margin        94.0  81.0  79.6   →  100.0  96.8  96.3
```

What this shows:

- **The escape budget is the main lever.** Letting runs keep perturbing lifts every configuration by 3–6 points and rescues the always‑1 trap (32.9 → 97.2), even with no margin at all.
- **With a real escape budget, the margin helps.** It adds about 1–3 points on average, and it produced **the first exact fit of MONK‑2** (`[20]`, 100% of all 432 rows). This is a function the search had never come close to fitting before (Step 22: 33–92%).
- **Caveats.** 3 seeds per configuration is suggestive, not conclusive: one `[15]` margin seed is still below its no‑margin counterpart. Cost is real: 9 runs took 8.5–25 minutes on one core, and the margin roughly doubles it. The margin exists only for single‑layer networks; the two‑layer version ("how many flips from switching" through a hidden layer) is recursive and not yet defined.

**Not yet tested:** whether better *fitting* turns into better *generalization* on the official MONK‑2 split (169 training rows), where BoolNet is at ~80% and the decision tree at 86.6%. Fitting the full table only shows the search can find the concept when every answer is given.

---

### Step 24 — MONK's with configuration chosen on validation (the honest number)

Steps 16–23 compared fixed configurations on the MONK's test sets. Choosing among them by looking at those numbers would be tuning on test, because each test set is the entire 432‑input domain. `test.py` section 10 does it properly. For each problem and each of 10 seeds:

1. Split the official training rows 75/25 into *fit* and *validation*.
2. Train six candidate configurations on *fit* and pick the best on *validation*, ties going to the cheaper one.
3. Retrain the winner on the full official training set and score it on test once.

The candidates were `[8,4]` (the current default); `[8,4]`, `[15]` and `[20]` with `max_stuck=50`; and `[15]` and `[20]` with `max_stuck=50` plus the margin. All use the sparse default init and λ=0.

**Result (test accuracy, mean ± standard error over 10 seeds):**

```
                 decision tree   nearest neighbour   BoolNet (chosen on validation)
MONK-1               92.6             83.8               99.3 ± 0.4
MONK-2               86.6             72.2               81.0 ± 1.5
MONK-3 (noisy)       89.8             87.5               95.5 ± 1.3
```

**Each configuration fixed** (for reference only; *not* used for selection):

```
                        MONK-1                    MONK-2                    MONK-3
                        val   test       s/run    val   test       s/run    val   test       s/run
[8,4]                   87.1  97.1±1.4     1.6    71.9  75.2±1.5    14.8    90.0  96.6±0.6     3.2
[8,4] stuck50           92.9  99.0±0.8     6.5    71.2  80.9±1.4    79.5    90.0  94.7±0.5    76.6
[15] stuck50            91.6  97.7±0.6     0.5    64.4  84.4±0.8    75.5    80.0  91.4±1.2    96.8
[20] stuck50            89.4  96.5±0.7     1.5    65.3  85.0±1.0    98.7    82.9  89.4±1.2   127.1
[15] stuck50 margin     95.2  99.3±0.3     0.6    67.9  82.5±1.1   710.0    81.3  92.2±1.2   859.0
[20] stuck50 margin     96.1  98.3±0.9     1.6    65.6  82.6±1.2  1067.8    85.5  92.8±1.0  1132.0
```

What this shows:

- **MONK‑1 and MONK‑3 are clear wins** that survive honest selection. BoolNet beats the decision tree by about 7 and 6 points, with small error bars.
- **MONK‑2 still trails the tree** (81.0 vs 86.6), and *validation is part of the reason*. Wide networks with a larger escape budget reach 84–85% on test, close to the tree. But they score *lowest* on validation (64–65%, vs 72% for `[8,4]`), so the procedure rarely picks them. A 43‑row validation split carved from 169 training rows ranks MONK‑2's configurations in the wrong order. The 85% is not a claimable result, because it comes from looking at test.
- **The margin does not improve generalization.** On MONK‑2 it is slightly worse than the same widths without it (82.5–82.6 vs 84.4–85.0), and it costs about 10× the time (12–19 minutes per run). Its one gain is MONK‑1 `[15]` (99.3 vs 97.7, about 2 standard errors). It made *fitting* possible in Step 23, but that didn't turn into better *test* accuracy here.
- **On noisy MONK‑3, capacity hurts.** Wide networks fit 97–98.5% of training rows, more than the ~95% that is clean, so they are memorizing noise, and test drops to 89–93%. The default `[8,4]` stays best (96.6%), and validation does prefer it.
- **The escape budget helps MONK‑2 but not MONK‑3.** On MONK‑3, `max_stuck=50` costs about 2 points (96.6 → 94.7), plausibly for the same reason: more search, more noise fitted. Fitting harder is only good when the labels are clean.

**Open:** more reliable model selection (k‑fold cross‑validation instead of one 25% holdout) is the obvious next step for MONK‑2. So is regularizing wide networks against noise (λ, or the Step 13 prune) for MONK‑3‑like data. Neither has been tested. *(Step 43: pruning makes networks trained on noisy MONK‑3 worse, by 1.2–2.7 points.)*

---

### Step 25 — 5‑fold cross‑validation: the final MONK's numbers

Step 24's single 25% holdout (43 rows for MONK‑2) ranked MONK‑2's configurations in the wrong order. `test.py` section 11 replaces it with **5‑fold cross‑validation** on the official training set: every training row is used for validation exactly once, and each configuration is scored by its mean fold accuracy. The winner is retrained on the full training set and tested once. There are 10 seeds, and each gets its own fold assignment and training seeds. The margin was dropped from the candidates (Step 24: slow, no generalization benefit), leaving `[8,4]`, and `[8,4]`, `[15]`, `[20]` with `max_stuck=50`.

**Result (test accuracy, mean ± standard error over 10 seeds):**

```
                 decision tree   single holdout (Step 24)   5-fold CV
MONK-1               92.6             99.3 ± 0.4            98.1 ± 1.0
MONK-2               86.6             81.0 ± 1.5            82.5 ± 1.8
MONK-3 (noisy)       89.8             95.5 ± 1.3            96.9 ± 0.5
```

**Does CV rank configurations the way test does?** (Shown for reference only; test was never used for selection.)

```
                    MONK-1                  MONK-2                  MONK-3
                    CV         test         CV         test         CV         test
[8,4]               94.7±0.9   97.2±1.2     68.0±1.7   76.9±2.1     92.4±0.3   97.1±0.5
[8,4] stuck50       96.9±0.7   98.8±0.8     74.8±1.3   81.9±1.8     91.1±0.4   95.6±0.3
[15]  stuck50       94.5±0.6   97.5±0.8     69.7±1.2   82.5±1.0     83.2±1.0   90.3±0.7
[20]  stuck50       94.1±0.7   96.2±1.0     70.6±1.5   83.2±1.4     81.1±0.8   89.9±1.0

chosen by CV:   MONK-1 [8,4] stuck50 ×8, [15] stuck50 ×2
                MONK-2 [8,4] stuck50 ×8, [8,4] ×1, [20] stuck50 ×1
                MONK-3 [8,4] ×9, [8,4] stuck50 ×1
```

What this shows:

- **CV ranks the configurations sensibly on all three problems.** On MONK‑1 and MONK‑3 it picks the test‑best configuration almost every time. On MONK‑2 it picks `[8,4] stuck50`, which is within about 1 point (one standard error) of the wide networks on test, so that is effectively a tie.
- **MONK‑2's remaining gap is real, not a selection artifact.** With fresh training seeds the wide networks score 82.5–83.2% on test, not Step 24's 85.0%; part of that was seed luck. Even the best *fixed* configuration trails the decision tree by 3–4 points. "Exactly two of six" is a counting concept, the same weakness as majority (Step 15). The search can now *fit* it (Step 23), but generalizing it from 169 rows favors the tree's bias. *(Step 43: only on this split. 39% of the test rows are also training rows, which the tree has memorized, and this split suits the tree. On 40 random splits `[8,4] stuck50` gets 74.9% of the unseen rows and the tree 66.5%.)*
- **Final standing on the MONK's problems**, with selection done properly: BoolNet beats the decision tree on **MONK‑1 (98.1 vs 92.6)** and **noisy MONK‑3 (96.9 vs 89.8)**, and trails it on **MONK‑2 (82.5 vs 86.6)**. It beats nearest neighbour on all three (83.8 / 72.2 / 87.5).


### Step 26 — The one‑pass Boolean chain rule, measured: what it is and when it is exact

Since Step 11 the backward pass has been exact but is not really backprop. For every hidden signal it flips the signal and re‑simulates everything downstream, which costs one forward pass per signal instead of one backward pass for all of them. This step builds the real thing, a single backward sweep, and measures it against the exact pass during actual training.

**The rule.** Real backprop's single pass comes from linearity. A Boolean flip is a finite change, and for an AND gate

```
Δ(a ∧ b)  =  b·Δa  ⊕  a·Δb  ⊕  Δa·Δb
```

The first two terms are linear and can be run backward. The cross term `Δa·Δb` cannot: it appears when two inputs of one gate change at the same time. Dropping it gives the chain rule over GF(2): **∂f/∂p = XOR over every path p → output of the AND of the local derivatives along that path.** In this network, a hidden signal's sensitivity becomes

```
sens_prev[p]  =  ⊕_j  sens[j] ∧ ∂h_j/∂p
```

where `∂h_j/∂p` is 1 when neuron `j` reads `p` (as `p` or `¬p`) and all of its other required inputs are 1. `BooleanNetwork.backward_packed_onepass()` implements this. It never re‑simulates, so its cost grows linearly with depth, like real backprop. `combine="or"` gives Step 9's original rule (OR over paths) for comparison.

**When it is exact.** The rule is exact on every row where no hidden signal's flip changes two or more neurons of the next layer at once; there the cross terms are all zero. This was checked against the exact pass: in the training runs below it was wrong on 0 such rows, and a unit test checks it on random networks. When a flip does reach two neurons, the paths reconverge, at the latest at the output OR, and the rule can be wrong in either direction. Two hand‑built networks in the tests show each case:

- `out = (h∧a) ∨ (¬h∧b)` with `a = b = 1`: flipping `h` swaps which branch is on, so the output doesn't change, but the rule reports 1. Both XOR and OR get this wrong. It is what complement augmentation produces whenever a neuron uses `h` and another uses `¬h`.
- Output 0 and a flip that turns two neurons on at once: the output does flip. OR says 1 (right); XOR cancels the two paths and says 0 (wrong).

**The measurement** (`test.py` section 12; 20 seeds per case; one `train()` run per seed, default sparse init). In part A, training follows the exact backward pass as usual. At every step the one‑pass rules are run on the same error rows and compared, so the trajectory is unchanged. The unit is a (hidden signal, error row) pair, counting only pairs whose flip changes at least one next‑layer neuron, since only these can have a nonzero derivative (44% of all pairs).

```
                          reach≥2   ≥2 sensitive   sensitivity wrong   ∂w bits wrong   step's pick differs
                                                     XOR      OR        XOR     OR       XOR      OR
Parity n=3 [6,4]           20.4%       2.3%          6.7%    4.6%       6.4%   5.1%      1.5%    1.3%
Parity n=4 [4,4]           20.9%       1.7%          8.2%    6.6%       6.4%   5.4%      0.6%    0.5%
Majority n=5 50% [8,4]     14.2%       3.3%          7.7%    4.7%       4.9%   3.4%      0.9%    0.7%
MONK-1 [8,4] stuck50        9.4%       2.2%          5.7%    3.7%       3.2%   2.6%      0.6%    0.2%
MONK-2 [8,4] stuck50        7.6%       2.2%          4.8%    2.7%       3.6%   1.7%      0.5%    0.3%
MONK-3 [8,4] stuck50       10.9%       1.4%          6.0%    4.8%       4.7%   4.2%      0.8%    0.2%
Parity n=4 [4,4,4]         29.9%       5.3%         14.8%   10.1%      11.7%   8.8%      3.7%    1.9%
MONK-2 [8,4,4] stuck50     20.5%       5.2%         12.6%    5.7%      14.2%   7.2%      4.6%    1.9%
all pooled (51,713 steps)  15.8%       3.8%          9.5%    4.9%       8.6%   4.7%      1.7%    0.8%
```

(The test.py table also has a *resim* column, used in the conclusion.) Column definitions: *reach≥2* means the flip changes two or more next‑layer neurons at once. *≥2 sensitive* means at least two of those neurons are themselves sensitive, and only there can XOR and OR differ. *∂w bits wrong* is weight‑derivative bits that differ, as a percentage of the exact 1‑bits. *Step's pick differs* is the fraction of steps where `train()` would have flipped a different weight given that rule's candidates, with every candidate still scored exactly.

In part B, each rule drives training: every backward call, including the pair pre‑filter's, uses it. Candidates are still scored by the true loss, so a wrong derivative can waste a check or miss a candidate but never cause a bad update. Same seeds and initial networks for all three:

```
                          final train acc.          test acc. (± s.e.)                  same final net
                          exact   XOR     OR        exact        XOR          OR        as exact (XOR/OR)
Parity n=4 [4,4]          89.7%   88.4%   90.6%     —            —            —         9/20, 10/20
Majority n=5 50% [8,4]    97.2%   96.2%   96.2%     60.9 ± 1.4   61.3 ± 1.6   61.9 ± 1.7  13/20, 14/20
MONK-1 [8,4] stuck50      95.1%   94.3%   94.7%     92.5 ± 1.3   91.3 ± 1.6   91.5 ± 1.6  10/20, 12/20
MONK-2 [8,4] stuck50      80.2%   80.6%   80.7%     70.9 ± 1.0   70.9 ± 1.1   70.9 ± 1.1   8/20,  9/20
MONK-3 [8,4] stuck50      95.4%   95.1%   95.3%     96.7 ± 0.2   96.4 ± 0.3   96.5 ± 0.3   9/20, 12/20
Parity n=4 [4,4,4]        76.6%   77.8%   80.3%     —            —            —         3/20,  4/20
MONK-2 [8,4,4] stuck50    82.4%   77.6%   80.0%     73.4 ± 1.2   69.6 ± 1.0   71.7 ± 1.0   1/20,  1/20
```

For MONK‑2 `[8,4,4]`, the paired difference against exact (same seed) is −3.8 ± 0.9 test points for XOR and −1.7 ± 1.3 for OR.

Part C is the cost of one backward call: 64 rows, width 8, one non‑constant network per depth.

```
depth          2      3      4      6      8
exact (ms)    0.08   0.16   0.28   0.57   1.05
one-pass (ms) 0.06   0.08   0.11   0.15   0.17
ratio         1.2×   1.8×   2.6×   3.9×   6.3×
```

What this shows:

- **Fan‑out is common.** In about 1 of 6 cases where a hidden flip does anything, it changes two or more downstream neurons at once (7.6–30% depending on the problem; more in parity and in deeper networks). So the cross terms are not a corner case. The chain rule's derivatives are wrong on 5–10% of the bits that matter: 8.6% of weight‑derivative 1‑bits for XOR and 4.7% for OR, pooled.
- **At depth 2, the errors almost never change what training does.** The flip `train()` picks differs in under 1% of steps. Those rare differences are enough to send about half the runs down a different trajectory, but final train and test accuracy are statistically the same as exact on every 2‑layer problem. At depth 2, "backprop proposes, exact scoring decides" works.
- **At depth 3, it starts to cost accuracy.** Errors compound across boundaries: sensitivities are wrong on 12.6% of pairs on MONK‑2 `[8,4,4]`, and the pick differs in 4.6% of steps (XOR). Most of those are *misses*, steps where the rule found no improving flip when one existed, which wastes the escape budget. XOR loses 3.8 ± 0.9 test points against exact on MONK‑2 `[8,4,4]` (paired); OR loses 1.7 ± 1.3, within noise.
- **OR combines paths better than XOR here, and it is provable at the last boundary.** I expected XOR, the algebraically linear rule, to be the better one. But at the last hidden boundary, two last‑layer neurons can both be sensitive only when the output OR is 0. Then every neuron is 0, so a flip that reaches two of them turns both on and does flip the output. OR is therefore always right exactly where it differs from XOR (a unit test checks this). In GF(2) terms, the output gate is an OR, and for `a = b = 0` its cross term `Δa·Δb` is exactly what XOR leaves out. The errors that remain for OR are mostly the `h`/`¬h` swap pattern above. Both rules make those, and that is what complement augmentation costs.
- **The speed argument only matters where accuracy suffers.** One‑pass is 1.2× faster at depth 2, where the exact pass is already cheap, and 6× faster at depth 8. That is where errors compound the most.

**Conclusion.** The Boolean chain rule is exact if and only if no flip reconverges, and in these networks about 1 in 6 effective flips does. So the one‑pass rule alone is not a replacement for the exact pass at the depths where it would pay off. The way forward is the exact hybrid: run the one‑pass sweep, and re‑simulate only the signals it flags as fanning out to two or more neurons. By induction from the last layer backward, the result is exact. This is *critical path tracing with stem analysis* from circuit testing, and the `reach2` masks that `backward_packed_onepass(trace=...)` already returns are exactly the flags it needs. Bit‑packed re‑simulation handles one signal across all rows at once, so the saving is per signal: a signal can be skipped only when none of the step's error rows flags it. Section 12 measures that too. Pooled, a hybrid would still re‑simulate **15% of (step, hidden signal) pairs**: 5–11% on the 2‑layer MONK's runs, 20% on parity `[4,4]`, and 22–34% at depth 3. That is about 7× less re‑simulation than now pooled (3× to 20× depending on the problem), with the same exact results.


### Step 27 — An exact backward pass at near one‑pass cost (stem analysis)

Step 26 showed that the one‑pass chain rule is exact on every row where no hidden flip changes two or more next‑layer neurons. `backward_packed()` now uses that: it runs the one‑pass sweep and repairs it exactly where it can be wrong. This is *critical path tracing with stem analysis* from circuit testing. All operations are still bitmask AND/OR/XOR.

For a hidden signal `p` feeding layer `k`, flipping `p` flips neuron `j` iff `j` reads `p` (as `p` or `¬p`) and all of `j`'s other required inputs are 1. That holds exactly for each neuron, so the change to layer `k` is always known exactly. Then, row by row:

- **The flip changes at most one neuron `j`:** the sensitivity is `sens[j] ∧ ∂h_j/∂p`, the chain rule. `sens[j]` is exact by induction from the output.
- **The flip changes two or more neurons (a stem):** the change is carried forward one layer at a time, re‑evaluating only the neurons that read a changed signal. It stops on each row as soon as the change has narrowed to one neuron, whose exact sensitivity is already known, or when it reaches the output OR, which is evaluated in closed form.

No layer is ever re‑simulated wholesale. A signal with no stem costs exactly what the one‑pass rule costs. At the last hidden boundary even stems need no propagation, so **a 2‑layer network's exact backward pass is now a single pass.** The old version is kept as `backward_packed_resim()`. Tests check that the two are bit‑identical on random networks with up to 4 hidden layers, including dense and contradictory neurons and random row subsets. Training is unchanged: the behavior fingerprint and every seeded number in section 12 are identical.

**Cost** (`test.py` section 13; ms per call over 256 rows; wall‑clock, so the decimals vary by machine):

```
width  depth   resim   stem   one-pass   resim/stem
  8      2      0.09   0.08     0.07        1.1×
  8      8      1.06   0.45     0.22        2.4×
 16      8      5.67   1.53     0.53        3.7×
 32      4      8.34   1.42     0.90        5.9×
 32      8     36.60   3.30     1.72       11.1×
```

What this shows:

- **The gap grows with size, as the complexity predicts.** Re‑simulation is `O(depth² × width³)`. Stem analysis costs the one‑pass sweep plus local work at the stems, and costs 1.1–2.9× the one‑pass rule in the sizes measured. At width 32 and depth 8 it is 11× faster than re‑simulation.
- **It doesn't speed up today's training noticeably.** On the MONK's networks the backward pass takes about 0.1 ms of a roughly 12 ms training step. Scoring candidates against the full dataset dominates (Step 10), and stem analysis is 1.1–1.3× faster there. The payoff is for wider and deeper networks than the current benchmarks use.
- **This closes the opening question of the project.** The Boolean chain rule is the one‑pass sweep. It is exact except at reconvergent fan‑out, and fan‑out can be detected during that same sweep and resolved locally. Real backprop never resolves its linearization error. This version does, because a Boolean flip's effect on the next layer is always known exactly; only its effect after reconvergence needed extra work.


### Step 28 — Tree networks: exact by construction, at a price in expressiveness

The third route to an exact chain rule from Step 26's discussion was architectural: if no hidden signal fans out, cross terms can never occur. `BooleanNetwork(..., tree=True)` builds that network. Each hidden neuron gets exactly one parent in the next layer, assigned in contiguous blocks, and only that parent may read it. By the no‑contradiction rule, the parent reads it in only one polarity. Raw inputs still fan out freely, because they carry no learnable derivative. Disallowed connections are never created: `all_weight_ids()` and `is_safe_flip()` exclude them and the backward passes omit their derivatives, so training, pair search, perturbation, prune and polish all respect the tree. Tests check that the tree survives training, and that on tree networks the one‑pass chain rule equals the exact pass with no fan‑out on any row.

Steps 26–27 made exactness available on any architecture at near one‑pass cost, so trees no longer buy anything there. The remaining question is what forbidding shared features costs: a tree can't reuse one learned feature in two places.

**Results** (`test.py` section 14). The cases and seeds are Step 26's, with one `train()` run each. *Shared* is the ordinary network, trained with the exact stem‑analysis backward; its numbers match Step 26's exact runs. *Tree* has the same widths. *Tree wide* doubles the hidden widths, which gives it more learnable weights than the shared network. Δ is the paired test difference from shared (same seed).

```
                          learnable W         runs fitting train      train acc.             test acc. Δ vs shared
                          shared tree wide    shared tree  wide       shared tree   wide     tree          wide
Parity n=3 [6,4]            88    52   100    16/20  6/20 12/20       95.6%  81.9%  93.1%    —             —
Parity n=4 [4,4]            68    44    84     4/20  0/20  0/20       89.7%  63.7%  69.7%    —             —
Majority n=5 50% [8,4]     148   100   196    15/20 10/20  7/20       97.2%  92.8%  94.4%    +0.9 ± 1.8    +0.3 ± 1.5
MONK-1 [8,4] stuck50       340   292   580     7/20  3/20  7/20       95.1%  93.6%  94.3%    −3.1 ± 1.4    −1.3 ± 2.3
MONK-2 [8,4] stuck50       340   292   580     0/20  0/20  0/20       80.2%  78.2%  79.8%    −1.8 ± 1.4    −2.1 ± 1.1
MONK-3 [8,4] stuck50       340   292   580     0/20  0/20  0/20       95.4%  93.4%  95.2%    −1.8 ± 1.1    +0.1 ± 0.3
Parity n=4 [4,4,4]         100    52   100     6/20  0/20  0/20       76.6%  61.3%  67.2%    —             —
MONK-2 [8,4,4] stuck50     372   300   596     0/20  0/20  0/20       82.4%  80.0%  78.6%    −3.8 ± 1.4    −4.7 ± 1.6
```

The backward pass on trees is the one‑pass rule, at 0.03–0.10 ms per training call against 0.04–0.12 ms for stem analysis on the shared network. That is a 1.2–1.4× difference on a part of the step that is already negligible.

What this shows:

- **Shared features matter most for parity.** Trees fit 4‑input parity in 0 of 20 runs, against 4 of 20 for the shared network, and reach only 61–70% train accuracy against 77–90%. Doubling the width doesn't close the gap. Parity's sub‑terms must be reused across many output terms, and a tree has to rebuild each one wherever it is needed.
- **On MONK's, a tree of the same size costs about 2–3 test points.** A wide tree recovers MONK‑1 and MONK‑3 (Δ within noise) but not MONK‑2 (−2.1 ± 1.1). Majority shows no difference.
- **Depth makes it worse.** On MONK‑2 `[8,4,4]` the tree loses 3.8 ± 1.4 test points and the wide tree 4.7 ± 1.6, even though the wide tree has 60% more learnable weights than the shared network. A deeper tree only adds layers that each neuron passes up a single branch, so it adds little expressiveness.
- **These are single `train()` runs.** They measure what the search finds, not what each architecture can represent; this step doesn't separate the two. The Step 26 failure mode (missed candidates) cannot be the cause, though: on trees the backward pass is exact.

**Conclusion.** Exactness by construction is real, but now it buys almost nothing: the stem‑analysis backward is exact on any network and within about 1.3× of the tree's one‑pass speed. It costs 2–4 test points on MONK's, more at depth, and most of parity. Shared hidden features are worth keeping, and since Step 27 they no longer cost exactness.


### Step 29 — How far reconvergence reaches: stem traces vs post‑dominators

Step 27's cost depends on how far a stem's change travels before it narrows to one neuron. The structural limit on that is the stem's **immediate post‑dominator**: the nearest node that every path from the stem to the output must pass through. Layers only connect to the next one, so it is the first later layer where the stem's on‑path set is a single neuron, or else the output OR (`BooleanNetwork.post_dominator(s, p)`). The trace can't get past it, so a stem's extra work is bounded by its *reconvergence region*, the neurons between the two. This step measures how far traces actually go, and how that compares with the structural limit.

**A fix found on the way.** The first measurement had 21% of traced rows running *past* their post‑dominator. That should be impossible. The cause was dead neurons, which have no path to the output (for example, a last‑layer neuron whose output gate is off). They can never change the output, but they sat in change sets and kept them from narrowing. `backward_packed()` now leaves them out. The result is still bit‑identical to `backward_packed_resim()`, and a new test checks that every trace stops at or before its post‑dominator. Stems that reach the output do so exactly there.

**Results** (`test.py` section 15; Step 26's cases and seeds plus three 4‑layer networks, since depth 2–3 only allows distances 2–3). The distance `d` counts layers from the stem to where its change settles. The minimum is 2: branches in the next layer, and reconvergence in the layer after. The output OR counts as layer `depth`. Rows are traced (stem, row) pairs; *training* means the calls training actually makes on its error rows.

```
                        stems (% of      traced rows reaching     traced rows settling     stems whose post-      mean region
                        hidden signals)  the output OR            before post-dominator    dominator is the OR    (neurons)
                        init  training  init  training  trained   training  trained         init  trained          init  trained
all 2-layer cases       9-31%   4-11%   100%    100%     100%       0%        0%            100%   100%           2.0-2.3  2.4-3.8
Parity n=4 [4,4,4]      23.8%   24.0%   97.3%   44.7%    40.0%     54.1%     57.8%          97.4%  96.7%           3.29  4.67
MONK-2 [8,4,4]          11.7%   17.2%  100.0%   47.6%    20.2%     51.1%     79.8%         100.0% 100.0%           3.18  5.00
Parity n=4 [8,8,4,4]     8.8%   12.1%   93.2%   39.7%    57.5%     58.8%     39.0%         100.0%  87.7%           3.89  7.36
MONK-1 [8,8,4,4]         9.0%   11.1%   93.9%   39.5%    35.8%     58.9%     62.1%          94.4%  90.9%           3.53  8.27
MONK-2 [8,8,4,4]         9.0%   17.8%   93.7%   28.1%    23.7%     70.1%     76.1%          94.4%  92.1%           3.53  8.50
```

Broken down by the layer a stem starts in, during training (4‑layer networks; the last distance listed is the output OR):

```
                     stem layer 0                    stem layer 1              stem layer 2
                     d=2     d=3     d=4 (out)       d=2     d=3 (out)         d=2 (out)
Parity n=4 [8,8,4,4] 86.4%    6.5%    7.1%           47.0%   53.0%             100%
MONK-1 [8,8,4,4]     83.3%    8.6%    8.2%           54.9%   45.1%             100%
MONK-2 [8,8,4,4]     78.0%   16.0%    6.1%           70.9%   29.1%             100%
```

What this shows:

- **In 2‑layer networks, every stem reconverges at the output OR, at the minimum distance.** The OR is the only node after the last layer, so nothing is left to trace, and Step 27 already resolves these in closed form. All of Step 26's 2‑layer benchmarks are in the bounded case by construction.
- **Structurally, deeper trained networks are far from bounded reconvergence.** For 88–100% of stems, the only post‑dominator is the output OR. Training makes it worse: the mean reconvergence region grows from 3.2–3.9 neurons at init to 4.7–8.5 after training, a large share of the downstream network. Nothing in training creates bottlenecks.
- **The actual traces are much shorter than that structure allows.** A changed set usually collapses on the row at hand, because ANDs gate it off. During training, 78–86% of traced rows from the first layer settle within two layers, and only 6–8% reach the output. 51–80% of all traced rows settle before their structural post‑dominator. The real cost sits well under the structural bound.
- **Stems become more common with training**: 9–24% of hidden signals at init, and up to 38% on the full training data after training. The extra work per stem stays small, as above.

**Which values of k are worth testing.** A "reconverges within k layers" architecture would have to *impose* the bottlenecks, because trained networks don't develop them. Dynamically, k = 2 (reconvergence two layers after the stem) already covers about 80% of traced rows, and k = 3 about 95%. Those are the two settings worth trying. The open question is the one Step 28 raised: whether a k = 2 or k = 3 bottleneck keeps the shared‑feature accuracy that trees lose.


### Step 30 — Stage chains with raw‑input skips, and masked OR layers

Two architecture ideas aimed at bounding Step 29's reconvergence by design. Both are in a new module, `circuits.py`. Its `Circuit` class allows AND layers, masked OR layers, and layers that also read the raw inputs, and it plugs into `train()` unchanged. Its exact backward pass is Step 27's stem analysis, generalized to OR gates: an OR neuron's local derivative is 1 iff all its other selected inputs are 0. Tests check it against brute force on random mixed circuits, and check that an all‑AND `Circuit` is identical to `BooleanNetwork`. Every operation is still Boolean.

1. **Stage chains (`stage_chain_spec(k, stages, w)`).** Each stage is `k` AND layers of width `w`, closed by a width‑1 masked OR (the stage's bit). The next stage reads that bit plus the raw inputs. Each stage's OR post‑dominates every trained neuron in the stage, so no stem's trace can travel more than `k + 1` layers. A test checks this.
2. **Masked OR layers.** OR neurons learn masks over the previous layer and its complements, just as AND neurons do. Reading both `x` and `¬x` is forbidden, because such a neuron is always 1.

**A theorem before the experiment: an interior OR layer is an AND layer.** By De Morgan, `OR_{i∈S} aᵢ = ¬AND_{i∈S} ¬aᵢ`, and every layer already reads both polarities of the one before it. So an OR neuron with mask `S` computes the same function as an AND neuron with the complementary mask, with the next layer reading its other polarity. This is a one‑to‑one map on weights that preserves the function, every derivative, contradictions and the initial distribution. A test checks the function and the derivatives on random networks. Masked OR layers therefore add nothing anywhere except as the last hidden layer, where no later layer can absorb the polarity swap. The hypothesis that OR layers carry changes further because AND outputs are mostly 0 can't hold for the same reason: the AND twin carries exactly the same changes.

**Results** (`test.py` section 16). The cases and seeds are Step 26's, with one `train()` run each. Each chain's stage count, and each OR network's width, is chosen to match the shared network's weight count. Every OR variant also gets an all‑AND twin of the same shape. *Max d* is the largest post‑dominator distance of any stem seen during training. Δ is the paired test difference from shared.

```
                         train acc. (fit/20) or test Δ                                              max d   stems
                         Parity n=3   Parity n=4   Parity n=4 3L   MONK-1        MONK-2       MONK-3      MONK-2 3L
shared                   95.6 (16)    89.7 (4)     76.6 (6)        92.5          70.9         96.7        73.4       2-3     4-24%
tree (Step 28)           81.9  (6)    63.7 (0)     61.3 (0)        −3.1 ± 1.4    −1.8 ± 1.4   −1.8 ± 1.1  −3.8 ± 1.4  —      0%
chain k=1 w=2            71.9  (1)    63.1 (0)     59.4 (0)       −14.2 ± 1.9    −4.4 ± 1.1   +0.1 ± 0.2  −6.8 ± 1.1  2      0-2%
chain k=1 w=4            99.4 (19)    87.5 (4)     87.5 (4)        −1.9 ± 2.3    −1.3 ± 1.4   −0.1 ± 0.4  −4.5 ± 1.4  2      0-4%
chain k=2 w=4            92.5 (13)    83.1 (4)     83.1 (4)        −3.2 ± 2.3    −1.6 ± 1.4   +0.2 ± 0.4  −4.0 ± 1.6  3      6-10%
chain k=3 w=4            88.1 (13)    69.1 (2)     69.1 (2)        −4.2 ± 2.6    −0.6 ± 1.7   −1.3 ± 1.3  −3.0 ± 1.6  4      9-15%
OR k=1 (A O A)           90.6 (15)    67.2 (0)     78.4 (5)        −2.3 ± 2.1    +0.6 ± 1.9   −0.7 ± 0.4  −1.9 ± 1.6  3     16-30%
  AND twin (A A A)       88.1 (13)    69.1 (0)     76.6 (6)        −0.2 ± 2.2    +1.5 ± 1.7   +0.1 ± 0.4  −1.0 ± 1.9  3     14-24%
OR k=2 (A A O A)         86.2 (11)    63.4 (0)     63.4 (0)        −5.6 ± 1.9    +2.3 ± 1.5   −1.0 ± 1.0  −0.2 ± 1.2  4     18-29%
OR mix (A O A A)         80.0  (6)    68.1 (0)     68.1 (0)        −2.1 ± 1.9    −0.4 ± 1.3   −0.4 ± 0.4  −2.9 ± 1.3  4     19-30%
  AND twin (A A A A)     81.9  (7)    67.8 (0)     67.8 (0)        −1.4 ± 2.2    +1.1 ± 1.4   −0.4 ± 0.2  −1.3 ± 1.5  4     19-28%
OR last (A O)            71.9  (6)    55.6 (0)     57.5 (0)       −27.4 ± 4.7   −14.2 ± 4.3  −21.5 ± 4.4 −16.7 ± 4.3  2     15-40%
  AND twin (A A)         95.6 (17)    89.7 (4)     86.2 (9)        +1.9 ± 1.6    +2.3 ± 1.4   +0.1 ± 0.4  −0.2 ± 1.7  2      8-23%
```

The full table, with shapes, weight counts and the chain k=2/k=3 w=2 rows, is in section 16's output. The w=2 chains are as weak as chain k=1 w=2, or weaker.

What this shows:

- **Interior OR layers behave like their AND twins, as the theorem says.** Accuracy is within noise across the board. The largest gap, on MONK‑1 with OR k=2, is about 2 standard errors, out of about 30 comparisons. Stem rates and mean trace distance match within about 0.1 layer. OR layers don't lengthen traces.
- **An OR as the last hidden layer is harmful.** It feeds the output OR, and an OR of ORs is a single OR, so the network collapses to a flat OR of terms and clauses. It loses 14–27 test points on MONK's and fails parity, while its AND twin is as good as the shared network.
- **Stage chains do bound the traces, and the bound holds.** No stem's post‑dominator is ever more than k + 1 layers away (max d = 2, 3, 4), and stems are rare: 0–15% of hidden signals, against 4–24% for shared networks.
- **Stage chains have to be wide enough.** With width 4 they roughly match the shared network:
  - **Parity:** the 2‑stage chain k=1 w=4 is the best network on 3‑bit parity (19/20 fits). On the 3‑layer budget for 4‑bit parity it reaches 87.5% train against 76.6% for shared.
  - **MONK‑1, MONK‑3 and MONK‑2 (2‑layer):** within noise of shared.
  - **MONK‑2 at the 3‑layer budget:** 3–4.5 points behind.

  With width 2, the decision‑list form that represents parity exactly, the search fails: 58–72% train on parity, and 13–14 points lost on MONK‑1.
- **For 2‑layer problems, chains buy no cost bound that the shared network lacks.** A 2‑layer shared network already has max d = 2 (Step 29). The bound only pays off against deeper shared networks, and there the best chains matched them on parity but not on MONK‑2.

**Conclusion.** Masked OR layers are a relabeling of what the network already has, and harmful as the last hidden layer. Stage chains give exact backprop with a proven k + 1 trace bound. At width 4 and k = 1, with one or two bottleneck bits plus raw‑input skips, they lose little accuracy on these benchmarks, though it is not "no accuracy lost" on MONK‑2 at depth 3. Whether wider stages or more of them recover deep MONK‑2 is the natural follow‑up.

---

### Step 31 — Neck skips: later stages also read earlier stages' bits

In Step 30's chains, stage 3 sees only the raw inputs and stage 2's neck bit; stage 1's bit reaches it only through stage 2. A *neck skip* lets a stage's first AND layer also read earlier necks directly (both polarities, like every other signal). With skip distance `D`, a stage reads the `D` most recent necks. `D = 1` is Step 30, and `D = all` means every earlier neck. This is `stage_chain_spec(k, stages, w, neck_skip=D)`.

`Circuit` now takes an optional fourth field per layer: the earlier layers it reads, besides the previous one. The exact backward was generalized to match:

- A neuron's readers can sit in several later layers.
- The chain rule is used on a row only if the flip changes one reader and no other reader of the neuron sits in a later layer than that one. Otherwise the row is traced.
- The tracer settles a row only once a single changed neuron is still read later and none of its readers has been evaluated yet.
- `post_dominator` now checks dominance on the DAG directly.

Tests check the backward against brute force on 525 random neck‑skip circuits, and every trace against its post‑dominator. On all 208 Step 30 architectures, the derivatives and trace logs are bit‑identical to the old layered code. Everything is still Boolean.

**Expected trace bound.** For `D = 1`, every neck post‑dominates its stage, so the bound is `k + 1` layers (Step 30). For `D ≥ 2` there is no single‑node bound short of the output. Neck `t` is read by stage `t+1`, which makes neck `t+1`, and directly by stage `t+2`. So the paths from any neck can alternate between two necks, and no single neck lies on all of them. Only a *pair* of consecutive necks cuts the circuit. The stem tracer settles a row only when one changed neuron is left, so on rows where both necks of a pair change, it runs to the output. A test checks that such far post‑dominators occur.

**Results** (`test.py` section 17): Step 26's cases and seeds, 1,760 runs, 11 minutes. All chains use width 4. *S* is the number of stages. Because chains with ≥3 stages have more weights than the case's network, each one is compared with **two** shared baselines: the case's own network, and one whose first layer is widened to the D=1 chain's weight count (*shared ≈ S*). The Δ values are paired test differences from the case's shared network. *max d* is the largest distance any traced row travelled. *→out* is the share of traced rows that reached the output.

```
                     train acc. (fit/20) or test Δ                                                 traces (all cases)
                     Parity n=3  Parity n=4  MONK-1      MONK-2      MONK-3      MONK-2 3L      stems   mean d  max d   →out
shared               95.6 (16)   89.7 (4)    92.5        70.9        96.7        73.4           4-24%   2.0-2.1  2-3   45-100%
chain k=1 (Step 30)  99.4 (19)   87.5 (4)   −1.9 ± 2.3  −1.3 ± 1.4  −0.1 ± 0.4  −4.5 ± 1.4    0-4%    2.0      2      ~100%
S=3 D=1              93.8 (14)   77.5 (3)   −0.4 ± 2.6  −2.0 ± 1.3  −0.3 ± 0.4  −4.5 ± 1.4    0-4%    2.0      2     86-100%
S=3 D=all (=D=2)     94.4 (13)   85.3 (5)   −1.1 ± 2.0  −1.9 ± 1.2  +0.3 ± 0.4  −4.4 ± 1.7    0-8%    2.6-3.2  4     47-68%
shared ≈ S=3         99.4 (19)   89.7 (4)   +0.9 ± 2.0  +2.7 ± 1.9  −0.8 ± 0.3  −1.7 ± 1.5    3-11%   2.0-2.1  2-3   61-100%
S=5 D=1              88.8 (10)   65.0 (0)   +0.9 ± 2.2  −2.2 ± 1.1  +0.4 ± 0.4  −4.7 ± 1.6    0-2%    2.0      2     41-98%
S=5 D=2              90.0 (12)   73.8 (1)   +0.8 ± 2.0  −1.6 ± 1.3  +0.2 ± 0.4  −4.1 ± 1.0    0-5%    3.0-3.9  5-8   11-56%
S=5 D=all            93.1 (13)   76.6 (2)   +1.3 ± 2.1  −1.1 ± 1.4  −0.2 ± 0.3  −3.6 ± 1.2    1-8%    5.0-5.9  8     16-72%
shared ≈ S=5         97.5 (17)   92.5 (9)   +2.8 ± 1.9  +3.8 ± 1.5  −0.6 ± 0.3  −2.1 ± 1.3    1-8%    2.0-2.2  2-3   83-100%
k=2 S=3 D=1          83.8 (12)   68.8 (0)   −3.2 ± 1.8  −1.0 ± 1.5  −0.5 ± 0.9  −3.5 ± 2.0    5-10%   2.0-2.1  3     43-91%
k=2 S=3 D=all        80.0  (8)   66.2 (0)   −3.5 ± 2.3  −1.6 ± 1.5  −2.3 ± 1.3  −4.0 ± 1.6    5-9%    2.0-2.7  6     33-79%
```

The 3‑layer parity case gives the same chain numbers as 2‑layer 4‑bit parity, because matching picks the same chains. Majority is within noise everywhere. Both are in section 17's full output.

What this shows:

- **The 3‑layer MONK‑2 gap is not closed.** Neck skips move it from −4.5 / −4.7 (D=1) to −4.4, −4.1 and −3.6. Each of those changes is well inside one standard error. Every chain variant, however many stages or skips it has, ends at 76–80% train on MONK‑2, against 80–84% for shared networks (82% at the 3‑layer budget). The missing accuracy is in fitting, not in generalization.
- **Extra stages do not help, with or without skips.** On parity, more stages make things worse: 4‑bit parity falls from 87.5% (2 stages) to 77.5% (3) to 65% (5) with D=1. Skips recover part of that loss (65 → 74 → 77%), the one place they clearly help. On MONK's, 5 stages perform about like 3. Meanwhile, a shared network given the same extra weights gains: +2.7 and +3.8 on 2‑layer MONK‑2, and 92.5% with 9/20 fits on 4‑bit parity. **At matched weights**, chains trail shared networks by 4.6–6.0 points on 2‑layer MONK‑2, a larger gap than Step 30 showed at the smaller budget.
- **The trace bound behaves as predicted.** With D=1 every trace stops within k + 1 layers (max d = 2 for k = 1, 3 for k = 2). With D ≥ 2 the longest traces reach the output in most cases (max d = 4, 6 and 8, the distance from the first neck to the output; 5–7 in some S=5 D=2 cases). Mean trace length rises from 2.0 to 3.0–3.9 layers (D=2) and 5.0–5.9 (D=all). *→out* falls from 41–100% at D=1 to 11–72% at D≥2. That isn't a contradiction: at D=1 almost all stems are in the last stage, whose post‑dominator is the output itself, while at D≥2 the extra stems sit in early necks. Stems stay rare, at 0–9% of hidden signals against 17–24% for deep shared networks.
- **Skips usually cost time.** Run times depend on the search path, but D=all is typically 1.5× the D=1 time, and up to 4× (5‑stage parity). On MONK‑2 3L a run takes 10.5 → 15.3 s (S=3) and 15.6 → 25.4 s (S=5), against 9.2 s for shared.

**Conclusion.** Neck skips don't do what they were meant to do. They give up the `k + 1` trace bound, which was the reason for building stage chains, and they buy no accuracy beyond noise on MONK's. They partly repair the damage that more stages do on parity. The constraint that matters looks like the one‑bit neck itself: each stage hands on one bit, and reading more of those bits doesn't help much. The cheaper direction, if bounded reconvergence is still wanted, is wider necks (2–4 OR bits per stage). That keeps a reconvergence bound (a cut of `n` neck bits), but the tracer then has to settle rows on a set of changed neurons instead of a single one.

---

### Step 32 — Wide necks: stages pass on several bits, and traces settle on sets

Step 31 suggested that the limit is the single bit each stage hands on. Here the neck is `b` OR bits (`stage_chain_spec(k, stages, w, neck=b)`), and the next stage reads all `b` bits plus the raw inputs.

**Keeping the bound.** With `b ≥ 2` no single neuron post‑dominates a stage, so Step 27's tracer, which settles a row only when one changed neuron is left, would run on past the neck. But the neck is a *cut*: nothing after it reads anything before it. So the output change on a row is decided entirely by *which* neck bits changed. A new spec field marks a layer as a cut (`Circuit` checks that no later layer reads past it). When a trace reaches a cut with a set `T` of ≥2 changed bits, each row settles on `sens(T)`: the exact rows where flipping all of `T` together changes the output. `sens(T)` is computed on first use, by a trace of its own from the neck to the next cut, and cached for the rest of the backward call. There are at most `2^b − b − 1` such sets per neck. Every trace, including the ones that build `sens(T)`, therefore stops within `k + 1` layers for any `b`.

Tests check the backward against brute force on random wide‑neck circuits, check that every trace stops at its next cut, and check that some rows really do settle on sets. Step 30–31 circuits give bit‑identical derivatives and trace logs, since a one‑bit neck never has a set to settle. Everything is still Boolean: a set effect is a row mask, built from the same AND/OR/XOR evaluations.

**Results** (`test.py` section 18): Step 26's cases and seeds, 1,600 runs, 7.5 minutes. Stages are width 4. The `k=K b=B` rows match the stage count to the case's weights, as in Step 30; for b ≥ 2 that is 2 stages everywhere, at 308–404 weights on MONK's against 340 (2‑layer) and 372 (3‑layer) for shared. The `S=3` rows use exactly 3 stages. *shared ≈ S=3 b=4* is the case's network with its first layer widened to that chain's 540 weights. *mean d* and *max d* are the mean and longest distance a traced row travelled (bound: k + 1). *set* is the share of traced rows that settled on a set of ≥2 bits.

```
                train acc. (fit/20) or test Δ                                       traces (all cases)
                Parity n=3  Parity n=4  MONK-1      MONK-2      MONK-3      MONK-2 3L      stems   mean d     max d   set
shared          95.6 (16)   89.7 (4)    92.5        70.9        96.7        73.4           4-24%   2.0-2.1    2-3     —
k=1 b=1         99.4 (19)   87.5 (4)   −1.9 ± 2.3  −1.3 ± 1.4  −0.1 ± 0.4  −4.5 ± 1.4    0-4%    2.0        2       0%
k=1 b=2         97.5 (18)   89.1 (4)   −0.9 ± 2.3  −0.2 ± 1.3  +0.2 ± 0.5  −2.7 ± 1.6    2-12%   1.05-1.63  2      37-96%
k=1 b=4         98.1 (19)   86.9 (3)   −0.4 ± 1.8  −0.3 ± 1.2  −0.2 ± 0.3  −2.8 ± 1.5    8-22%   1.01-1.24  2      76-99%
k=2 b=2         92.5 (14)   72.5 (3)   −4.3 ± 1.6  −1.7 ± 1.1  −1.2 ± 1.0  −4.2 ± 1.4    7-13%   1.85-1.97  3      15-23%
k=2 b=4         87.5 (13)   77.2 (3)   −5.1 ± 2.3  +0.1 ± 1.7  −4.6 ± 1.8  −2.4 ± 1.9   12-19%   1.60-1.88  3      33-61%
S=3 k=1 b=1     93.8 (14)   77.5 (3)   −0.4 ± 2.6  −2.0 ± 1.3  −0.3 ± 0.4  −4.5 ± 1.4    0-4%    2.0        2       0%
S=3 k=1 b=2     96.2 (16)   81.6 (3)   +0.2 ± 2.4  +0.1 ± 1.1  −0.1 ± 0.3  −2.3 ± 1.4    2-9%    1.00-1.59  2      44-100%
S=3 k=1 b=4     91.2 (12)   86.9 (6)   +0.1 ± 2.3  −0.2 ± 1.6  +0.2 ± 0.5  −2.7 ± 1.8    7-19%   1.01-1.35  2      72-99%
shared ≈ S=3 b=4 98.8 (18)  92.5 (9)   +2.1 ± 1.9  +3.0 ± 1.5  −0.8 ± 0.4  +0.2 ± 1.6    1-11%   2.0-2.15   2-3     —
```

The 3‑layer parity case gives the same chain numbers as 2‑layer 4‑bit parity, because matching picks the same chains. Its widened shared network, [12,4,4], reaches 75.0% (3/20). Majority is within noise of shared for every k = 1 chain, as before. Section 18's full output has weight counts, single‑neuron post‑dominator distances and run times.

What this shows:

- **The 3‑layer MONK‑2 gap is halved, and the 2‑layer gap is gone.** At depth 3 the gap goes from −4.5 (one bit) to −2.3 to −2.8 (two or four bits), with k = 1. That is about 1.5–2 standard errors from zero, and several of these chains have fewer weights than the shared network (308 and 340 against 372). On 2‑layer MONK‑2 the gap goes from −1.3 / −2.0 to −0.3 … +0.1. Training accuracy on deep MONK‑2 rises to 80–82%, against 82.4% for shared.
- **Wide necks fix what more stages broke, without giving up the bound.** At 3 stages, 4‑bit parity goes 77.5 → 81.6 → 86.9% train (b = 1, 2, 4), back to the 2‑stage level, and MONK‑1 goes from −0.4 to +0.1 … +0.2. Neck skips (Step 31) repaired parity only partly, and they lost the bound.
- **k = 1 is the setting that works.** With k = 2, wide necks lose 4–5 points on MONK‑1, and 4.6 on MONK‑3 at b = 4. 4‑bit parity drops to 72–77%.
- **The bound holds, and traces get shorter.** Max d is exactly k + 1 in every case (2 for k = 1, 3 for k = 2), and so is the longest trace that builds a set effect. No single neuron post‑dominates a wide neck: those distances are 3–5, the output. Yet most traced rows (37–100% for k = 1) settle on a set at the neck, and the mean trace is 1.0–1.6 layers, shorter than the one‑bit chains' 2.0. Stems are more common than with one‑bit necks (2–22% against 0–4%), since stage neurons now feed several neck bits.
- **Cost is reasonable.** 2‑stage k = 1 runs take 6.1 s (b = 2) and 9.4 s (b = 4) on deep MONK‑2, against 9.1 s for shared and 10.4 s for the one‑bit chain.
- **An ordinary network with the same weights is still better on MONK‑2.** Widened to 540 weights, the shared network gains +3.0 on 2‑layer MONK‑2 and +0.2 at depth 3. At matched weights, the 3‑stage chains trail it by 2.5–3.2 points on MONK‑2 (70.7–71.1 against 73.6–73.9) and 5.6 points on 4‑bit parity (86.9% against 92.5% train).

**Conclusion.** A wide neck is what the single‑bit chain was missing. Two to four bits per stage keep the exact backward bounded at k + 1 layers, through the set rule at cuts, and recover most of the accuracy: the deep MONK‑2 gap halves, and everywhere else the 2‑stage k = 1 chains are within noise of the case's own shared network. What remains is about 2.5 points on MONK‑2 against a shared network given the same weights. It is a modest price for a backward pass whose every trace is provably at most two layers long.

---

### Step 33 — A hand‑built exact MONK‑2 chain: the remaining gap is search, not representation

Step 32 left wide‑neck chains about 2.5 points behind on 3‑layer MONK‑2, with every chain *underfitting*: 80–82% train. That could mean the shape can't express MONK‑2, or that it can and training doesn't find it. To separate the two, this step builds an exact solution by hand and asks whether training reaches it.

**The rule, checked.** MONK‑2's target is "exactly two of the six attributes take their first value". It holds on all 601 rows (169 train + 432 test), and a test checks it.

**A construction** (`monk2_handbuilt.py`, every mask set by hand). Group the attributes into pairs (a1,a2), (a3,a4), (a5,a6). Each pair has a state: Z (neither at its first value), X (exactly one), D (both). "Exactly two of six" means the pair states are a permutation of (X, X, Z) or (D, Z, Z), six cases in all. Z and D are plain conjunctions of raw literals. X is an exclusive or, which one AND neuron can't express but an OR of two can. So:

```
stage 1  (6 AND)   f1¬f2   ¬f1f2   f3¬f4   ¬f3f4   f5¬f6   ¬f5f6
neck     (3 OR)    X12 = h0 ∨ h1,   X34 = h2 ∨ h3,   X56 = h4 ∨ h5
stage 2  (6 AND)   X12 X34 Z56   X12 Z34 X56   Z12 X34 X56   D12 Z34 Z56   Z12 D34 Z56   Z12 Z34 D56
output   OR of the six
```

This is `stage_chain_spec(1, 2, 6, neck=3)`: k = 1, stage width 6, a 3‑bit neck, 486 weights of which 48 are set. That is inside Step 32's weight range (308–540), but at width 6 rather than the tested width 4. The net is exact on all 432 inputs and contradiction‑free, and its exact backward matches brute force (tests check all of this).

**Two notes on the construction.**

- It doesn't carry a running count. Every stage re‑reads the raw inputs, so the neck never has to remember how many attributes were first‑valued. It has to carry what an AND term can't form from raw literals: here, the three pair XORs. The suggestion that MONK‑2 needs two neck bits for a count of 0/1/2/more doesn't describe how this solution works. Whether a 2‑bit neck could also do it at some width is open.
- I could not build one in the tested width‑4 shapes, and I can't prove that none exists. The scheme above needs 6 AND terms in each stage. My best attempts at 3 stages of width 4 came up one term short in the last stage. Settling representability for those shapes needs a SAT solver, and none was available here.

**Does training find it?** (`test.py` section 19: 280 runs, MONK‑2's settings from Steps 26–32, `max_stuck=50`, 20 seeds.)

```
                                     start acc.         after training
                                     train   test    fit    train    test         back to the hand-built weights
A. random init (hand-built shape)    39.6%   35.5%   0/20   85.5%   72.7 ± 0.8
B. hand-built, 0 flips              100.0%  100.0%  20/20  100.0%  100.0          20/20
   1 flip                            96.0%   95.7%  20/20  100.0%  100.0          17/20
   2 flips                           92.7%   93.1%  20/20  100.0%  100.0          13/20
   4 flips                           84.8%   86.2%  20/20  100.0%  100.0          12/20
   8 flips                           76.9%   79.1%  16/20   98.8%   97.7 ± 1.1     3/20
   16 flips                          69.4%   71.1%   5/20   94.6%   90.7 ± 1.9     0/20
   32 flips                          64.6%   67.8%   0/20   86.3%   76.6 ± 1.2     0/20
   64 flips                          62.4%   66.4%   0/20   79.1%   70.0 ± 1.0     0/20
```

A third test (C) trained on all 432 inputs, with a longer budget of `max_stuck=200` and `max_steps=2000`, as a representability probe: any exact fit would prove the shape can express MONK‑2. **No shape fit, including the hand‑built shape, which can.** On the 432 inputs they were trained on, the results were 78.2% (k=1 w=4 b=2), 75.0% (w=4 b=4), 76.1% (w=4 b=4, 3 stages), 80.3% (the hand‑built shape) and 79.6% (shared [8,4,4]). So that probe says nothing about the width‑4 shapes. It does say that search fails even with the whole domain as training data.

What this shows:

- **The remaining gap in this shape is entirely search.** The shape represents MONK‑2 exactly, and training from random starts never finds that solution: 0/20 fits, 85.5% train and 72.7% test. That is about where the shared 3‑layer network sits (82.4 / 73.4).
- **The exact solution sits in a narrow basin.** With up to 4 random flips, training always gets back to a perfect training fit, and usually to the very same weights. At 8 flips it still succeeds 16 times in 20. At 16 flips it succeeds 5 times, at 32 never. Beyond about 16 of 486 weights, the solution is invisible to Boolean backprop.
- **Fits near the exact solution generalize.** Of the 117 runs in B that fit the training set, 113 are exact on all 432 inputs. The other 4 (one at 4 flips, three at 8) miss 3–8 of the 263 unseen inputs. The rounded 100.0 for 4 flips hides that one run. The test points lost in Steps 26–32 come from training stalling at local optima with poor training fits, not from overfitting.

**Conclusion.** For MONK‑2 the bottleneck is search, not architecture. A wide‑neck chain with a provably exact and bounded backward pass can hold the exact function, but the greedy flip search (with pair search and perturbation) only finds it from within about 8–16 flips. Better search is the next lever, for example restarts, annealing‑style acceptance of worse flips, or larger coordinated moves. A wider architecture is not. *(Step 43: with the better search of Step 35, a wider one helps too: `[16,8,8]` fits MONK‑2 in 27 of 40 runs, `[8,4,4]` in 3.)*

---

### Step 34 — SAT: which shapes can represent MONK‑2 at all?

Step 33 showed one shape that can hold MONK‑2 but that training can't find its way into. This step asks the capacity question for every small shape. Can *any* setting of the shape's weights compute MONK‑2 exactly? A SAT solver answers that for certain. `sat_repr.py` writes the question as one Boolean formula and hands it to CaDiCaL (python‑sat, installed in the project's `.venv`):

- every weight is a variable;
- every neuron has a value variable on every input;
- AND and OR gates are encoded exactly, and the no‑contradiction rule is a clause;
- the output must equal the label.

A model is a working network. UNSAT is a proof that no weight setting works. It is a measuring tool, not a learner, since it is given the whole target, and it stays Boolean throughout.

**Making it tractable.**

- **Symmetry breaking.** A layer's neurons are interchangeable, so they are required to appear sorted by their incoming weights. Any solution can be sorted that way, so this loses none.
- **An exact reduction.** Exactness on the 64 inputs where every attribute not at its first value takes its *second* value is necessary for exactness on all 432. On those inputs every raw literal is `f_i`, `¬f_i` or a constant. So the shape restricted to them is the same shape over the six bits `f_i`, with constant neurons allowed (a neuron reading `f` and `¬f`). UNSAT there is therefore a proof for the full shape. A solution maps back to the 17 one‑hot inputs: an AND constant becomes `f_i ∧ (second value)`, an OR constant becomes the OR of all of the attribute's values. The mapped network is then checked on all 432 inputs.

Without the reduction, even the Step 33 shape (known solvable) timed out after 5 minutes. With it, the solver solves it in 18 s.

**Checks.**

- The solver agrees with exhaustive search on all 2‑input functions.
- Symmetry breaking changed no verdict on 200 random 4‑input targets across five multi‑layer shapes. Neither did starting from a subset of rows and adding counterexamples (256 three‑input targets, plus a unit test on multi‑layer shapes).
- Controls: MONK‑2 as a flat DNF needs exactly 15 terms (15 SAT, 14 UNSAT), as its 15 essential prime implicants require.
- The key UNSAT result below (2 stages, width 4, 2‑bit neck) was confirmed by three solvers: CaDiCaL 1.9.5, CaDiCaL 1.5.3 and Glucose 4.

Solver time limits were enforced from outside, by killing the process, and a timeout is reported as *undecided*.

**Results** (`test.py` section 20, run with `.venv/bin/python`): 81 shapes at 600 s each, then the 12 undecided ones below 356 weights again at 1 hour each.

```
Step 32's width-4 shapes for 3-layer MONK-2         #W    verdict
  chain k=1 S=2 w=4 b=2                              308   UNSAT  (proof; 3 solvers)
  chain k=1 S=2 w=4 b=4                              340   undecided after 1 h
  chain k=2 S=2 w=4 b=2                              372   SAT
  chain k=2 S=2 w=4 b=4                              404   SAT
  chain k=1 S=3 w=4 b=2                              476   SAT
  chain k=1 S=3 w=4 b=4                              540   SAT
Step 30's one-bit chains (width 4)
  chain k=1 S=2 w=4 b=1                              292   UNSAT
  chain k=1 S=3 w=4 b=1                              444   SAT
Shared networks of Steps 24-32
  shared [8,4]    (the 2-layer MONK-2 case)          340   UNSAT
  shared [8,4,4]  (the 3-layer MONK-2 case)          372   SAT
Two-stage, k=1 chains with a 2-bit neck, by width
  w=4: UNSAT    w=5: undecided (600 s)    w=6: SAT    w=7: SAT    w=8: SAT
Smallest shapes
  every stage chain with ≤ 266 weights               UNSAT  (all 24 proved, incl. flat DNFs up to 7 terms)
  267-354 weights: 6 shapes undecided after 1 h, 11 proved UNSAT (incl. the 8-term flat DNF)
  smallest solvable found: chain k=2 S=2 w=4 b=1     356   SAT
  smallest solvable with k=1: chain S=2 w=5 b=4      425   SAT  (S=2 w=6 b=1: 438; S=3 w=4 b=1: 444)
```

The full 81‑row table, with solve times, is in section 20's output. In the six undecided shapes (2 stages k=2 w=3 with b=2/3, 4 stages k=1 w=2 with b=2, 2 stages k=1 w=4 with b=3/4, and 4 stages k=2 w=2 with b=2) the solver neither found a network nor a proof within an hour.

What this shows:

- **For most of Step 32's shapes, the 3‑layer MONK‑2 gap is search.** Four of the six width‑4 shapes can represent MONK‑2 exactly, and training reached only 75–81% train in them. One cannot: the 2‑stage, 2‑bit chain at 308 weights. Its −2.7 is at least partly a hard capacity limit. The 2‑stage 4‑bit chain (340 weights) is undecided.
- **The 2‑layer shared network used for MONK‑2 since Step 24 can't represent MONK‑2.** No [8,4] network fits it; [8,4,4] can. The 2‑layer MONK‑2 numbers in Steps 24–32 were capacity‑limited, while the 3‑layer ones were not. *(Step 43: the second layer was too narrow, not the network too shallow. An `[8,8]` network with 46 weights computes MONK‑2 exactly.)*
- **Neck width is not what limits representation.** One‑bit necks suffice at width 6 (2 stages), at width 4 with 3 stages, and with two AND layers per stage at width 4. In a 1‑bit solution, the bit is 1 for every first‑value pattern with ≤1 or ≥4 first values and for some of the 2s and 3s, a coarse flag that the next stage refines from the raw inputs, not a count. Two‑bit necks work at width 6, and at width 4 with 3 stages or k = 2. They fail only in the narrowest 2‑stage shape. So Step 32's gains from wider necks came from making the exact solution *easier to find*, not from making it possible: at 3 stages and width 4, the one‑bit chain (Step 30) can already represent MONK‑2.
- **The smallest stage chain that can represent MONK‑2 has between 267 and 356 weights.** Everything up to 266 is proved impossible. The smallest solvable chain found has 356 weights (two stages, each two AND layers of width 4, and a 1‑bit neck). Six shapes in between are undecided. For comparison, the shared 3‑layer network has 372 weights, and the flat 15‑term DNF 525.

**Conclusion.** Search, not capacity, is the main obstacle in the shapes the experiments used. It is not the only one: the 2‑layer shared network and the smallest 2‑stage chain cannot represent MONK‑2 at all. The SAT tool now gives a certified baseline for any shape: whether a perfect fit exists, and if so, an explicit network to start a search from or to compare against.

---

### Step 35 — Better search: where the trainer stops, and three searches that get further

Steps 33–34 showed that the 3‑layer MONK‑2 gap is mostly search. Several of the shapes tested can represent MONK‑2 exactly, and `train()` never finds a solution. This step diagnoses where `train()` stops, then tries three searches (`search.py`). All three keep the network Boolean: the state is the weight bits, moves flip weights or rewrite a neuron's mask, and moves are scored by integer error counts.

**One fact that makes local search cheap.** The exact backward pass, run on all rows instead of only the error rows, gives for every weight the exact rows where flipping it changes the output. So the change in error count of *every* single flip comes from one backward pass (`flip_deltas`, about 0.1–0.2 ms on these shapes). Tests check it against brute force.

**The three searches.**

1. **Tabu search.** Each step takes the best single flip that isn't tabu, even if it makes things worse. A flipped weight then stays tabu for 5–15 steps, unless flipping it would beat the best loss so far. After 2,000 steps without a new best, the search restarts from the best state with 8 random flips.
2. **Simulated annealing, with integer‑only acceptance.** A random safe flip that adds Δ errors is accepted when ⌈Δ·c/4⌉ fresh random bits are all 0. That is Metropolis acceptance with probability 2^(−Δc/4), rounded to whole bits. The integer `c` rises from 8 to 100 over the run. **This does not break the project's rule:** there is no real‑valued temperature, only an integer and random bits, and the network itself is untouched by any number.
3. **Neuron mask rewrites (Boolean target propagation).** For one neuron, flip its value on every row. The rows where that changes the output are the rows where the neuron decides the outcome, and on each of them the label says which value the neuron *should* take. A greedy cover then picks the mask that agrees with as many of those rows as possible. For an AND or OR neuron (and for the output OR's selection), the mask is a set of input literals, never a literal with its complement. Only that neuron's value changes, so the predicted loss is exact, and a test checks it. Each step applies the best rewrite over all neurons if it lowers the loss, and otherwise makes 4 random flips. After 100 such kicks without a new best, it returns to the best state.

**Setup** (`test.py` section 21). Six shapes, all able to represent MONK‑2:
- the four width‑4 chains of Step 32 that Step 34 proved representable;
- the hand‑built shape of Step 33;
- shared [8,4,4].

The cases use Step 26's seeds 0–19, on the 169 MONK‑2 training rows. A *fit* is exact on all of them. Budgets are counted in moves so runs reproduce from their seed, and are set to about 60 s each:
- `train()`: 6 restarts at `max_stuck=50`;
- tabu: 100k steps;
- annealing: 400k proposals;
- rewrites: 30k steps.

The tuning choices (tabu tenure, annealing schedule, rewrite kick size) were made on separate seeds (100–103), not on the evaluation seeds.

**A. Where `train()` stops.** This is the state one `max_stuck=50` run ends in, as in Steps 26–32:

```
                             errors  improving  Δ=0 flips that   improving pairs        random Δ=0 walks
                                     flips      change outputs   (mean; runs with any)  reaching an exit (mean steps)
chain k=2 S=2 w=4 b=2         41.9    0          1.0             1.1   12/20           65%  (70)
chain k=2 S=2 w=4 b=4         36.5    0          1.6             0.9    7/20           55%  (78)
chain k=1 S=3 w=4 b=2         31.6    0          1.1             0.6    5/20           38%  (86)
chain k=1 S=3 w=4 b=4         33.4    0          1.1             0.6   11/20           46%  (78)
hand-built shape (w=6 b=3)    24.4    0          2.3             1.0    9/20           65%  (73)
shared [8,4,4]                29.8    0          1.1             1.8   12/20           68%  (58)
```

Every run stops with no improving single flip, as it must. But these are mostly *plateaus*, not true local optima. Besides about 1–2 flips that fix as many rows as they break, there are 150–250 "silent" flips that change no output, and random walks over such neutral flips reach a state with an improving flip in 38–68% of tries, after about 60–90 steps. Improving *pairs* also exist in 5–12 of 20 runs. `train()`'s pair search missed them, because it only tries pairs that change its first error row.

**B. Exact fits** (of 20 seeds) with about 60 s of moves each. Times are wall times with 16 runs in parallel.

```
                             train() ×6          tabu                anneal              rewrite
                             fit  train  test    fit  train  test    fit  train  test    fit  train  test
chain k=2 S=2 w=4 b=2        0    82.3   75.7    1    96.2   90.3    0    88.6   81.0    6    98.8   95.0
chain k=2 S=2 w=4 b=4        0    83.5   75.6    2    95.3   87.6    0    88.9   81.3    9    99.3   96.4
chain k=1 S=3 w=4 b=2        0    84.7   74.7    0    92.0   82.2    0    90.9   81.7    1    98.2   92.1
chain k=1 S=3 w=4 b=4        0    85.8   75.0    1    95.0   85.7    0    90.9   80.9    9    99.4   95.6
hand-built shape (w=6 b=3)   0    88.1   75.6    5    98.7   89.2    1    96.5   86.7    8    99.1   94.0
shared [8,4,4]               0    87.0   77.3    1    97.3   89.4    0    95.1   85.8    6    99.2   95.5
total                        0/120               10/120              1/120               39/120
```

The rewrite fits took a median of 7k–25k steps, about 26–88 s of wall time. Section 21's output has the times and standard errors for every row. Mean wall time per run was 46–124 s across methods, which is comparable: rewrite runs took the longest, at 73–124 s, against 67–94 s for `train()`.

What this shows:

- **Better search closes most of the MONK‑2 gap.**
  - Neuron mask rewrites reach exact fits in 39 of 120 runs, where `train()` with the same budget reaches none.
  - Runs that don't fit still end at 98–99% train accuracy.
  - Test accuracy rises from 75–77% to 92–96% on every shape, including the shared [8,4,4] network, which goes from 77.3% to 95.5%.
  - For comparison, Step 25's final MONK‑2 number (configuration chosen by 5‑fold CV) was 82.5%, and the decision tree's is 86.6%. Shared [8,4,4] has been a fixed case since Step 26, and the rewrite settings were tuned only on training fits of other seeds, so its 95.5% involves no selection on test. It is one fixed configuration, though, not the CV protocol of Step 25, and its shape was not chosen by any validation. *(Step 43 runs Step 25's protocol with rewrites: 92.5 ± 1.1 on MONK‑2, against the tree's 86.6.)*
- **Rewrites beat single‑flip searches because they make big, exact moves.** One rewrite can change many weights of a neuron at once, and its effect is known exactly from that neuron's sensitivity. That crosses plateaus that single flips have to wander. Tabu is second (10/120, 88–90% test), annealing last (1/120). Annealing's random proposals mostly land on silent flips, so it makes little progress in the budget, though it still beats `train()`'s test accuracy by 5–10 points.
- **The diagnosis explains the old ceiling.** `train()` stopped on plateaus it could have walked across. Its neutral‑move option (Step 17) was off in these runs, and its pair search sees only one error row. The failures were not deep local optima.
- **The shape matters less than the search.** With rewrites, chains bounded by k + 1 trace layers (Step 32) do as well as the shared network: 95–96% test for the width‑4, 4‑bit chains against 95.5%. *(Step 43: among ordinary networks the shape matters a lot. Under the same search, `[8,16]` gets 97.5% of the unseen rows over 40 random training sets and `[32,8]` 86.0%.)*

**Conclusion.** The searches that work here use exactly what Boolean networks offer: exact per‑row sensitivities. Rewriting a neuron's whole mask to match its sensitivity‑derived targets is the strongest of the three, and the network stays purely Boolean throughout.

---

### Step 36 — Rewrites at scale: where the cost goes, and tasks far larger than MONK's

Step 35's mask rewrites were tested on MONK‑2 only: 17 inputs, 169 rows, about 400 weights. This step asks how they behave as the network and the task grow, how the cost splits between the exact backward pass and the mask search, and whether the accuracy carries over. Section 22 of `test.py` holds the experiments; `tasks.py` holds the new tasks. Everything stays Boolean: no part of this step adds a number to the network.

**Two changes first.**
- **A rewrite step now uses one backward pass.** `Circuit.neuron_sensitivities()` returns every neuron's exact sensitivity from the same sweep as the weight derivatives. Step 35 instead re‑simulated the network once per neuron. The rewrite search gives identical results (checked against the Step 35 code on 9 runs: same final weights, same step counts) and runs 3.4× faster on the MONK‑2 shapes.
- **Time caps.** `rewrite_search(..., max_time=)` and `train(..., max_time=)` stop after that many seconds. `train()` still restores its best state. The default is no cap, so earlier results are unchanged. A capped run depends on machine speed, so it isn't reproducible step for step.

**Tasks.** Only the MONK's problems ship with the repo, so the larger tasks are synthetic. Both kinds are chosen so that the right answer is known:
- **Multiplexers** (6, 11, 20, 37 inputs). `k` address bits pick one of `2^k` data bits. This is a standard benchmark for Boolean rule learners. Its exact form is a flat DNF of `2^k` terms with `k + 1` literals each, so the smallest representing shape is known (`[8]` for 11‑mux, `[16]` for 20‑mux, `[32]` for 37‑mux). 37‑mux has 2^37 rows; training and test rows are disjoint random samples.
- **Random teachers.** A random sparse all‑AND network over 64 or 128 inputs labels random rows. A student of the teacher's shape can represent the task exactly, so any shortfall is search or generalization, not capacity. Inputs, rows and network size can all be scaled independently.

**A. Cost of a rewrite step during real runs.** Each run lasts 20 s on a 64‑input teacher task, 2 seeds per point, with one axis varied at a time from a base of student [32,16] and 2,000 rows. Times are per step, with 8 runs in parallel.

```
                  ms/step  backward  masks   neurons   mask ms     stems   exact   brute force
                                             scored    /neuron    traced           vs backward
rows      500       5.1      0.65     3.9     26.4      0.15      14.0%   yes       2.3×
         2000       5.1      0.53     4.1     24.8      0.16       8.2%   yes       2.2×
         8000      12.7      0.86    11.1     20.8      0.53       4.1%   yes       2.5×
        32000      30.5      1.50    28.0     18.6      1.51       4.7%   yes       2.7×
width   [8,4]       2.5      0.16     2.2     11.1      0.20      18.7%   yes       0.8×
       [32,16]      6.1      0.64     4.9     24.6      0.20       7.9%   yes       2.2×
      [128,64]     18.0      3.01     9.4     41.6      0.23       1.7%   yes      17.3×
depth   2           5.0      0.53     4.0     24.8      0.16       8.2%   yes       2.2×
        4          10.2      1.51     7.5     44.1      0.17      14.4%   yes       6.3×
        6          10.6      1.96     7.4     63.9      0.12      19.7%   yes       8.4×
inputs  32          4.1      0.51     3.2     23.3      0.14       6.0%   yes       2.9×
        128        11.7      0.70    10.3     25.4      0.41       9.4%   yes       1.7×
        256        15.9      1.23    12.8     27.5      0.46      14.7%   yes       1.1×
```

(Section 22 has every point, including widths 16 and 64, depth 3, and 64 and 512 inputs.) "Exact": the one‑pass backward pass equals brute‑force re‑simulation on every final network. "Brute force vs backward": how much slower re‑simulation is.

- **The mask search is the bottleneck, at 52–92% of a step** (over 70% everywhere except the widest network, where per‑step bookkeeping outside both parts — applying the rewrite, counting errors, saving the best state — takes a larger share). Each sensitive neuron's greedy climb scores every candidate literal with popcounts over all rows. Its cost per neuron is therefore linear in rows (0.15 → 1.5 ms from 2,000 to 32,000 rows) and in the number of inputs a neuron can read (0.14 → 0.46 ms from 32 to 256 inputs). The number of neurons to search grows with width and depth (11 → 42 from [8,4] to [128,64], and 25 → 64 from depth 2 to 6).
- **The exact backward pass is 10–20% of a step.** It grows with width and depth, and its advantage over re‑simulation grows with them: 2× at the base, 17× at [128,64], 8× at depth 6.

**B. The backward pass under fan‑out and depth.** These are random live AND/OR networks over 32 inputs and 2,000 rows. Every neuron reads exactly 2 literals; the layers are [16, w × d, 4], and the output reads one neuron. Raising `w` raises the fan‑out of the 16 first‑layer neurons, up to 84 readers each, and raising `d` adds reconvergence depth. Each row is the mean over 3 seeds.

```
   w   d   neurons   mean / max fan-out   stems traced   layers per stem   backward    dense scans   brute force
   8   2      36          1.2 /  4             6.2%            2.5           0.2 ms        42%          < 1 ms
  32   8     276          1.9 /  9            19.9%            4.8           4.3 ms        27%            55 ms
 128   8    1044          2.0 / 23             7.1%            4.9          21.2 ms        71%          2353 ms
 512   2    1044          2.0 / 84             0.1%            2.3          57.7 ms        93%          7308 ms
 512   8    4116          2.0 / 84             1.5%            5.1           322 ms        95%             —
```

(Section 22 has all 12 combinations. Brute force was skipped above 1,100 neurons; up to there the two agree on every network.)

- **Fan‑out and reconvergence are not what makes the backward pass expensive.** Stems (signals whose flip reaches two live readers on some row) are 0.1–21% of signals, and a trace runs only 1.3–5.1 layers before it settles. The trace length grows slowly with depth, and no faster with fan‑out. A profile of the 512 × 8 network puts 2% of the time in stem tracing.
- **The cost is the dense weight storage.** Each layer's weights are a full input × output list, so the forward pass, the reader lists and the required‑literal lists are all rebuilt by scanning every slot, set or not. Those scans are 70–96% of the backward pass from width 128 up. That is a data‑structure cost, not an algorithmic one: these networks have 2 set weights per neuron out of 1,024 slots.
- **Even so, the one‑pass backward pass scales far better than re‑simulation:** 127× faster at 1,044 neurons on the widest layers. Re‑simulation cost grows with the square of the network size.

**C. Accuracy on larger tasks.** Rewrites are compared with `train()` (max_stuck=50), both capped at 240 s of wall time. There are 5 seeds, each drawing its own data, teacher and initialization. 16 runs share the machine.

```
                                       train()                        rewrites
task                 rows   student    fit  train   test              fit  train   test            median s to fit
11-mux (of 2,048)     256   [8]        5/5  100.0  100.0              5/5  100.0  100.0                 0.4
                      256   [16,8]     5/5  100.0   97.9 ± 1.6        5/5  100.0   99.1 ± 0.3           0.2
20-mux               2000   [16]       3/5   99.1   98.7 ± 0.8        5/5  100.0  100.0                 11
                     2000   [32,16]    0/5   89.4   85.7 ± 3.0        5/5  100.0  100.0                 12
                     8000   [32,16]    0/5   93.5   93.0 ± 1.2        5/5  100.0  100.0                 16
37-mux               8000   [32]       0/5   82.8   79.6 ± 1.9        0/5   97.7   97.2 ± 0.5            —
                     8000   [64,32]    0/5   68.9   64.7 ± 2.6        3/5   99.9   99.9 ± 0.0          214
                    32000   [64,32]    0/5   63.4   62.5 ± 0.9        0/5   97.9   97.8 ± 0.4            —
teacher, 64 inputs   1000   [16,8]     0/5   82.7   78.6 ± 2.7        3/5   99.7   98.5 ± 0.5          137
                     1000   [32,16]    0/5   79.1   74.1 ± 9.9        4/5  100.0   99.1 ± 0.9           56
                     4000   [32,16]    0/5   90.5   89.6 ± 1.4        3/5   99.8   99.5 ± 0.3           30
teacher, 128 inputs  4000   [32,16]    0/5   58.7   59.0 ± 1.6        0/5   90.4   86.4 ± 2.7            —
                     4000   [64,32]    0/5   58.5   59.1 ± 1.6        0/5   90.9   83.1 ± 1.6            —
total exact fits                       13/65                           38/65
```

- **Rewrites scale far better than `train()`.** They fit 38 of 65 runs, against 13. Beyond 11‑mux and 20‑mux at its exact size, `train()` fits nothing. Rewrites learn 20‑mux exactly from 2,000 rows in about 12 s in every run, and they generalize perfectly (100% on 10,000 unseen rows). On 37‑mux, 3 of 5 runs fit 8,000 rows exactly, with 99.9% test, while `train()` reaches 65–80%.
- **Test accuracy follows train accuracy closely.** Rewrite fits are exact rules, not memorized rows, on every task with a known answer.
- *(Step 43: two readings of this table change. On 37‑mux the width helped, not the second layer: one layer of 64 fits 8 of 8 runs in a median of 14 s, `[64,32]` 6 of 8 in 55 s. And `train()`'s 59% on 128 inputs is what always answering the common label gets.)*
- **The limits.**
  - The tightest shapes: 37‑mux at exactly `[32]` stops at 97.7%, though it can represent the task. More rows also slow it down: 32,000 rows cost 4× more per step than 8,000, and no run fits in the budget.
  - 128‑input teachers stop near 90% train and 83–86% test. *(Step 39: these runs were still improving when the time cap hit, and their teacher was also twice as large as the 64‑input one; with the same small teacher, 128 inputs are learned exactly.)*

**D. Many inputs: dead starts.** The default initialization gives each neuron a literal with probability 0.05. Over 512 inputs that is about 26 literals per first‑layer AND *(corrected from 51 in Step 43)*, so the neuron is almost always 0, no neuron has a sensitivity, and rewrites have nothing to work on: one 512‑input run stayed at 52% train. With density `3/n` (about 3 literals per neuron) the network starts live, 11–21 neurons are scored per step instead of 1–6, and no run is stuck. Over 60 s it does not raise accuracy beyond that, though: 128–256 inputs reach 78–92% train either way.

```
inputs   density   train (2 seeds)   test (2 seeds)   neurons scored per step
 128      0.05       91.5   87.0      89.0   80.7         26.9   27.6
 128      3/n        91.7   83.7      90.3   73.2         27.7   34.8
 256      0.05       87.5   78.2      85.1   70.3         28.7   18.8
 256      3/n        85.2   85.8      83.6   82.4         22.0   28.0
 512      0.05       82.3   52.4      80.5   50.7          5.9    1.0
 512      3/n        79.7   77.1      69.7   76.5         21.0   11.4
```

**Where the bottlenecks are, in order:**
1. **The mask search.** Its cost per neuron is linear in rows and in a neuron's candidate literals. Candidate scoring could be cut by scoring only literals that disagree with some target row, by sampling rows, or by caching popcounts between steps.
2. **Dense weight lists.** They dominate the backward pass from width 128 up. Storing each neuron's set literals, rather than scanning every slot, would remove most of it.
3. **Many inputs.** The default init is dead at 512 inputs, and search with 128+ inputs is slow to improve.

Fan‑out and reconvergence, the reason the exact backward pass was hard to build, are not on this list.

**Conclusion.** Rewrites scale. Exact Boolean derivatives plus whole‑neuron rewrites learn multiplexers up to 37 inputs and random 64‑input circuits from a few thousand rows, usually exactly. Within the same time cap the flip‑based trainer fits only 11‑mux and 20‑mux at its exact size. The exact backward pass is no longer the expensive part. The cost now sits in the mask search and the dense weight storage, and neither is a limit of the method itself.

---

### Step 37 — Speed in Python: sparse weight lists and a faster mask search, results identical

Step 36 named two costs: the dense weight scans in the forward and backward passes, and the greedy mask search. This step makes both cheaper in plain Python, plus NumPy where it helps. The interfaces stay the same, so the algorithm can keep changing. Weights stay bits, and every operation is still Boolean or an integer count. There is no C or CUDA; those wait until the algorithm is mostly settled.

**Results are identical.** Section 23 of `test.py` loads `circuits.py` and `search.py` from the Step 36 commit (`1bd72be`) out of git and runs both versions from the same seeds. The forward pass, every neuron sensitivity, every weight derivative (in the same order), whole 300‑step rewrite runs, and tabu and annealing trajectories all match. It checks 12 seeded runs on MONK‑2, a 64‑input teacher and 20‑mux, all 18 Step 36 cost points, and all 12 fan‑out networks. `tests/test_speed.py` checks the same properties quickly.

**What changed.**
1. **Sparse weight lists** (`circuits.py`).
   - A `Circuit` layer's `W` is still a dense list of 0/1 rows, read and written as before. Its rows and the matrix are now list subclasses that note which neurons a write touched.
   - The layer keeps each neuron's sorted list of required inputs (`layer.reqs()`) and rebuilds it only for the neurons that changed. That covers flips, row replacement, slice writes, reassigning `W`, `set_state` and pickling (tests check each).
   - The forward pass, the reader lists (`_consumers`, now cached until a weight changes) and the backward pass's required‑literal lists read these lists instead of scanning every slot.
2. **Bound pruning of the rewrite step** (`search.best_rewrite_step`).
   - A rewrite of neuron *j* cannot end below `|wrong rows where j has no say|`, the errors it can't touch. Neurons are searched in order of that bound, and the search stops once the bound can't beat the best rewrite found.
   - Ties still go to the first neuron in the old order, so the chosen rewrite is the same.
   - In two profiled runs it skipped 23% and 45% of the sensitive neurons.
3. **Vectorized literal scoring** (`search._best_mask`).
   - Each climb step scores every candidate literal at once, as NumPy popcounts over a (literals × 64‑row words) array built once per layer per step.
   - The forbidden‑pair check is derived from the (small) current mask instead of looping over all literals.
   - Below 256 literal‑words, or without NumPy ≥ 2 (the project `.venv` has none), the Python loop runs instead. A test checks that both paths give the same runs.

**Speed at the Step 36 cost points.** Each point is the best of several repeats, run one at a time, with old and new code started from the same mid‑run state.

```
                    backward pass        mask search          whole rewrite step     all weight     new step:
                    (sensitivities)      (one step's choice)                         derivatives    backward / masks / kicks
rows      500      0.38 → 0.16  2.4×     1.98 →  1.19  1.7×    3.00 →  1.69  1.8×       1.3×        12% / 64% / 20%
         2000      0.45 → 0.21  2.1×     2.00 →  0.92  2.2×    3.05 →  1.69  1.8×       1.3×        15% / 54% / 27%
        32000      0.95 → 0.74  1.3×    19.39 →  7.60  2.6×   21.68 →  8.83  2.5×       1.1×         9% / 82% /  5%
width  [8,4]       0.12 → 0.07  1.7×     0.95 →  0.46  2.1×    1.13 →  0.69  1.6×       1.1×        13% / 69% / 11%
     [128,64]      2.21 → 0.72  3.1×     4.37 →  1.51  2.9×   11.35 →  6.62  1.7×       1.5×        13% / 23% / 59%
depth   6          2.11 → 1.52  1.4×     9.86 →  4.11  2.4×   12.51 →  6.91  1.8×       1.2×        26% / 56% / 16%
inputs  128        0.57 → 0.24  2.4×     7.18 →  3.19  2.3×    8.95 →  4.04  2.2×       1.2×         7% / 78% / 12%
        512        1.66 → 0.22  7.4×    33.95 → 11.00  3.1×   44.80 → 14.24  3.1×       1.3×         2% / 85% / 11%
```

(All times in ms; section 23 has all 18 points.) On the Step 36 fan‑out networks, the backward pass is 1.3–4.4× faster up to width 128 and 13–18× faster at width 512. The forward pass is 2–78× faster.

What this shows:

- **A whole rewrite step is 1.5–3.1× faster.** Most points sit around 1.8×. The gains are larger with many rows or many inputs, where the mask search dominated.
- **The dense‑scan cost is gone where it mattered.** The forward pass gains up to 78× and the sensitivity pass up to 18×. The backward pass is now 2–26% of a step.
- **The full weight‑derivative pass gains only 1.1–1.5×.** That pass is used by `train()`, tabu and annealing. It must report a derivative for every *unset* weight too (adding a literal), so its last loop is dense by nature.
- **The mask search is still the main cost,** at 23–85% of a step. NumPy popcounts turn out to be only about 1.5× faster than Python's own big‑integer ones, which already run in C. Most of the remaining time is real counting work, not interpreter overhead.
- **Kicks are now visible: 5–59% of a step,** and 59% at width 128. A kick draws one random number for every weight (`rng.sample` over the whole weight list) to pick a few. Drawing fewer would change which weights get kicked, so the runs would no longer be identical. It is left as is.

**Next, if more speed is wanted in Python:**
- run each neuron's climb only on the rows it decides (a median of 10–35% of rows);
- batch the climbs of a layer's neurons into one array pass;
- make kicks draw only the weights they use. This changes trajectories, so it needs your go‑ahead.

---

### Step 38 — Three more speedups: lazy kicks help, row‑restricted and batched climbs don't

Step 37 left three candidate speedups:
- kicks that draw only the weights they use;
- running each neuron's climb on the rows it decides;
- batching a layer's climbs into one array pass.

All three are now options of `rewrite_search` (`kick_draw='lazy'`, `mask_mode='rows'` or `'batch'`). After the measurements below, lazy kicks became the default; earlier sections pin the old kick, so Steps 35–37 still reproduce from their seeds. Section 24 of `test.py` measures speed and identity against Step 37 (commit `aaab871`, loaded from git), and the accuracy effect of the one change that alters results. Weights and operations stay Boolean; only how the code computes the same quantities changed.

**Identity.** With the default kick, all three mask modes reproduce Step 37 exactly: the same final weights, steps and best loss, in 12 of 12 seeded runs each (MONK‑2, a 64‑input teacher with 8,000 rows, 20‑mux). Tests also check that a batched climb equals the single climb on random problems.

**Speed at the Step 36 cost points** (one at a time):

```
                 mask search ms (one step's choice)        one kick (4 flips) ms         rewrite step ms (100 steps)     kick share
                 plain     rows           batch            shuffle   lazy                shuffle   lazy                 shuffle → lazy
rows     2000     0.87    2.11  0.4×      0.82  1.1×         0.81    0.041   20×           1.61    1.21  1.3×            28% → 0%
        32000     7.50   25.26  0.3×      7.70  1.0×         0.81    0.042   19×           8.66    8.05  1.1×             5% → 0%
width  [8,4]      0.43    0.43  1.0×      0.44  1.0×         0.18    0.026    7×           0.67    0.58  1.1×            12% → 1%
     [128,64]     1.40    2.44  0.6×      1.37  1.0×         5.22    0.138   38×           6.49    2.69  2.4×            61% → 0%
depth   6         3.74    5.17  0.7×      3.16  1.2×         2.13    0.094   23×           6.51    5.09  1.3×            18% → 0%
inputs  512       8.80   34.16  0.3×      9.11  1.0×         5.44    0.208   26×          12.64   10.22  1.2×            11% → 0%
```

(Section 24 has all 11 points.)

- **Lazy kicks:** a kick is 7–38× faster, kicks fall from 5–61% of a step to about 0%, and a whole rewrite step is 1.1–1.3× faster (2.4× at width 128).
- **Row‑restricted climbs are slower,** 0.3–1.0×. Gathering a neuron's rows out of the packed literals costs more than it saves: it unpacks a layer's bits once per step and repacks each neuron's slice. Packed popcounts over all rows are already cheap.
- **Batched climbs give nothing,** 1.0–1.2×. They give up Step 37's bound‑ordered early stop, and what remains per climb step is Python work (removal gains, the argmax, converting each mask to an array), not popcounts.

**Do lazy kicks change accuracy?** A kick takes the first `n` safe weights of a uniformly random order of all weights. The old code shuffles the whole list; the lazy code draws distinct weights one at a time until it has `n` safe ones. Both pick from the same distribution (a test checks this), but for a given seed they pick different weights, so individual runs diverge. The question is whether the outcomes differ beyond seed noise.

```
MONK-2, Step 35 shapes and settings (30k steps, kick 4), 40 seeds per shape, equal step budgets:
                              exact fits              test accuracy
                              shuffle   lazy          shuffle       lazy
chain k=2 S=2 w=4 b=2          14/40    21/40         95.7 ± 0.5    96.5 ± 0.5
chain k=2 S=2 w=4 b=4          19/40    18/40         96.5 ± 0.4    96.5 ± 0.4
chain k=1 S=3 w=4 b=2           8/40    12/40         92.9 ± 0.5    92.8 ± 0.5
chain k=1 S=3 w=4 b=4          21/40    16/40         95.6 ± 0.3    95.9 ± 0.3
hand-built shape (w=6 b=3)     20/40    13/40         94.5 ± 0.4    93.8 ± 0.5
shared [8,4,4]                 11/40    11/40         95.2 ± 0.4    95.2 ± 0.5
all shapes                     93/240   91/240        95.1          95.1

Step 36 tasks, 120 s cap each (equal wall time), 10 seeds per task, 13 tasks:
all tasks                      72/130   81/130        test differs by > 2 standard errors on 1 of 13 tasks
                                                      (37-mux, 32,000 rows: 97.1 ± 0.5 → 98.7 ± 0.5)
```

- **No, lazy kicks don't cost accuracy.**
  - On MONK‑2 at equal step budgets, fits go from 93 to 91 of 240. That is −0.8 ± 4.4 points, well inside seed noise, and mean test accuracy is the same (95.1% vs 95.1%, ±0.3).
  - Single shapes move by up to 7 fits of 40 in either direction. That is the size of seed‑to‑seed variation for one shape: each shape's ± is about 3 fits.
- **At equal wall time they are slightly ahead,** but not significantly. Fits go from 72 to 81 of 130 (+6.9 ± 6.1 points). One of 13 tasks differs in test accuracy by more than 2 standard errors (37‑mux with 32,000 rows, +1.6 points). With 13 comparisons, one such difference is about what chance gives.
- **What changes, exactly:** which weights each kick flips, and so each run's trajectory after its first kick. Not the distribution of kicks, and not any rewrite. Runs from a given seed no longer match Steps 35–37.

**Conclusion.**
- Lazy kicks are a pure speed gain, about 1.2–1.3× per rewrite step and 2.4× on the widest network, with no measurable cost in accuracy.
- The two identical‑result ideas don't pay in Python. The mask search's remaining cost is popcount work plus per‑climb Python bookkeeping, and moving data around doesn't shrink either.
- **Lazy kicks are now the default** (`kick_draw='lazy'` in `rewrite_search` and `tabu_search`). Every earlier section of `test.py` that reproduces a published run from its seed (sections 21–24, Steps 35–38, including the identity checks against the Step 36 and Step 37 code) passes `kick_draw='shuffle'` explicitly, so their numbers still reproduce exactly. New work uses lazy kicks.

---

### Step 39 — Why rewrites slow down past 128 inputs: there is no hard stall

In Step 36, rewrites stopped near 90% train and 83–86% test on 128‑input teachers, which looked like a stall. This step checks each candidate cause with a measurement, then tests the cheap fixes that follow. Section 25 of `test.py` holds the experiments. The student is [32,16] (all AND) with 4,000 training rows throughout, and everything stays Boolean.

**A. Inputs or function size?** Step 36 had a confound: its 128‑input teacher ([32,16]) was also twice the size of its 64‑input one ([16,8]). Crossing the two separates them. Best train accuracy over time, 4 seeds per row:

```
inputs  teacher    30 s   60 s  120 s  240 s  480 s    test    steps with no        errors removed
                                                                improving rewrite    per new best
  64    [16,8]     99.8  100.0  100.0  100.0  100.0    99.8          39%                38.2
  64    [32,16]    94.1   95.5   96.8   98.5   98.9    98.2          25%                10.3
 128    [16,8]     98.8   99.9   99.9   99.9  100.0   100.0          44%                39.8
 128    [32,16]    87.5   88.7   89.4   91.6   92.5    88.1          23%                 7.6
 256    [16,8]     86.3   89.9   92.1   95.5   97.2    96.8          41%                25.7
 256    [32,16]    76.5   79.7   84.2   89.4   92.5    86.9          28%                 6.1
```

- **It isn't a stall.** Every curve that hasn't reached 100% is still rising at 480 s, and the [32,16] runs found their last improvement at 386–459 s on average. Step 36 stopped the runs while they were still learning.
- **Function size matters more than input count at 128.** With the small teacher, 128 inputs are learned as well as 64. With the large one, even 64 inputs are slow. Each new best then removes about 4–5 times fewer errors (38 → 10 at 64 inputs, 40 → 8 at 128), so far more of them are needed.
- **Inputs add their own cost,** clearly visible at 256: the small teacher still isn't finished after 480 s. Part of this is slower steps: every neuron has twice as many candidate literals to score (Step 36).

**B. The state after 240 s: is something broken in it?** 16 runs: 64 and 128 inputs with the [32,16] teacher, 256 inputs with both.

| Candidate cause | Measurement | Verdict |
|---|---|---|
| Search plateau | Steps with no improving rewrite: 23–28% on the large teachers, *less* than on the easy ones (39–44%) | No |
| Wrong rows that no single neuron decides | 0 in 14 of 16 runs; otherwise 3 of 213 and 26 of 528 errors | No |
| One good term missing | Setting any first‑layer neuron to any of the teacher's own terms lowers the errors in 1 of 16 runs, by 1 | No: the answer is several coordinated changes away *(Step 43: the test puts in half a rule, so it can't see that a whole one is missing. On 15 new stuck networks it helped none, while one whole rule of the teacher helped all 15.)* |
| Dead start | No live neuron at initialization in 14 of 16 runs (default density 0.05) | Real, but the runs recover; see C |
| Greedy climb misses good masks | Climbing from every single literal, not just from the empty and the current mask, finds a better rewrite in 12 of 16 states. It usually saves a few errors, but once took 94 errors to 0, and once 155 to 79 | Real; see C |
| Too few rows | 16,000 rows instead of 4,000 at 128 inputs: train 92.8 → 92.4, test 88.3 → 92.0 | Limits *test*, not train: the train–test gap shrinks from 4.5 to 0.4 points |

**C. Do the cheap fixes help?** 240 s per run, 8 seeds. `rewrite_search` has a new option `multistart`: `True` or a number `n` adds climbs from all or the `n` best single literals on every step where the plain climb finds nothing; `'restart'` adds the full version only when the search returns to its best state, once per best state.

```
                                  128 inputs, [32,16]          256 inputs, [16,8]           256 inputs, [32,16]
                                  train   test    steps        train   test    steps        train   test    steps
plain climbs                       92.8   88.3   13,532         96.8   96.2   20,160         89.9   84.4    9,323
live init (density 3/n)            93.6   89.8   12,688         97.4   96.9   13,635         88.1   83.2    8,146
multi-start, every stuck step      84.8   81.2      388         78.2   77.2      296           —      —       —
multi-start, top 4 literals        91.8   88.2    7,234         94.2   93.5    8,752           —      —       —
multi-start at restarts            93.7   90.4   11,910         96.4   96.1   15,321         89.4   84.9    7,155
live init + multi-start at rest.   93.6   89.8   12,057         98.2   97.9   11,767         88.6   83.7    6,926
```

Standard errors are 0.6–2.4 points on train and 0.7–4.0 on test. Comparing the same seeds directly is sharper (change in test points against plain climbs):

```
                                  128 inputs, [32,16]     256 inputs, [16,8]      256 inputs, [32,16]
multi-start at restarts           +2.0 ± 0.9  (6 of 8)     0.0 ± 2.2  (4 of 8)    +0.5 ± 1.1  (4 of 8)
live init + multi-start at rest.  +1.3 ± 1.8  (4 of 8)    +1.8 ± 1.1  (6 of 8)    -0.7 ± 6.2  (4 of 8)
```

- **No cheap fix reliably moves it.** The best single result is multi‑start at restarts on 128 inputs, +2.0 ± 0.9 points. It does not repeat on either 256‑input task, and with this many comparisons one result at 2 standard errors is weak evidence.
- **Multi‑start is worth its cost only when used sparingly.** On every stuck step it finds something 1–10% of the time and costs so much that a run makes about 300–400 steps instead of 13,000–20,000. At restarts it finds an improvement in 33–78% of tries, at 10–25% fewer steps.
- **A live start doesn't matter at 128–256 inputs.** It does at 512, where the default start can stay dead (Step 36 D).

The defaults stay as they were: `multistart` is off, and the init density is unchanged.

**Diagnosis.** Rewrites don't get stuck past 128 inputs. They make steady progress, in steps that get smaller as the function grows and slower as the inputs grow. The final states show no blind spot and no plateau; what remains is many small coordinated corrections. *(Step 43: what remains is mostly whole missing rules, and the second layer is what makes them hard to add. The same search on one layer of 32 neurons fits most of these tasks in seconds.)* That leaves three levers:
1. **Faster steps.** More steps keep paying: between 240 s and 480 s the 256‑input large teacher still gained 3 points. Step 38 found little left to gain in Python.
2. **Bigger moves.** Rewriting two or more neurons together, since no single change fixes much (Future Plans, item 5). *(Step 40 tried this for two neurons of one layer: it found almost nothing.)*
3. **More rows,** for test accuracy on large functions. That makes sampling rows (item 6) more useful.

---

### Step 40 — Rewriting two neurons together: the pair search doesn't pay

Step 39 ended with "many small coordinated corrections" left to make, and suggested bigger moves. This step builds the smallest one, rewriting two neurons of the same layer in one step, and checks on stuck networks whether it finds anything before spending hours on training runs. It mostly doesn't, so the training benchmarks were not run. Section 26 of `test.py` holds the check (`python -c "import test; test.run_joint_section('A')"`, about 10 minutes); it is not part of the default `test.py` run. Everything stays Boolean, and no solver is involved.

**Why a pair can help at all.** Take XOR with two AND neurons, `a = x0` and `b = x1`, and an OR output. One row is wrong, and no rewrite of one neuron fixes it. Rewriting both, to `a = x0∧¬x1` and `b = ¬x0∧x1`, does. A test checks that the pair search finds this and the single search doesn't.

**Method.** Neurons of one layer don't read each other, so three row masks from the exact backward pass describe a pair completely: `C_a` and `C_b` (rows where flipping one neuron changes the output) and `C_ab` (flipping both). If the new masks change a's value on rows `da` and b's on rows `db`, then

```
output change   Δ = (da ∧ ¬db ∧ C_a) ∨ (¬da ∧ db ∧ C_b) ∨ (da ∧ db ∧ C_ab)
new errors        = popcount(wrong XOR Δ)          exact, no re-simulation
```

- **Choosing the masks.** The first neuron climbs toward the values it should take if the other could do whatever is best on each row. The second then climbs given the first's new values, the first given the second's, and so on until neither gains. Both orders are tried. Each climb is the same greedy one that single rewrites use.
- **Choosing the pairs.** Trying every pair is expensive, so each layer offers a *pool*: the 6 neurons whose own flips cover the most wrong rows. Pairs are tried in order of the fewest errors they could possibly leave, up to a *budget* of 8 per step.

**The check.** 16 end states of 8,000‑step rewrite runs: the four teacher tasks of Step 39 B, 4 seeds each, student [32,16], 4,000 rows. The plain step finds no improvement in any of them. The rule, fixed beforehand, was to go on only if pairs improve at least 8 of the 16 and a plain step plus a pair step costs at most 20 plain steps.

Errors after one step of each kind, from the same state (`*` = the best pair result changed both neurons; the other pair improvements changed only one):

```
inputs  teacher   seed   errors    pairs,    pairs, all        multi-start
                         (plain)   pool 6    sensitive neurons single rewrites
  64    [32,16]     0      125       125        123               124
                    1      234       234        229               200
                    2       74        74         74                74
                    3      190       190        190               173
 128    [32,16]     0      280       280        280               266
                    1      359       359        359               357
                    2      562       562        559               544
                    3      439       439        438               436
 256    [16,8]      0      432       432        432               401
                    1      362       362        362               331
                    2      261       261        261               228
                    3      469       467        467               467
 256    [32,16]     0      505       505        505               489
                    1      676       676        673               662
                    2      215       215        211 *             205
                    3      587       587        585               582

states improved                       1          8                15
  by changing both neurons            0          1                 —
extra cost, in plain steps:  mean   8.3         90               280
                            range   4–19      36–133            67–471
```

Pool 6 here has no budget limit. With the budget of 8 it finds the same single improvement for 3.0 extra plain steps, so a plain step plus a pair step costs 4.0 plain steps on average and 10.2 at most. Times are for the Python path without NumPy, with 8 runs in parallel.

- **The affordable version finds no two‑neuron improvement.** It passes on cost and fails on results: 0 of 16 against the 8 needed. Its one improvement (469 → 467) is a mask for a single neuron that the plain climb had missed.
- **The small pool is part of the reason, but not most of it.** It covers only 6–34% of the pairs. With every sensitive neuron in the pool (every neuron whose flip changes the output on some row), 8 of 16 states improve, by 1–5 errors. In 7 of those 8 the best result again changes only one neuron. Even if those counted toward the 8 needed, the cost is far over the limit.
- **Single rewrites had more left in them than pairs did.** Multi‑start climbs (Step 39) improve 15 of the 16 states, by 1–34 errors, changing one neuron each time. They match or beat the full pair search everywhere except one state (124 against 123). So 15 of these states are stuck only for the plain climb, not for single‑neuron rewrites.
- **MONK‑2 gives nothing either way.** On shared [8,4,4], 3 of 8 runs of 30,000 steps fit. In the other 5, left with 1–5 errors, neither pairs (either pool) nor multi‑start improve anything. *(Step 43: that is only true of end states. Mid‑run, pairs improve 45% of the stuck states. They still don't help whole runs: at equal time on 40 other training sets they fit 27 with `[16,8,8]`, plain rewrites 34.)*

**What this doesn't show.**
- Not that useful pairs don't exist. The pair search uses the plain greedy climb, which the multi‑start column shows missing better masks, so it can miss good pairs too.
- Nothing about pairs where one neuron reads the other, for example a first‑layer term and the second‑layer neuron that uses it. Those need a different algorithm and are untested. Larger groups are untested too.
- Nothing about whole training runs with pairs switched on. The check looks at single steps from end states, and the tuning grid and accuracy benchmarks planned after it were not run.

**Conclusion.** Same‑layer pair rewrites stay in the code as an option of `rewrite_search` (`joint='stuck'`, `'restart'` or `'always'`), off by default. With it off, runs are the same as before (a test compares them with commit `048c20e`, from before this step). Of Step 39's "coordinated corrections", this search finds almost none within a layer. The clearer weakness is the greedy climb within one neuron. Multi‑start gets around it, but at a few hundred plain steps per use, and Step 39 found no reliable gain from it in training. A better climb at a cost close to the plain one is the more promising next step. *(Step 41 tried the simplest one, swapping literals: cheap enough, but it finds too little.)*

---

### Step 41 — Swapping literals in the greedy climb: cheap, but it finds too little

Step 40 left networks where the plain step finds nothing, yet climbing from every single literal often does. So better masks for a single neuron exist and the greedy climb misses them. This step adds the cheapest move that could reach them, swapping one literal for another, and checks on fresh stuck networks whether it finds enough to be worth training with. It doesn't: it improves 6 of 16 states where the rule asked for 8, so the training comparison was not run. Section 27 of `test.py` holds the check (`python3 -c "import test; test.run_swap_section('A')"`, about 7 minutes); it is not part of the default `test.py` run. Everything stays Boolean and is scored by exact integer counts.

**The blind spot.** The climb adds or removes one literal at a time and stops when neither gains. Take a neuron `x2∧¬x1` that should be 1 on input 000 and 0 on 100 and 010 (order x0, x1, x2). It gets two of the three right. Adding `¬x0` changes none of them, because `x2` still holds the neuron at 0. Removing `x2` wins one row and loses another. Doing both gives `¬x0∧¬x1`, which gets all three right.

**Method.** When the climb stops, it applies the best swap if one gains, then goes back to adding and removing. For an AND neuron with value `v`, taking literal `p` out changes the value only on the rows `D` that `p` alone was switching off. Putting `q` in then splits into two parts that don't overlap, and the climb has already scored the first:

```
D            = without[p] ∧ ¬v
gain(p → q)  = add(q) + |req1 ∧ D ∧ q| − |req0 ∧ D ∧ q|          exact, no re-simulation
```

- **OR neurons and the output** are the mirror image: `D = v ∧ ¬without[p]`, and the gain is `add(q) + |req0 ∧ D ∧ ¬q| − |req1 ∧ D ∧ ¬q|`.
- **Skipping.** No swap gains more than `add(q) + |req1 ∧ D|` (OR: `|req0 ∧ D|`), so literals whose bound can't beat the best swap so far are dropped.
- **Complements.** A literal whose complement stays in the mask can't come in. `p → ¬p` is allowed, since `p` is leaving.
- The score rises with every move, so the climb always ends, and never below the plain climb from the same start.

**The check.** End states of 8,000‑step rewrite runs, as in Step 40: four teacher tasks, student [32,16], 4,000 rows. A prototype had already been tried on Step 40's 16 states (seeds 0–3), so those only test the build: one step with swaps gives exactly the prototype's errors on all 16 (8 improve, by 51 errors in total). The question is decided on seeds 4–7, which nothing had been measured on. The rule, fixed beforehand, was to go on to training only if swaps improve at least 8 of these 16 and a whole step with swaps costs at most 2 plain steps on average.

Two other ways to get past the greedy stop are measured beside swaps. *Drop and re‑climb* starts from the better of the two plain ends, takes each literal out in turn, bans it and lets the climb run on; it keeps the best result and repeats while that helps. *Multi‑start* is Step 39's, from the 4 best single literals or from all of them. Errors after one step of each kind, from the same state:

```
inputs  teacher   seed   errors    swaps    drop and   multi-start  multi-start
                         (plain)            re-climb   top 4        all
  64    [32,16]     4      137       136       135         90           90
                    5      257       255       254        245          245
                    6       90        90        89         90           85
                    7       99        98        90         99           94
 128    [32,16]     4      397       397       394        396          392
                    5      215       212       212        214          193
                    6      208       203       202        205          197
                    7      426       426       418        408          408
 256    [16,8]      4      235       235       235        235          235
                    5      736       736       736        736          736
                    6      115       115       115        115          115
                    7       94        94        94         94           94
 256    [32,16]     4      660       653       653        657          652
                    5       94        94        73         73           73
                    6      708       708       702        706          695
                    7       62        62        62         62           62

states improved                        6        11          9           11
errors removed                        19        69        108          167
whole step, in plain steps:  mean   1.39      3.18       3.49          233
                              max   1.70      5.30       4.41          419
```

The plain step finds nothing in any of the 16. Costs are on node00 with NumPy scoring, the path training runs use, backward pass included, with 8 runs in parallel, each on a core of its own. On the Python path without NumPy, a step with swaps costs 1.29 plain steps on average and 1.45 at most.

- **Swaps pass on cost and fail on results:** 1.39 plain steps against the 2 allowed, but 6 of 16 states against the 8 needed.
- **What they find is small.** They remove 1–7 errors per improved state, 19 in all, which is 11% of what full multi‑start removes. On seeds 0–3 it was 22%, and most of that came from one state (432 → 401).
- **Most better masks are more than one exchange away.** Full multi‑start improves 11 of the 16 states. Swaps find something in 6 of those 11, and match its result in none.
- **Drop and re‑climb improves the same 11 states as full multi‑start,** at a small fraction of the cost, but removes fewer errors (69 against 167). It is never worse than swaps here and once beats full multi‑start (90 against 94). It costs 3.2 plain steps, though, about as much as top‑4 multi‑start (3.5), which did worse than plain climbs in Step 39's training runs.
- **Five states have nothing for any of these searches,** among them all four with 256 inputs and the small teacher. On seeds 0–3, the same task was where swaps gained most.

**What this doesn't show.**
- Nothing about training with swaps. The rule stopped the comparison before it ran, so whether many small, cheap gains add up over a run is untested. The code for it is in section 27 (parts B and C), with its seeds and rule fixed and its results unseen; it has only been smoke‑tested with 3‑second runs on other seeds. *(Step 43 ran whole training runs with swaps, 30 s each on 32 fresh seeds: −0.4 ± 0.8 points against plain rewrites. Stopping here was right.)*
- Not that swaps never help. They improve some states at a low cost, and 6 against 8 on 16 states is a narrow miss. The bar was set before the run and was not moved.
- Nothing about drop and re‑climb in training. It was only measured on single steps.
- The fresh states come from the same four tasks as Step 40, with one student shape and one row count.

**Conclusion.** Swaps stay in the code as an option of `rewrite_search` (`swaps='stuck'` or `'always'`), off by default. With it off, runs are the same as before (a test compares them with commit `88ebc4a`, from before this step). Finding the masks the greedy climb misses takes more than one exchange, and the searches that go further cost about 3 plain steps or more on average. The cheap fix to the climb that Step 40 hoped for isn't this one. Step 40's open list is unchanged: rewriting two neurons together when one reads the other, and larger groups. *(Step 42 tries the first.)*

---

### Step 42 — Linked pairs: they win where a rule list already does, not on the two‑layer task

Step 40 left one kind of pair open: two neurons where one reads the other. This step builds it, with a new mask climb that it depends on, and asks two questions. Do linked pairs train better on the teacher tasks? And do they still help on a task that a plain rule list can't solve? The first answer is yes, by a lot: +6.2 ± 0.9 points of test accuracy, with 31 of 32 runs reaching 0 training errors against 3 of 32. The second is not shown: +0.9 ± 0.8 points, short of the 2 standard errors asked for. The second question is the one about the network, because **a rule list with no network solves the first set of tasks in about 0.1 seconds**. Section 28 of `test.py` holds both parts (`python3 -c "import test; test.run_linked_section('AF')"`, about 7 minutes, and `'B'`, about 48 minutes); it is not part of the default `test.py` run.

**Why two neurons have to change together.** To add a missing term to a 2‑layer network, a first‑layer neuron `a` has to compute it, a second‑layer neuron `b` has to read `a`, and the output has to select `b`. Any one of these changes alone does nothing, so the search never makes the first move. The parts are often lying idle: an *idle* neuron is one that nothing with a path to the output reads.

**Method.** When the plain step finds nothing, an idle `a` gets a new mask together with one of three changes above it:

1. **New term:** a second‑layer neuron `b` whose removal changes no output row reads only `a`, and the output selects `b`.
2. **Blocker:** `b` becomes `b ∧ ¬a`.
3. **Replacement:** `b` drops one input and reads `a` (or `¬a`) instead. Other readers of the old input keep it.

`a`'s targets come from masks the exact backward pass already gives. With `y` the labels, `s` the rows where flipping `b` flips the output, and `v` the AND of the inputs `b` keeps:

```
                     a should be 1 on     a should be 0 on
new term             rows wrongly 0       rows rightly 0
blocker              s ∧ b ∧ ¬y           s ∧ b ∧ y
replacement, a       s ∧ v ∧ y            s ∧ v ∧ ¬y         reading ¬a: the two swap
```

- **Exact, no re‑simulation.** `a` was idle, so only `b` changes, and the new error count is a popcount over these rows. The forward pass confirms it on every rewrite, row by row.
- **Deeper networks.** Blockers and replacements work between any two neighbouring layers, and a new term passes up through one idle neuron per layer. There `y` in the table has to be replaced by the value `b` should take, `b XOR wrong`: a deeper `b` may be read through a complement, and then the label is the wrong target. In the last layer the two are the same. This is tested on 3 layers, but all the measurements below use 2.
- **AND layers only.** OR layers, raw‑input skips and reads of earlier layers are refused with an error.

**What `w` is, and what depends on it.**

> **Provisional:** `w` is kept for now. Whether an integer scoring weight fits the project's Boolean rule is still an open question, so everything below that uses it is provisional too. *(Step 43: networks can do without it. Random row masks with plain counts give 88 exact fits where `w` gives 93, of 256 runs, at 0.7 points less on test rows.)*

In a stuck network few rows are wrongly 0 and many are rightly 0. The plain climb counts every row equally, so its first literals suit the large group and lose the small one. The *weighted climb* counts each row to be won `w` times, with `w` the whole‑number ratio between the two groups. It climbs on `w·|P ∧ a| − |N ∧ a|` (`P`: rows where `a` should be 1, `N`: where it should be 0), halves `w`, climbs on from there, and repeats down to `w = 1`, where the score is the true change in errors.

- `w` is an integer that ranks candidate masks while the search runs. No network holds it or reads it, and rewrites are accepted only on true error counts.
- It lives in one function, `_weighted_climb` in `search.py`. Three things use it: linked pairs, the weighted climb for single neurons (`weighted='stuck'`), and the rule list in `baselines.py`. Each has a switch, `use_w=False`, that leaves only the `w = 1` stage. (The rule list also tightens each rule by counting a wrong 1 as 2, 4 and then 8 right ones. That is a scoring weight too, and the switch doesn't remove it.) The plain trainer doesn't touch it.
- **Without it,** linked pairs still improve 11 of the 16 fresh stuck networks below, but remove 401 errors instead of 1,190. Linked pairs without `w` were measured on single steps only, not in training.

**Part A: stuck networks.** End states of 8,000‑step runs, as in Steps 40 and 41. Step 40's 16 states (seeds 0–3) only check the build, since a trial had already used them: linked pairs improve 15 and remove 1,467 of 5,770 errors, exactly the trial's numbers. The question is decided on seeds 8–11, never measured before. The rule, fixed beforehand, was to go on to training only if linked pairs improve at least 12 of 16 and a whole stuck step costs at most 5 plain steps on average. Errors after one stuck step of each kind, from the same state:

```
inputs  teacher   seed   errors    linked   linked    weighted    drop and   multi-start  idle neurons
                         (plain)   pairs    without w climb alone re-climb   all          layer 1, 2
  64    [32,16]     8      213       213       213       211        207         200          0,  8
                    9      159       112       159       154        159         159          2,  9
                   10      332       332       332       318        317         312          0,  7
                   11       43        29        39        33         43          42          2,  5
 128    [32,16]     8      495       406       421       495        495         495          1, 11
                    9      325       242       311       314        317         312          2,  7
                   10      570       570       570       561        566         561          0,  9
                   11      237       147       229       211        230         211          3,  7
 256    [16,8]      8      324       159       323       290        305         290         17, 13
                    9      150        44       150       110        140         110         14, 11
                   10      468       293       293       410        468         410         19, 12
                   11      433       264       413       403        428         403         24, 13
 256    [32,16]     8      552       481       542       541        548         540          9, 11
                    9      471       398       463       465        470         466          3, 10
                   10      659       610       631       654        657         655          8, 11
                   11      148        89        89       147        148         148          5,  5

states improved              13        11        15         11          13
errors removed (of 5,579)  1190       401       262         81         265
whole stuck step,   mean   1.64      1.81      1.95       4.33         243
in plain steps:     max    2.45      2.33      2.23       7.32         438
```

A whole stuck step is the backward pass, the plain step that finds nothing, and then the search named. Costs are on node00 with NumPy scoring, 8 runs in parallel, each on a core of its own.

- **Part A passes:** 13 of 16 against 12 needed, at 1.64 plain steps against 5 allowed.
- **All three misses have no idle first‑layer neuron,** so there was nothing to link.
- **The weighted climb alone matches full multi‑start at a small fraction of the cost:** 262 errors removed against 265, for 1.95 plain steps against 243.
- 12 of the 13 improvements are new terms, and one is a replacement.

**Part B: training at equal time.** 240 seconds a run, stopping early at 0 training errors, 8 runs at a time, all three versions of a seed on the same core. Student [32,16], 4,000 training rows, 5,000 test rows, kick 4, patience 100. *Weighted* and *linked* are tried only on steps where the plain step finds nothing. The rule, fixed beforehand: linked pairs win if test accuracy beats plain by at least 2 standard errors, paired by seed (in B1 averaged over the four tasks, with no task worse by more than 2 of its own). The link gets credit only if it beats the weighted climb alone in the same way.

*B1, rule‑shaped tasks:* Step 41's three training tasks, and a new teacher whose second layer reads each input or its complement at random. Seeds 200–207. *B2, the two‑layer task:* 64 inputs, an OR of 4 neurons, each the AND of 6 complemented first‑layer neurons with 2 random literals each. As a flat list that is about 256 rules. Seeds 200–215.

```
                                                       training       test
task                       version    0 errors   errors       %            %          seconds
teacher 128 in [32,16]     plain       0 of 8    170.5     95.7     92.67 ± 1.52       240
                           weighted    4 of 8     12.8     99.7     97.89 ± 0.52       179
                           linked      8 of 8      0      100.0     99.44 ± 0.18         4
                           rule list                      100.0    100.00 ± 0.00      <0.1
teacher 256 in [16,8]      plain       3 of 8     58.6     98.5     98.28 ± 0.57       196
                           weighted    8 of 8      0      100.0     99.24 ± 0.34        85
                           linked      8 of 8      0      100.0     99.85 ± 0.14       0.1
                           rule list                      100.0    100.00 ± 0.00      <0.1
teacher 256 in [32,16]     plain       0 of 8    324.8     91.9     86.76 ± 3.00       240
                           weighted    2 of 8    211.2     94.7     89.56 ± 3.76       187
                           linked      7 of 8      0.2    100.0     99.33 ± 0.43        49
                           rule list                      100.0    100.00 ± 0.00       0.1
complement 128 in [32,16]  plain       0 of 8    116.6     97.1     95.53 ± 0.56       240
                           weighted    7 of 8      1.6    100.0     99.32 ± 0.20        90
                           linked      8 of 8      0      100.0     99.41 ± 0.12         1
                           rule list                       99.6     99.08 ± 0.22      <0.1
two-layer 64 in [24,4]     plain       8 of 16   100.0     97.5     96.12 ± 1.36       160
                           weighted   12 of 16    17.8     99.6     98.54 ± 0.58        97
                           linked      7 of 16    62.1     98.4     97.05 ± 0.85       156
                           rule list                       99.9     79.75 ± 0.80       0.2

change in test accuracy, points, paired by seed        linked − plain    linked − weighted
B1  teacher 128 in [32,16]                              +6.77 ± 1.51       +1.55 ± 0.56
    teacher 256 in [16,8]                               +1.57 ± 0.64       +0.61 ± 0.33
    teacher 256 in [32,16]                             +12.57 ± 2.94       +9.77 ± 3.80
    complement 128 in [32,16]                           +3.88 ± 0.66       +0.09 ± 0.23
    average                                             +6.20 ± 0.86       +3.01 ± 0.97
B2  two-layer 64 in [24,4]                              +0.93 ± 0.80       −1.49 ± 0.99
```

Seconds are means over the runs, up to the exact fit or the cap; for the rule list, the slowest seed.

- **B1: linked pairs win, and the link gets credit beyond the climb.** They usually fit the training rows exactly within seconds where plain rewrites run out of time. On the complement‑reading teacher, though, the weighted climb alone generalizes just as well; it only takes longer.
- **Winning B1 is not evidence for the network itself.** The rule list adds one AND rule at a time, and it gets 100% test on all three teacher tasks, as good as or better than every linked run. These are the kind of task used since Step 36. The teacher there is an OR of ANDs of ANDs, which is the same thing as a flat list of AND rules. So those steps measured how well the search finds rules, not what a second layer adds. *(Step 43: one layer with the plain search is at least as good as two on every one of these teachers.)*
- **B2: linked pairs don't win.** They are better than plain on 9 seeds and worse on 6, and the average gain is 1.2 standard errors. They do no better than the weighted climb alone, which has the higher average.
- **On B2 the network itself does matter.** Every version, plain included, beats the rule list on all 16 seeds, by 16 points or more on average. The rule list fits 99.9% of the training rows with 112 rules and still gets only 80% of the test rows.
- **Linked pairs run out of idle neurons.** On B2, 99% of their stuck steps found no idle first‑layer neuron, and none was left at the end of any run. That fits the idea that new terms use up neurons early that the task needs for something else, but this test doesn't prove it.

**What this doesn't show.**
- Not that linked pairs do nothing on two‑layer tasks. With 16 seeds the result allows anything from slightly worse than plain to about 2.5 points better.
- Not that the weighted climb wins B2. It is 2.4 ± 1.5 points above plain there, 1.6 standard errors, and that comparison wasn't planned.
- Nothing about freeing neurons once they run out, or about linked pairs and the weighted climb switched on together. Neither was tried.
- Nothing about training without `w`, about 3‑layer students, or about noisy labels. B2 is one task shape at one size. *(Step 43 tried all three. On MONK‑2 in `[16,8,8]`, `w` and linked rewrites fit faster but get 3.5 and 7.5 points fewer unseen rows right. With 5% of the labels flipped, `w` learns 37–44% of the flipped rows and plain rewrites 2–11%.)*
- Little about the best a rule learner could do. The rule list is a simple greedy one, used as a reference. A better one might do better on B2.

**Conclusion.** Linked pairs stay in the code as an option of `rewrite_search` (`linked='stuck'`), and so does the weighted climb (`weighted='stuck'`). Both are off by default, and both are provisional, because they use `w`. With them off, runs are the same as before (a test compares them with commit `8ed535c`, from before this step). Linked pairs teach the network to learn rule lists quickly. Whether they help it do what a rule list can't is still open, and the limit they hit is idle neurons, so freeing neurons is the natural next thing to try. Later steps should be judged on tasks like the two‑layer one, since a rule list solves the teacher tasks.

---

### Step 43 — Looking back: every claim tested on fresh data

After Step 42 I stopped building and looked back over the whole project: which conclusions hold, what was missed, and what the data points to next. That look back worked partly from small samples and from data that had been seen before. This step tests each of its claims on new seeds and new training sets, and tests what turned up along the way. The search itself doesn't change: new ideas are measured here, not added.

`recheck.py` runs it all in eleven parts and saves one row per run in `results/step43/`. Every number below comes from those rows.

```
python3 recheck.py A G          run parts A and G again
python3 recheck.py --show B     print part B's tables from its saved rows, no training
```

- **Rules first.** Each verdict follows a rule committed before the runs it judges: `52770ef` for the claims (parts A–G and CV), then `5ef7530`, `397effb`, `3344007` (H), `d96010d` (I) and `39ab35e` (J) for what the first runs turned up.
- **"Clear"** means at least 2 standard errors, paired by seed or training set where possible, or p < 0.05 for counts of exact fits.
- **"Unseen" rows** are test rows that are not training rows as well. On MONK‑2, 39% of the official test rows are training rows.
- **"One layer"** means one AND layer and the output OR.
- **One harness bug on the way** (`d706ccf`): a kick that removes literals never ended on a network with every literal set. It hung one run of part E, which I then ran again from the start. On 3,000 random networks that aren't full, the old and the fixed kick do exactly the same.

**In short**

- **Of the look back's 33 claims, 21 hold, 5 hold in part, 6 fail,** and one can't be told from this data. The tables below list all of them, and section 8 what it got wrong.
- **Most tasks used since Step 36 don't need a second layer** (section 1). One AND layer does at least as well on 13 of 14, and 7–23 points better on the three teachers with 128 or 256 inputs that slowed two layers down most.
- **Which way up a task is trained matters** (section 2). The teachers are hard for two layers mainly one way up. Training both ways in the same total time and keeping the better network fits 31 of 40 runs with `w` instead of 9.
- **MONK‑2 is not lost to the tree** (section 3). Under Step 25's protocol rewrites get 92.5% and the tree 86.6%. Over 40 random training sets they get 91.7% of the unseen rows and the tree 66.5%.
- **On MONK‑2 the small networks are the ones that generalize, and a narrow first layer finds them** (section 4). `[8,16]`, a shape no earlier step tried, gets 97.5% of the unseen rows.
- **Fitting faster is not fitting better** (section 5). `w`, row masks and linked rewrites all fit MONK‑2 sooner in `[16,8,8]`, and get 3.5–7.5 points fewer unseen rows right.
- **Networks can do without `w`** (section 6). Random row masks with plain counts fit about as often. Together with kicks that remove a literal half the time, they fit 89 of 160 runs on 40 new two‑layer tasks, against 48 with `w`.

**Every claim and its verdict**

*Earlier conclusions it questioned*

| Steps | Claim of the look back | Verdict | Result |
|---|---|---|---|
| 36–42 | Most tasks don't need a second layer | **Holds** | One layer is at least as good on 13 of 14 |
| 36–42 | The teachers are lists of 7–8 or 13–16 rules | **Holds,** but 12–16 | 192 teachers, no row differs |
| 36, 39 | The slowdown past 128 inputs is mostly the shape | **Holds** | One layer: +9.8, +7.4 and +23.3 points |
| 36 | On 37‑mux the width helped, not the depth | **Holds** | `[64]` fits 8 of 8 in 14 s, `[64,32]` 6 of 8 in 55 s |
| 25 | On MONK‑2, network and tree tie on unseen rows | **Only on the official split** | −0.8 ± 2.1 there; +8.5 ± 1.8 over 40 random sets |
| 35 | Rewrites beat the tree on MONK‑2 by more than the readme says | **Holds** | 91.7% against 66.5% over 40 random sets |
| 16, 22, 33 | With rewrites, wider networks fit MONK‑2 more often at no loss | **Holds** | `[16,8,8]` 27 of 40, `[8,4,4]` 3 of 40 |
| 2, 6 | One layer can learn XOR | **Holds** | 20 of 20 seeds, in a median of 12 steps |
| 2, 6 | My rule also asked for parity of up to 6 bits, with the fewest neurons it needs | **Up to 3 bits** | 4 bits in 6 of 20 seeds, 5 and 6 bits never |
| 39 | The test for a missing term couldn't see a missing rule | **Holds** | It helps 0 of 15 stuck networks, one whole rule all 15 |

*Details it said were missed*

| Steps | Claim | Verdict | Result |
|---|---|---|---|
| 13, 35 | Keeping the smallest of several exact fits helps on MONK‑2 | **Holds** | +2.2 ± 0.5 points |
| 35 | Kicks mostly add literals | **Holds** | 80–96% of their flips, on all 7 tasks |
| 35 | With 256 inputs, 23% of kicks change nothing | **No** | 30% |
| 39–41 | Multi‑start, pairs and swaps treat one imbalance of the climb | **Not on MONK‑2** | Section 8 |
| 35 | Rewrites always fit MONK‑1 | **Holds** | 160 of 160 runs |
| 35 | Rewrites learn MONK‑3's wrong labels | **Holds** | 4.9 of 6 in `[16,8,8]` |
| 36 | `train()` learned nothing at 128 inputs, and a live start doesn't help | **Holds** | 58.8% against 59.1% for always answering the common label; live start +2.9 ± 3.1 |
| 36 | "51 literals" should be about 26 | **Holds** | 25.4 ± 0.2 |
| 40, 41 | Moves judged on end states were rejected too early | **No** | They find more mid‑run, but don't help whole runs |
| 42 | Weighted fits are less exact than plain ones | **No** | 99.96% against 99.94% |

*What it said holds*

| Steps | Claim | Verdict | Result |
|---|---|---|---|
| 26, 27 | The backward pass is exact | **Holds** | 0 of 300 random circuits differ from brute force |
| 30 | An OR layer has an AND twin, and a layer read only positively folds away | **Holds** | 0 of 300 differ, each |
| 38 | Lazy kicks draw from the same distribution | **Holds** | p = 0.77 over 200,000 kicks each |
| 35 | Depth helps on MONK‑2 at equal training fit | **For the second layer** | Where both fit, `[32,8]` beats `[32]` by 5.4 ± 1.2 points; a third layer adds nothing clear |
| 42 | Depth helps on the two‑layer task | **Holds** | 96.9% against 76.8% |

*Its new ideas and guesses*

| Claim | Verdict | Result |
|---|---|---|
| Row masks can replace `w` | **In networks, yes** | 88 fits against 93 of 256; up to 2.5 points less for rule lists |
| Kicks that remove half the time help on two‑layer tasks | **Accuracy yes, fits not clearly** | +2.6 ± 0.6 points with `w`; 30 → 32 fits of 80 on new shapes |
| … and hurt MONK‑2 | **No** | 40 of 60 fits against 44 |
| … because they hit literals the network needs | **No** | Sparing those leaves 9 of 60 |
| Both ideas together beat `w` with normal kicks on two‑layer tasks | **Holds** | 89 against 48 of 160 fits |
| Depth helps on other counting rules too | **Holds** | Clear on 5 of 5 |
| A task can be the wrong way up for training | **Holds** | Two layers on five teachers, with `w`: 9 of 40 fits as they are, 31 either way up |
| Depth generalizes better because parts are reused | **Can't tell** | 2 of 160 runs without reuse fit |
| Accepting only rewrites that remove 2 errors resists noise | **Narrowly not** | +1.6 ± 0.5 and +1.3 ± 0.7 points on noisy MONK‑3 |

**1. Most tasks since Step 36 need no second layer (part B).** Plain rewrites, 60 s a run, 8 seeds, both shapes one after the other on the same core:

```
                                 two layers                  one layer
task                          shape    fits  test %       shape  fits  test %       one − two
11-mux, 256 rows              [16,8]   8/8    98.8        [16]   8/8    99.5       +0.7 ± 0.6
20-mux, 2,000 rows            [32,16]  8/8   100.0        [32]   8/8    99.9       -0.1 ± 0.1
20-mux, 8,000 rows            [32,16]  8/8   100.0        [32]   8/8   100.0        0.0 ± 0.0
37-mux, 8,000 rows            [64,32]  3/8    99.3        [64]   8/8   100.0       +0.7 ± 0.3
37-mux, 32,000 rows           [64,32]  2/8    98.4        [64]   7/8    99.4       +1.0 ± 0.8
teacher 64 [16,8], 1,000 rows [32,16]  6/8    97.4        [32]   8/8    99.9       +2.6 ± 0.8
teacher 64 [16,8]             [32,16]  6/8    99.8        [32]   8/8   100.0       +0.2 ± 0.2
teacher 64 [32,16]            [32,16]  0/8    91.2        [32]   8/8   100.0       +8.8 ± 1.9
teacher 128 [16,8]            [32,16]  5/8    98.5        [32]   8/8   100.0       +1.5 ± 0.9
teacher 128 [32,16]           [32,16]  0/8    89.3        [32]   6/8    99.1       +9.8 ± 1.7
teacher 256 [16,8]            [32,16]  0/8    92.0        [32]   7/8    99.3       +7.4 ± 2.7
teacher 256 [32,16]           [32,16]  0/8    75.2        [32]   4/8    98.5      +23.3 ± 2.3
complement 128 [32,16]        [32,16]  0/8    94.6        [64]   0/8    96.2       +1.6 ± 1.0
two-layer 64                  [32,16]  2/8    96.9        [256]  0/8    76.8      -20.1 ± 2.5
```

- **The teachers are short rule lists.** In all 192 teachers that Steps 36–42 drew, the second layer reads the first only as it is, never complemented. By Step 30's theorem the two layers then fold into one: 7–8 rules for a `[16,8]` teacher, 12–16 for a `[32,16]` one. The folded lists agree with the teachers on all 960,000 rows checked.
- **So "rewrites slow down past 128 inputs" (Steps 36 and 39) was mostly the shape being trained.** With two layers, a missing rule needs a first‑layer neuron, a second‑layer neuron and often the output to change together. With one layer it is one rewrite.
- **Part of the difficulty is real.** With 256 inputs and the large teacher, one layer still fits only 4 of 8 runs. Neither shape fits the teacher that reads complements.
- **The two‑layer task does need its second layer:** 96.9% against 76.8%.
- **37‑mux (Step 36):** `[32]` against `[64,32]` changed width and depth together. Taken apart, with 120 s a run, `[32]` fits 1 of 8, `[32,16]` 0, `[64]` 8 in a median of 14 s, and `[64,32]` 6 in 55 s. The width helped, not the depth.

**2. Which way up a task is trained matters (parts E and J).** The output is an OR, so 1 and 0 are not alike: a network lists the reasons to answer 1. Trained on flipped labels it lists the reasons to answer 0, and a NOT on the output, one more bit, turns its answer back. `[64,16]`, 16 s a run, 8 seeds, test % and exact fits:

```
                                 labels as they are              flipped       difference
teacher 128 [32,16]   rule list    100.0 ± 0.0           67.8 ± 0.9           -32.2 ± 0.9
                      plain         81.1 ± 1.0    0/8    90.3 ± 3.7    3/8     +9.2 ± 4.0
                      with w        81.0 ± 1.3    0/8   100.0 ± 0.0    8/8    +18.9 ± 1.3
complement 128        rule list     98.8 ± 0.4           67.1 ± 1.6           -31.7 ± 1.4
                      plain         87.1 ± 2.6    0/8    95.1 ± 0.7    0/8     +8.0 ± 3.0
                      with w        88.6 ± 3.8    0/8    98.2 ± 0.4    1/8     +9.6 ± 3.7
two-layer 64          rule list     79.2 ± 1.3           71.5 ± 0.7            -7.7 ± 0.8
                      plain         83.6 ± 3.7    1/8    72.7 ± 2.2    0/8    -10.9 ± 4.7
                      with w        94.0 ± 2.9    4/8    77.5 ± 1.9    0/8    -16.5 ± 2.8
20-mux, 2,000 rows    rule list     98.9 ± 0.4           99.2 ± 0.3            +0.3 ± 0.5
                      plain         99.9 ± 0.1    8/8    99.9 ± 0.0    8/8      0.0 ± 0.0
                      with w       100.0 ± 0.0    8/8   100.0 ± 0.0    8/8      0.0 ± 0.0
```

- **A two‑layer network learns the teachers better upside down, a rule list far worse.** All of a teacher's 0s have one reason: none of its rules fires. One second‑layer neuron can say that by reading the first‑layer neurons complemented, one for each rule. A missing rule is then one rewrite away, as in a one‑layer network.
- **For the two‑layer task it is the other way round.** Neither way up suits every task, so it has to be chosen per task.

The better way up can be found by trying both. In part J a run gets either 30 s on the labels as they are, or 15 s each way up, after which the network with fewer training errors is kept. 8 fresh seeds, exact fits and test %:

```
                          two layers,        two layers,        one layer,        either way minus
                          as they are        either way         as they are    as they are     one layer
plain search
  teacher 64 [32,16]     0/8   93.1 ± 1.6   8/8  100.0 ± 0.0   8/8  100.0 ± 0.0     +6.9 ± 1.6     0.0 ± 0.0
  teacher 128 [16,8]     1/8   98.0 ± 0.5   8/8  100.0 ± 0.0   8/8  100.0 ± 0.0     +2.0 ± 0.5     0.0 ± 0.0
  teacher 128 [32,16]    0/8   79.6 ± 3.3   2/8   94.1 ± 2.1   6/8   99.2 ± 0.5    +14.5 ± 3.9    -5.1 ± 1.7
  teacher 256 [16,8]     0/8   91.6 ± 1.1   6/8   98.2 ± 1.3   7/8   99.4 ± 0.6     +6.6 ± 1.7    -1.2 ± 1.2
  teacher 256 [32,16]    0/8   79.0 ± 2.5   0/8   85.7 ± 2.8   2/8   96.2 ± 1.5     +6.8 ± 3.8   -10.5 ± 2.1
  complement 128 [32,16] 0/8   92.2 ± 2.6   0/8   97.5 ± 0.5   0/8   97.0 ± 0.5     +5.3 ± 2.6    +0.5 ± 0.6
  37-mux, 8,000 rows     2/8   97.6 ± 1.0   0/8   95.4 ± 1.6   5/8   99.5 ± 0.3     -2.1 ± 0.8    -4.1 ± 1.5
  two-layer 64           3/8   92.6 ± 3.2   1/8   89.6 ± 3.2   0/8   77.1 ± 1.0     -3.0 ± 1.1   +12.5 ± 3.2
with w
  teacher 64 [32,16]     2/8   96.7 ± 1.3   8/8   99.9 ± 0.1   8/8  100.0 ± 0.0     +3.2 ± 1.3    -0.1 ± 0.1
  teacher 128 [16,8]     6/8   99.5 ± 0.3   8/8  100.0 ± 0.0   8/8  100.0 ± 0.0     +0.4 ± 0.3     0.0 ± 0.0
  teacher 128 [32,16]    0/8   80.5 ± 2.3   7/8   99.9 ± 0.1   8/8  100.0 ± 0.0    +19.5 ± 2.3    -0.1 ± 0.1
  teacher 256 [16,8]     1/8   94.4 ± 1.7   7/8   99.8 ± 0.2   8/8  100.0 ± 0.0     +5.4 ± 1.7    -0.2 ± 0.2
  teacher 256 [32,16]    0/8   80.7 ± 2.9   1/8   94.9 ± 1.8   4/8   98.7 ± 0.7    +14.2 ± 3.0    -3.7 ± 1.2
  complement 128 [32,16] 0/8   95.4 ± 2.8   1/8   98.8 ± 0.2   0/8   98.2 ± 0.3     +3.4 ± 2.7    +0.6 ± 0.3
  37-mux, 8,000 rows     7/8   99.9 ± 0.1   5/8   98.7 ± 0.7   5/8   98.7 ± 0.7     -1.2 ± 0.6     0.0 ± 0.5
  two-layer 64           4/8   96.3 ± 2.1   3/8   92.6 ± 3.1   0/8   78.9 ± 0.9     -3.6 ± 2.4   +13.8 ± 3.1
```

- **On the teachers this closes most of the gap between two layers and one.** Over all five, two layers fit 31 of 40 runs instead of 9 with `w`, and 24 instead of 1 with the plain search. One layer fits 36 and 31. My rule asked for the gap to close on every teacher, and it doesn't: on the `[32,16]` teacher with 256 inputs two layers stay clearly behind with both searches, and with 128 inputs they do with the plain one.
- **The networks do write down why a row is 0.** In the 51 exact fits of flipped teachers, the second layer reads 881 first‑layer neurons complemented and 33 as they are. In 33 of those networks the output reads a single second‑layer neuron.
- **The time spent on the worse way up is lost.** 37‑mux and the two‑layer task lose 1–4 points, clearly so with the plain search. By my rule that makes it confirmed with `w` and not with the plain search. MONK‑2 loses nothing: +0.2 ± 0.7 points with the plain search, and no change at all with `w`.

**3. MONK‑2 was not lost to the tree (parts C and CV).** 40 random training sets of 169 rows under MONK‑2's rule, tested on the other 263 rows:

```
                             unseen %        minus the tree     exact fits
always the common label     67.7 ± 0.3         +1.2 ± 1.5
decision tree               66.5 ± 1.4
rule list                   59.3 ± 0.9         -7.1 ± 1.5
train() [8,4], Step 25      74.9 ± 1.1         +8.5 ± 1.8
rewrites [8,4,4]            87.4 ± 1.0        +20.9 ± 1.7          10/120
rewrites [16,8,8]           91.7 ± 0.5        +25.3 ± 1.5         321/400
```

- **The official split happens to suit the tree.** It gets 77.9% of the unseen rows there, a value it reaches on only 4 of the 40 random sets. On average it does no better than always answering the common label.
- **Step 25's network beats the tree on 31 of the 40 sets,** and rewrites in both shapes on all 40.

Step 25's protocol on the official split: the configuration chosen by 5‑fold cross‑validation on the training set, 10 seeds, test accuracy in %:

```
                              MONK-1                    MONK-2                MONK-3 (noisy)
                        official     unseen       official     unseen       official     unseen
decision tree             92.6        89.6          86.6        77.9          89.8        87.7
train(), as in Step 25  98.1 ± 1.0  97.3 ± 1.4    82.5 ± 1.8  77.1 ± 2.1    96.9 ± 0.5  96.5 ± 0.6
rewrites, 4,000 steps   99.7 ± 0.3  99.5 ± 0.4    92.5 ± 1.1  89.0 ± 1.7    94.9 ± 0.7  94.2 ± 0.9
  steps chosen as well  97.1 ± 1.2  96.6 ± 1.4    92.5 ± 1.1  89.0 ± 1.7    97.8 ± 0.6  97.5 ± 0.7
```

- **`train()` reproduces Step 25's table to the last digit,** every configuration included, so this is the same experiment. On unseen rows it ties with the tree on MONK‑2 (−0.8 ± 2.1).
- **Rewrites under the same protocol beat the tree on all three problems.** MONK‑2's comparable number is now 92.5%, not 82.5%. The four candidate shapes were fixed before the run, but two of them come from earlier work that had seen this split's test rows.
- **24 fresh training sets per problem have no such history, and say the same** (part H, shape chosen by cross‑validation): rewrites beat the tree by 11.0 ± 1.5 points on MONK‑1's rule, 17.5 ± 2.8 on MONK‑2's and, with 5% of the labels flipped, 2.3 ± 0.8 on MONK‑3's. On clean MONK‑3 they tie (−0.4 ± 0.4).

**4. What generalizes is a small network, and a narrow first layer finds it (part I).** Part C had mixed up depth, the first layer's width and size. MONK‑2's rule again, 40 fresh training sets with 2 starts each, 12,000 steps:

```
                exact     unseen %,         exact fits after pruning:
                fits      all runs          unseen %       weights
[32]            16/80    76.9 ± 0.6        78.4 ± 1.1         98
[64]            43/80    73.0 ± 0.7        73.5 ± 0.9        108
[8,8]           47/80    95.6 ± 0.7        98.1 ± 0.3         47
[16,8]          36/80    90.4 ± 0.6        93.4 ± 0.9         57
[32,8]          47/80    86.0 ± 0.6        87.7 ± 0.7         69
[8,16]          76/80    97.5 ± 0.3        98.0 ± 0.3         46
[8,8,8]         46/80    95.2 ± 0.7        98.3 ± 0.3         46
[16,8,8]        69/80    92.4 ± 0.8        94.5 ± 0.6         57
[32,8,8]        62/80    84.7 ± 0.9        88.7 ± 1.0         69
[8,16,16]       71/80    96.9 ± 0.6        98.2 ± 0.3         50
```

- **A narrow first layer helps** under the same upper layers: `[8,8]` beats `[32,8]` by 9.6 ± 0.8 points, and `[8,8,8]` beats `[32,8,8]` by 10.5 ± 1.2. The same is true for four of five other counting rules on these inputs, by 3 to 23 points. For the fifth, "at least two of six", every width does about equally well.
- **The second layer helps on new rows, a third doesn't.** `[32,8]` beats `[32]` by 9.1 ± 0.8 points over all runs, and by 5.4 ± 1.2 on the 11 sets that both fit. A third layer of 8 changes `[8,8]` by −0.4 ± 0.8, `[16,8]` by +2.0 ± 0.8 and `[32,8]` by −1.3 ± 1.0. The gain on `[16,8]` comes from fitting more often (69 of 80 runs against 36): on the sets that both shapes fit, none of the three differences is clear.
- **Size explains most of it.** Within one training set, the weights left after pruning and the accuracy on unseen rows go together closely (correlation −0.92 ± 0.01). Exact fits with up to 60 weights get 96–99% of the unseen rows at either depth. One layer needs at least 82 weights in every fit, and gets 73–78%.
- **So keeping the smallest exact fit works better than any fixed shape:** 98.3 ± 0.3% over a set's 20 runs, clearly above the average run of all ten shapes.
- **Narrow first, then wide, is the best single shape here:** `[8,16]` fits 76 of 80 runs and gets 97.5% of the unseen rows. It wins by fitting more often: on the sets that `[8,8]` fits too, the two are level (−0.2 ± 0.4). Most earlier shapes narrowed towards the output. `[8,4,4]`, narrow all the way, rarely fits at all (10 of 120 runs in part C).
- **MONK‑2 doesn't need three layers.** Step 34 proved that `[8,4]` can't compute it. `[8,8]` can: 16 of its 47 fits are right on all 432 rows after pruning.

**5. Fitting faster is not fitting better (part H).** Every move from Steps 39–42 in whole runs of 8 s, MONK‑2's rule, 40 fresh training sets:

```
                         [8,4,4]                               [16,8,8]
              fits    unseen %     minus plain       fits    unseen %     minus plain
plain         3/40   88.2 ± 1.0                     34/40   93.8 ± 0.8
multi-start   1/40   85.6 ± 1.3    -2.6 ± 1.5       23/40   90.1 ± 1.1    -3.7 ± 1.1
swaps         5/40   89.5 ± 0.9    +1.2 ± 1.2       30/40   92.1 ± 0.8    -1.7 ± 1.1
pairs         3/40   89.8 ± 1.0    +1.6 ± 1.5       27/40   92.6 ± 0.8    -1.2 ± 1.0
weighted (w)  9/40   89.1 ± 1.1    +0.9 ± 1.2       39/40   90.3 ± 1.2    -3.5 ± 1.2
row masks     7/40   87.4 ± 1.3    -0.8 ± 1.4       40/40   90.0 ± 0.9    -3.8 ± 1.2
linked        9/40   90.9 ± 1.0    +2.7 ± 1.4       40/40   86.3 ± 1.1    -7.5 ± 1.1
```

- **No move clearly helps** by the rule (more fits over both shapes at p < 0.01, and no clear loss on unseen rows).
- **Linked rewrites fit every set in `[16,8,8]`, in a median of 1.1 s against 3.6 s, and get 7.5 points fewer unseen rows right.** `w` and the row masks do the same to a lesser degree. This isn't because they fit harder sets: where both versions fit the same set, linked is still 7.4 ± 1.2 points behind. In the narrow `[8,4,4]` there is no such loss.
- **Steps 40 and 41 were right to leave pairs and swaps off.** Their reason holds only in part: both moves were judged on end states, where little is left to find. Mid‑run, pairs improve 45% of MONK‑2's stuck states and swaps 86–88% of those on the teacher and two‑layer tasks. But in whole runs neither helps. Swaps, for 30 s on 32 teacher tasks: −0.4 ± 0.8 points.
- **On one training set it looked otherwise.** On the official split, with equal steps, pairs raised the fits in `[16,8,8]` from 27 to 40 of 40 and met their rule. That is one training set, and equal steps hide what a pair search costs.

**6. The new ideas, measured (part E)**

*Row masks instead of `w`.* Where few rows should be 1 and many should be 0, the many are ANDed with random row masks that each keep about half of them. One mask is dropped per stage, and every score is a plain count of rows.

- **In networks they do `w`'s job:** 88 exact fits against 93 of 256 runs on ten tasks (p = 0.71), at 0.7 ± 0.3 points less on test rows.
- **For rule lists they are a little weaker:** within 1.8 points of `w` on 8 of 9 tasks, but 2.5 points behind on the two‑layer one. My rule allowed 2.
- **With linked rewrites added** it is 62 fits against 74 of 160 (p = 0.21), and the look back had 29 against 38 of 80. A small loss is likely there.

*Kicks that remove a literal half the time.* Normal kicks add one in 80–96% of their flips (part G), so networks fill up. Exact fits, and the change in test points, 8 s a run, 16 seeds on the two‑layer tasks and 8 on the others (`4x6x2` is an OR of 4 neurons, each an AND of 6 complemented neurons with 2 literals each):

```
                            plain search             with w                  with row masks
two-layer 4x6x2          1 → 7   +11.6 ± 2.3     5 → 8   +4.8 ± 2.1      2 → 7   +6.7 ± 1.7
two-layer 3x4x2         13 → 16   +0.5 ± 0.3    15 → 15   0.0 ± 0.1     14 → 16  +0.1 ± 0.1
two-layer 4x8x2          0 → 2   +13.4 ± 2.7     0 → 1   +9.0 ± 2.2      0 → 0   +6.2 ± 1.4
two-layer 2x6x3         11 → 16   +3.3 ± 1.4    15 → 15  -0.7 ± 1.0     16 → 16   0.0 ± 0.0
two-layer 6x6x2          0 → 0    +0.6 ± 0.2     0 → 0   +0.2 ± 0.2      0 → 0   +0.2 ± 0.2
4x6x2, 128 inputs        0 → 1    +5.7 ± 1.9     0 → 1   +2.1 ± 0.9      0 → 0   +3.0 ± 1.5
teacher 64 [16,8]        1 → 1    +0.8 ± 1.6     6 → 4   -0.4 ± 0.3      7 → 2   -0.6 ± 0.3
teacher 256 [32,16]      2 → 2    -1.4 ± 4.2     4 → 4   +4.5 ± 1.9      4 → 4   +5.2 ± 2.4
complement 128 [32,16]   0 → 0    +3.3 ± 1.5     0 → 0   +7.4 ± 3.1      0 → 0   +3.9 ± 1.5
37-mux, 8,000 rows       1 → 0   -13.6 ± 0.9     0 → 0  -13.1 ± 0.8      0 → 0  -14.2 ± 1.0
```

- **They raise accuracy on two‑layer tasks,** by 5.9 ± 0.9 points with the plain search and 2.6 ± 0.6 with `w`. Exact fits on the five new two‑layer shapes don't rise clearly (30 → 32 of 80 with `w`), and that was my rule, so by it this isn't confirmed.
- **They can't be a default:** 37‑mux loses 13–14 points.
- **On MONK‑2 they cost nothing.** In `[16,8,8]` 40 of 60 runs fit against 44, with 92.1% of the unseen rows against 90.5%, in networks of 80 weights instead of 140.
- **It is the disturbing removals that help.** Taking out only literals that change no training row leaves 9 fits of 60 on MONK‑2.
- **Together with row masks,** on 40 new two‑layer tasks with four starts of 8 s each: 89 of 160 runs fit, against 48 with `w` and normal kicks (p < 0.0001). They solve 39 of the 40 tasks against 32, and 67 of the 89 fits are right on all 5,000 test rows, against 9 of 48.

*Keeping the smallest of several exact fits.*

- **On MONK‑2 it gains 2.2 ± 0.5 points:** over 40 random training sets with ten starts each, the average exact fit gets 94.5% of the unseen rows, the smallest one 96.8% and the best one 99.0%.
- **With linked rewrites on two‑layer tasks it gains 0.4 ± 0.1.** On 11‑mux, the 64‑input teacher and the two‑layer tasks without linking, exact fits are already right on nearly every new row, so there is nothing to gain.

**7. Noisy labels (parts C and H)**

- **Rewrites learn wrong labels, given time.** On noisy MONK‑3 they learn 3.8–4.9 of the 6 wrong training labels in 4,000 steps and get 93.6–95.9% on the official test, below Step 25's 96.9%. The networks are at their best after 10–160 steps (97.5–98.0% of unseen rows on 24 fresh sets) and lose 3–4 points by step 4,000.
- **Cross‑validation can't reliably say when to stop.** Choosing the number of steps along with the shape gains 2.6 ± 0.7 points on noisy MONK‑3 and loses 3.1 ± 1.3 on noisy MONK‑2, whose networks still improve at step 4,000.
- **Pruning makes it worse,** by 1.2–2.7 points in all four cases.
- **Accepting only rewrites that remove at least 2 errors** gains 1.6 ± 0.5 and 1.3 ± 0.7 points on noisy MONK‑3, and MONK‑2 keeps 2 of 3 and 24 of 27 fits. That misses my rule narrowly.
- **On larger tasks plain rewrites resist noise and `w` doesn't.** With 5% of the labels flipped, plain rewrites learn 2–11% of the flipped rows and `w` 37–44%. In one layer that costs `w` 1.2–1.3 points on 20‑mux and the 64‑input teacher. In `[32,16]`, where plain rewrites are too slow to finish, `w` still ends 3.0 ± 1.4 ahead.

**8. Where the look back was wrong**

- **"Weighted fits are less exact than plain ones."** Where both fit the same task and seed (54 pairs), weighted runs get 99.96% and plain ones 99.94%. The look back had compared different tasks. It is linked rewrites whose fits are less exact: 98.8% on the 40 new two‑layer tasks, 5 of 74 without a single error.
- **"Half removals hurt MONK‑2."** They don't (section 6), and the reason I guessed for it, that they hit literals the network needs, is wrong too.
- **"Judging moves on end states cost us useful moves."** The moves do find more mid‑run, but they don't improve whole runs (section 5).
- **"Multi‑start, pairs and swaps all treat one imbalance,"** that of few rows to switch on and many to keep off. That fits the teacher and two‑layer tasks, where the weighted climb succeeds in 137 of the 138 stuck states in which one of them does. On MONK‑2 one of them still succeeds in 96 of the 259 states where the weighted climb fails.
- **"Depth generalizes better because upper layers reuse parts."** My test can't tell. Networks without reuse fit in only 2 of 160 runs, so there is nothing to compare at equal fit.
- **"Nothing in the search resists noise."** True on MONK‑3, not on larger tasks (section 7).
- **Step 2 was not wrong about XOR.** Its terms couldn't read complements yet, so the failure was real. Only its reason was wrong, and so were Step 6 and the closing table.
- **One layer doesn't learn longer parities,** though my rule for the XOR claim expected it to. With the 2ⁿ⁻¹ neurons it needs, it learns 2 and 3 bits in 20 of 20 seeds, 4 bits in 6 of 20, and 5 or 6 bits never within 20,000 steps. With twice as many neurons, which I added after the first run, it learns 4 bits in all 20 seeds and 5 bits in 5. Weights set by hand compute parity exactly up to 8 bits, so what fails is the search, not the layer.
- **Smaller numbers:** a `[32,16]` teacher has 12–16 rules, not 13–16. With 256 inputs 30% of the kicks change no row, not 23%. On noisy MONK‑3 `[16,8,8]` gets 95.0%, not 93.5%.

**What this doesn't show**

- **Nothing about other real data.** The MONK's problems share one domain of 432 rows, and the random training sets drawn from it overlap. The errors above are over those sets, so they understate how much a result could change on a different problem.
- **Little about two‑layer tasks in general.** All of them here are one family: an OR of ANDs of complemented ANDs.
- **Nothing that is independent of speed.** Parts B, E, F, H and J compare runs at equal time on this machine. A faster pair search, for example, could do better.
- **Little about combinations.** Row masks with half removals were tried together, and row masks with linked rewrites. Training either way up was tried only with the plain and the weighted search.

**Conclusion.** Since Step 36 most tasks measured how fast the search finds a list of rules, in networks with a layer those tasks don't need. Two kinds of task here do gain from a second layer. On the MONK‑2 family the search already fits most training sets, and accuracy on new rows goes with how small the network is. On the larger two‑layer tasks, finding an exact fit is still the hard part. No setting won everywhere: faster moves fit MONK‑2 sooner and generalize worse, half removals help two‑layer tasks and hurt 37‑mux, and the better way up differs by task.

---

## How This Compares to Standard (Real‑Valued) Backprop

**Why real backprop is a single, cheap pass.** Differentiation is linear: the multivariate chain rule says a total derivative is a *sum* of path contributions. That linearity is what lets standard backprop cache one local Jacobian per layer during the forward pass, then compose them backward with a single matrix multiply per layer — never touching the raw data again. Cost stays proportional to network size, `O(depth × width²)`, same order as the forward pass.

**Why this Boolean version can't do the same trick everywhere.** The Boolean derivative `∂f/∂v = f(v=0) XOR f(v=1)` is a finite difference over a discrete domain, not a linearization, and it does not have an equivalent sum rule. Concretely: if a signal `x` fans out to two neurons `h1` and `h2` that later get XORed together downstream, flipping `x` can leave the final output completely unchanged even though each path, considered alone, looks sensitive. Naively OR‑combining independent path sensitivities gets this wrong. This is exactly the **reconvergent fanout** problem from digital circuit testing — the same reason path‑tracing test‑generation algorithms (e.g. PODEM, the D‑algorithm) can't treat fan‑out paths independently, and no coincidence that the term "Boolean difference" for this exact derivative operator originates in that literature (Sellers, Hsiao & Bearnson, 1968).

Within a single AND‑layer, where each weight belongs to exactly one neuron, no such fan‑out ambiguity exists, so the local chain rule (`sens_out[j] AND local_derivative`) is exact — verified against brute force across networks up to 3 hidden layers deep, 0 mismatches out of 60,000+ checks. But once a neuron's *output* fans out to multiple neurons in the next layer, the shortcut breaks, so `_sens_through_augmentation` deliberately falls back to direct resimulation (flip the neuron, re‑run the forward pass through everything downstream) rather than trying to compose cached sensitivities. Exact, but not free.

**Scaling comparison:**

| | Standard backprop | This implementation |
|---|---|---|
| Cost per backward pass | `O(depth × width²)` | `O(depth² × width³)` with re‑simulation (derived here; measured in Step 12). Since Step 27: the one‑pass sweep plus local work at reconvergent fan‑out, 1.1–2.9× the cost of one pass in the sizes measured |
| Why | Cached local Jacobian, composed once per layer | Each earlier layer needs a growing resimulation through everything downstream |
| vs. naive brute force (`O(depth² × width⁴)`, evaluate every weight by two full forward passes) | n/a | Still a real win — saves roughly a factor of `width` |

Three more scaling dimensions worth separating out:
- **Parameter count** scales well — `O(depth × width²)`, linear in the number of inputs `n` (the whole point of the Step 4 redesign away from enumerated SOP terms).
- **Training‑loop cost per step** got *more* expensive per candidate after the Step 10 fix, since scoring now runs `compute_loss` over the full dataset for every candidate weight rather than trusting a vote count — in practice a net win in wall‑clock time (far fewer wasted steps), but cost now also scales with dataset size, not just network size.
- **Constant factors** dominate in practice right now — everything is plain Python loops over lists/tuples, no vectorization. The current demo scale (`n ≤ 5`, widths `≤ 8`, depth `≤ 3`) is comfortably fast; an order of magnitude past that, Python‑loop overhead bites before the algorithmic complexity does.

---

## Current State of the Code

### Files

| File | Description |
|------|-------------|
| `bool_net.py` | Full multi‑layer Boolean neural network with backpropagation |
| `tests/test_bool_net.py` | Fast regression tests (~6s): backward exactness vs brute force, convergence, reproducibility, regularization. Run `python3 -m unittest discover -s tests -v` |
| `test.py` | Slower experiment harness that produces the README's numbers (section 5 uses all CPU cores) |
| `circuits.py` | Generalized networks (Steps 30–32): masked OR layers, raw-input skips, reads of earlier layers, stage chains with neck skips or wide necks; exact stem-analysis backward for AND/OR gates on any layered DAG, settling traces on sets at cut layers; per-neuron sparse literal lists kept up to date on every weight write (Step 37); exact sensitivity to flipping several neurons of a layer together (Step 40) |
| `tests/test_circuits.py` | Circuit backward vs brute force (incl. neck skips and wide necks), all-AND Circuit = BooleanNetwork, the De Morgan OR/AND equivalence, stage-chain trace bounds, post-dominators and cut validation |
| `monk2_handbuilt.py` | Step 33: a hand-built 2-stage wide-neck chain that computes MONK-2 exactly, and a helper to perturb it |
| `tests/test_monk2_handbuilt.py` | The MONK-2 rule, the hand-built net's exactness, contradiction-freedom and exact backward |
| `sat_repr.py` | Step 34: SAT encoding of "can this shape compute this function exactly?", with an exact 6-bit reduction for MONK-2 and per-solve time limits (needs python-sat, installed in `.venv`) |
| `tests/test_sat_repr.py` | SAT encoder vs exhaustive search, symmetry breaking and counterexample refinement change no verdict, MONK-2 flat-DNF control (skipped without python-sat) |
| `search.py` | Steps 35–36: exact single-flip deltas from one backward pass, a plateau/local-optimum diagnosis, tabu search, integer-acceptance annealing and neuron mask rewrites (Boolean target propagation); `brute_sensitivities` for checking the backward pass; bound-pruned rewrite steps and optional NumPy literal scoring (Step 37); lazy kicks and row-restricted / batched climbs as options (Step 38); multi-start climbs and a progress trace as options (Step 39); rewrites of two same-layer neurons together as an option (Step 40); literal swaps in the greedy climb as an option (Step 41); linked rewrites of an idle neuron and one that reads it, and the weighted climb, as options (Step 42; both use the scoring weight `w`, which is provisional) |
| `tests/test_search.py` | Exactness of flip deltas and rewrite predictions, Boolean and contradiction-free results, reproducibility, diagnosis side-effect free; multi-start rewrites exact and never worse, progress trace (Step 39) |
| `tests/test_joint.py` | Step 40: joint flip sensitivities vs brute force, exact pair-rewrite predictions, the XOR case, pair pruning changes no result, runs with pairs off identical to commit `048c20e` |
| `tests/test_swaps.py` | Step 41: swap climbs vs brute force (exact scores, no single add, removal or swap left that gains, no literal with its complement), NumPy and Python paths and row-restricted climbs agree, exact predictions in whole runs, runs with swaps off identical to commit `88ebc4a`, the experiment's rules |
| `tests/test_linked.py` | Step 42: the weighted climb's score vs a direct count, no literal with its complement, the toy case only a linked pair solves, exact predictions for each kind on random 2- and 3-layer nets, idle neurons never matter, NumPy and Python paths agree, runs with it off identical to commit `8ed535c`, the new tasks and the rule list |
| `tasks.py` | Step 36: larger synthetic tasks — multiplexers (6–37 inputs) and random teacher networks — and sparse random AND/OR nets for timing the backward pass; Step 42: teachers that read complements, and a two-layer task that is short as a network but long as a rule list |
| `tests/test_speed.py` | Steps 37–38: sparse weight lists follow every kind of write (flips, rows, slices, reassignment, `set_state`, pickling); forward and reader lists equal the dense scans; the bound-pruned rewrite step equals the exhaustive one; NumPy and Python mask scoring give the same runs; lazy kicks flip n distinct safe weights from the same distribution as the shuffle; row-restricted and batched climbs give the same runs |
| `tests/test_tasks.py` | Multiplexer labels and splits, teacher labels and balance, sparse-net fan-in, `neuron_sensitivities` vs brute force, time caps keep the best state |
| `datasets.py` | Loader for the MONK's problems (official splits, one‑hot encoded to 17 bits) |
| `baselines.py` | Reference learners: majority label, Hamming nearest neighbour, ID3‑style decision tree, and a list of AND rules (Step 42; uses the provisional scoring weight `w`) |
| `data/monks/` | MONK's problems as downloaded from the UCI ML Repository (CC BY 4.0) |
| `recheck.py` | Step 43: tests earlier conclusions again on fresh data, each against a rule fixed before its run; row masks, kicks that remove literals and the other search variants measured there live in this file, not in the library |
| `results/step43/` | Step 43's raw results, one JSON row per run; `python3 recheck.py --show B` prints part B's tables from them |
| `tests/test_recheck.py` | Step 43: the search variants never leak into the library, row masks score by true counts, kicks that remove literals keep every neuron free of contradictions, flattened rule lists and pruning are exact, the statistics |
| `tests/test_datasets_baselines.py` | Loader checked against the documented target concepts; baseline sanity tests |
| `boolean_learner.py` / `.html` | Earlier single‑layer version |

### Architecture

```
BooleanLayer
  W: list[list[int]]   shape (input_width × output_width)
  forward(x)           → AND-neuron evaluation
  flip(i, j)           → single weight update
  _required_met(...)   → helper for local derivatives
  weight_derivative_local(i,j,x) → ∂neuron_j/∂W[i][j]
  input_derivative_local(i,j,x)  → ∂neuron_j/∂x_in[i]

BooleanNetwork
  layers: list[BooleanLayer]
  out_w:  list[int]           output gate weights
  forward(x)                  → full forward pass
  forward_with_cache(x)       → output + intermediate values
  backward(x)                 → dict {weight_id: derivative} for all weights (one row)
  forward_packed(pd)          → output bitmask over every row of a PackedData at once
  backward_packed(pd, rows)   → dict {weight_id: row-mask of derivative=1} (all rows at once);
                                exact, by the one-pass sweep + stem analysis (Step 27)
  backward_packed_resim(pd, rows) → same result by re-simulation (the reference, Steps 9-14)
  BooleanNetwork(..., tree=True) → no hidden fan-out (Step 28); allowed[k][j], weight_allowed(wid)
  post_dominator(s, p)        → (distance, region) to hidden neuron p's immediate post-dominator (Step 29)
  backward_packed_onepass(pd, rows, combine, trace)
                              → same format, by the one-pass Boolean chain rule (Step 26):
                                linear in depth, exact only where no flip fans out to ≥2 neurons
  hidden_sensitivity_exact(pd) → exact per-signal sensitivity of every hidden layer (re-simulation)
  _output_sensitivity(h_last) → which last‑layer neurons affect the output
  _backward_layer(...)        → backprop through one AND‑layer
  _sens_through_augmentation(…) → backprop through complement augmentation

complexity()                → number of active weights (what λ penalizes)
get_state() / set_state(s)  → weight snapshot / restore

PackedData(data)               → dataset as per-input bitmasks (bit r = row r); built once per train()
compute_loss(net, data)        → popcount(output_mask XOR label_mask); accepts dict or PackedData
compute_objective(net, data, lam) → errors + lam × active weights
_score_single_flip(net, data, wid, lam) → true objective delta from a single candidate flip
_score_pair_flip(net, data, a, b, lam)  → true objective delta from a candidate pair flip
prune(net, data, lam)          → greedily remove weights that don't pay for themselves
Objective(data, lam, mu)       → callable net → errors + λ·weights + μ·influence
total_influence(net, pd)       → average sensitivity Σᵢ Pr[f(x) ≠ f(x⊕eᵢ)] (bit-packed)
polish(net, objective)         → greedy over all safe single flips (used when mu > 0)
train_ensemble(...) / Ensemble → majority vote of independently trained nets
train(net, train_data, ...)    → backprop‑filtered candidates, scored by true loss, with pair/perturbation fallbacks
train_with_restarts(...)       → multiple seeds, keep best
evaluate(...)                   → accuracy report
make_dataset(n, fn, frac, ...) → train/test split
```

### Usage

```python
from bool_net import *

def my_fn(x):
    return x[0] ^ x[1]   # XOR

train_data, test_data = make_dataset(n=2, target_fn=my_fn, observed_fraction=0.75)
net = BooleanNetwork(n_inputs=2, layer_widths=[4, 4], seed=42)
train(net, train_data, max_steps=500, verbose=True)
evaluate(net, train_data, test_data, verbose=True)

# Networks start sparse by default (density=0.05, Step 20); pass density=None
# for the original dense initialization.

# With Boolean regularization (prefer simpler networks — see Step 13):
net = train_with_restarts(n_inputs=2, layer_widths=[4, 4], train_data=train_data,
                          lam=0.1, verbose=False, seed=0)
```

---

## Known Problems (Updated)

### 1. Dead and contradictory neurons ✅ Fixed

Random initialization no longer creates unsatisfiable neurons. Every neuron is guaranteed to have at least one satisfiable input pattern.

### 2. Greedy search gets stuck ✅ Fixed

Pair‑flip search and random perturbations provide escape routes from local minima, combined with random restarts. These were implemented correctly from the start, but a separate bug in the single‑flip selection rule (see Step 10) could mask the "stuck" state with an infinite oscillation, so the escape routes never got invoked when it mattered most. Fixed in Step 10 by scoring single flips the same way pair flips already were: by true effect on total loss, not by an error‑row vote count.

**Update (Steps 35–36):** `train()` still stops early on harder tasks, mostly on plateaus rather than in true local optima. Neuron mask rewrites (`search.py`) get past most of them: 39/120 exact MONK‑2 fits against 0/120, and 38/65 exact fits on the larger tasks of Step 36 against 13/65.

### 3. XOR / parity failure ✅ Fixed, verified

The network learns XOR (n=2) and parity (n=3) in two‑layer configurations. This is backed by actual numbers, not just an architecture argument: 30/30 random seeds converge to zero training loss on the documented benchmark settings, `train_with_restarts`, full truth table (see Step 12; supersedes Step 10's 20/20 at a smaller sample size). Before the Step 10 fix, this same claim was checked and found to only hold 2/10 times for parity — worth remembering as a reminder to verify "should work" claims empirically, not just architecturally. *(Step 43: one AND layer learns both as well, in 20 of 20 seeds each.)*

Parity(n=4) with the small `[4,4]` architecture was an open question (is it representationally too small, or just under‑searched?) — resolved in Step 12: `[4,4]` is representationally sufficient. It has a lower per‑restart success rate than wider configs, but raising `train_with_restarts`' `n_restarts` from 10 to 20 was enough to reach 15/15 seeds converging.

### 4. Single output only 🔧 Planned

The current network predicts a single Boolean value. Multi‑class / multi‑label output requires extending the output layer to a vector of OR gates. (Still untouched as of Step 36.)

### 5. No regularization ✅ Implemented (Step 13)

`lam` penalizes active weights. At λ=0.1 networks are 2.5–8× smaller with no loss of training accuracy, and test accuracy goes up on every benchmarked function. Generalization on threshold functions like majority is still weak (≈60%), because "fewest weights" isn't the right inductive bias for them.

---

## Future Plans and Ideas

Roughly in priority order — highest expected value for lowest conceptual risk first.

### 1. Bit‑pack the dataset dimension ✅ Done (Step 14)

The one idea here that's specific to Boolean networks in a way real backprop can't exploit: represent each neuron's output *across the entire training set* as a single integer bitmask (or a NumPy bit array), and turn `forward()` for a whole layer into a handful of bitwise AND/OR/XOR operations over those masks instead of a Python loop over rows. This doesn't fix the `O(depth²)` resimulation cost from the comparison section above, but it collapses the dataset‑size dimension out of the complexity almost entirely — probably the biggest win for the least risk, and a natural fit for the "Scaling with NumPy" idea already below, made concrete.

### 2. Cone‑of‑influence pruning ⏹ Superseded (Steps 26–27, 36)

*Superseded:* the backward pass no longer re‑simulates; Steps 26–27 replaced re‑simulation with the one‑pass exact backward pass, and Step 36 shows its remaining cost is the dense weight scans (see item 8), not wasted downstream work. Original note: `_sens_through_augmentation` currently resimulates through *every* downstream neuron regardless of whether it actually depends on the flipped signal. Many won't — their AND‑mask never touches that wire or its complement. Skipping neurons outside the cone of influence shrinks the constant factor without changing the algorithm's structure.

### 3. Boolean regularization ✅ Done (Step 13), follow‑ups remain

The basic penalty works (see Step 13). Tried and rejected in Step 15: total‑influence smoothness (it collapses to "predict the common label"), live‑weight counting (no effect: `prune()` already removes dead weights), and majority‑vote ensembles (no gain). Open follow‑ups:
- **Better pruning:** try pair or swap moves in `prune()` (remove two, add one), not only single removals.
- **Choose λ by validation** instead of fixing it by hand.
- **Better inductive biases** for threshold‑like functions, where fewest‑weights alone doesn't help.

### 4. Multiple outputs

Extend the final layer from a single OR gate to a vector of OR gates — one per output class, for multi‑label Boolean classification.

### 5. Simultaneous weight updates (batch flips) 🔶 Partly done (Step 35)

*Partly done:* a neuron mask rewrite (Step 35) changes any number of one neuron's weights at once, scored by their exact combined effect, which is the caution below. Step 40 tried changing two neurons of one layer in one step, scored the same way. On 16 stuck states it found no two‑neuron improvement at an affordable cost, and one when it tried every pair, so it is off by default. Step 41 let one neuron's greedy climb swap literals; it was cheap (1.4 plain steps) but improved only 6 of 16 fresh stuck states, so it is off by default too. Step 42 rewrites an idle neuron together with one that reads it. That wins clearly on tasks a plain rule list also solves, and not on a two‑layer task it can't, so it is an option, off by default. Still open: freeing neurons when none is idle, and larger groups. *(Step 43: pairs and swaps were also run in whole training runs, and neither helps.)* Original note: Aggregate over several error rows and flip more than one beneficial weight per step. One caution carried over directly from Step 10: if several weights are flipped together, they need to be scored by their *combined* effect on true loss, not by summing individual single‑flip scores — two individually‑good flips aren't guaranteed to still be good together, for exactly the reason Step 10 exists.

### 6. Stochastic minibatch training

Use random subsets of error rows to compute derivative counts, improving scalability to larger datasets. Pairs naturally with idea #1 (bit‑packing) if the minibatch itself is represented as a bitmask.

*Now relevant (Step 36):* a rewrite step's cost grows about linearly with rows past ~2,000 (5 → 31 ms from 2,000 to 32,000 rows), almost all of it in the mask search, and 37‑mux fits 8,000 rows but not 32,000 within 240 s. *(Step 43: that was `[64,32]`. One layer of 64 fits the 32,000 rows in 7 of 8 runs of 60 s.)* Scoring candidate literals on a sample of rows is the natural form here.

### 7. A genuinely O(depth) exact backward pass ✅ Mostly done (Steps 26–27)

`backward_packed()` is now the one‑pass chain rule plus exact stem analysis. Its cost is the one‑pass sweep plus local work at reconvergent fan‑out, 1.1–2.9× the one‑pass rule's cost in the sizes measured, and 11× faster than re‑simulation at width 32, depth 8. What stays open is a worst‑case bound. A stem's trace never runs past its immediate post‑dominator, but in trained networks that is usually the output OR (Step 29). In practice traces are short: 78–86% of first‑layer stems settle within two layers. Step 32 gives a bound of `k + 1` layers for stage chains with narrow necks. Step 36 adds that in practice tracing is not the cost: on networks up to 4,116 neurons with fan‑out up to 84, traces run 1.3–5.1 layers and take about 2% of the backward pass. A worst‑case bound for general networks is still open.

### 8. Sparse weight storage ✅ Done (Step 37)

*Done:* each `Circuit` layer keeps its neurons' set literals up to date on every write, and the forward pass and backward bookkeeping read those. The forward pass is 2–78× faster and the sensitivity pass up to 18×, with identical results. The full weight‑derivative pass stays mostly dense: it must score every unset weight too. Original note:

Each layer stores a dense input × output weight list, and the forward pass and backward bookkeeping scan every slot. From width 128 up those scans are 70–96% of the backward pass, while trained and random sparse networks set only a few weights per neuron. Keeping each neuron's set literals, updated on every flip and rewrite, would make these passes proportional to the set weights. This is the main backward‑pass cost left.

### 9. Faster mask search 🔶 Partly done (Step 37)

*Partly done:* bound pruning skips neurons that can't win, and NumPy scores all candidate literals at once. The mask search is 1.7–3.2× faster, but it is still 23–85% of a step. Tried in Step 38 and not faster in Python: climbs on each neuron's decided rows only (0.3–1.0×), and batching a layer's climbs (1.0–1.2×). Lazy kicks (Step 38, now the default) removed the kick cost with no measurable accuracy change. The sparser init for many inputs makes no reliable difference at 128–256 inputs (Step 39); it only matters around 512, where the default start can stay dead. Still open: caching across steps. Original note:

The greedy mask search is 52–92% of a rewrite step. Ways to cut it: only score literals that disagree with some target row, keep popcounts between steps for neurons whose inputs didn't change, or score on a sample of rows (item 6). A sparser default init for many inputs (about 3 literals per neuron, density `3/n`) also keeps networks over 512 inputs from starting dead.

### Also still on the list

- **Theoretical analysis:** relate training dynamics to PAC learning bounds and Boolean circuit complexity; compare empirically with published Boolean‑variation backprop (XNOR‑gate neurons).
- **SAT solver fallback ⛔ Dropped (after Step 35):** when the learner gets stuck on a genuinely hard function, finding a zero‑loss weight configuration is equivalent to a SAT problem — a SAT solver could serve as a last‑resort fallback. Dropped for two reasons. It would hand the hard part to an outside solver instead of the Boolean derivatives, which defeats the purpose of Boolean backprop. And it may not scale: each call is NP‑hard in the worst case, with unpredictable run time, and the number of calls grows with the network. Step 34 still uses SAT, but only to check which shapes *can* represent a function, never to train. Neuron mask rewrites (Steps 35–36) took over the role this fallback was meant to fill.

---

### Speculative: connections to existing fields

This project independently reconstructed ideas from several established fields. Exploring these connections could be fruitful:

- **Reconvergent fanout / VLSI circuit testing (ATPG):** The exact problem behind why this project's backward pass can't cheaply compose sensitivities across layer boundaries (see "How This Compares to Standard Backprop" above) is the classical reconvergent‑fanout problem from digital circuit test‑pattern generation — the same reason algorithms like PODEM and the D‑algorithm can't treat fan‑out paths independently. The term "Boolean difference" for `f(v=0) XOR f(v=1)` itself originates in that literature (Sellers, Hsiao & Bearnson, 1968), which we arrived at independently before recognizing the connection. Circuit‑sensitivity and path‑sensitization techniques from that field are a plausible source of ideas for a smarter (possibly sub‑`O(depth²)`) backward pass.

- **Binary Neural Networks (BNNs):** Real research area (XNOR-Net, BinaryConnect) that trains neural networks with binary weights using real-valued gradients as a proxy. Our approach is fully Boolean throughout — no real-valued gradient proxy.

- **Boolean circuit complexity:** The theoretical study of how many gates are needed to compute functions. Our layer width `L` directly maps to circuit width. Known results (e.g., XOR requiring depth 2) directly predict our network's failures and successes.

- **Quine-McCluskey algorithm:** A classical method for minimizing Boolean expressions (finding the simplest SOP representation). This is the "ideal" version of what our learner is trying to do — exploring the connection could yield a smarter search strategy. (Step 35's mask rewrites are a step in this direction: each picks a neuron's term by a greedy cover of the rows it should fire on, much like the covering stage of Quine–McCluskey.)

- **Satisfiability (SAT) solvers:** When the learner gets stuck, the problem of finding a weight configuration that achieves zero training loss is equivalent to a SAT problem. A SAT solver could be used as a fallback when greedy search fails. (Used in Step 34 only to test whether shapes can represent a function; as a training fallback it was dropped, see "Also still on the list".)

- **Probably Approximately Correct (PAC) learning:** A formal framework for analyzing how many training examples are needed to learn a Boolean function with high probability. The theoretical guarantees of PAC learning would directly tell us how much data we need for our learner to generalize.

---

## The Core Insight, Restated

Every concept from neural network training has a clean Boolean analog. The table below summarizes the complete correspondence:

```
Neural Network                      Boolean Network (this project)
────────────────────────────────────────────────────────────────────────────
Architecture
  Real weight w ∈ ℝ                 Binary weight w ∈ {0, 1}
  Weighted sum + activation         AND of selected inputs
  Negative weights                  Complement inputs [x, ¬x]
  Dense layer n → L                 AND-layer: matrix W of shape (n × L)
  Layer width L                     Same — hyperparameter controlling capacity
  Stack layers for depth            Same — stack AND-layers

Training
  Forward pass                      Same — evaluate f on training rows
  Loss (MSE, cross-entropy)         Hamming distance (# of wrong rows)
  Backpropagation                   Boolean chain rule (AND of sensitivities)
  Gradient ∂L/∂w                    Boolean derivative ∂f/∂w ∈ {0, 1}
  Gradient = 0 → weight irrelevant  Derivative = 0 → weight irrelevant here
  SGD: w -= lr × gradient           Flip: w ^= 1 (no learning rate)
  Mini-batch                        Subset of error rows (aggregate counts)
  Momentum / Adam                   Pair‑flip search, random perturbations

Failure modes
  Dying ReLU                        Dead neuron (x ∧ ¬x) — fixed by init
  Local minimum / saddle point      Escaped via pair flips & restarts
  XOR fails on 1 layer              Doesn't fail: complements make it 2 ANDs (Step 43)
  Overfitting                       Same — λ × active weights penalty

Generalization
  Train/test split                  Partial truth table observation
  Regularization (L1/L2)            Sparsity penalty on active weights
  Early stopping                    Stop when test loss stops improving
```

The differences are in the *mechanics*, not the *concepts*. A Boolean network is a neural network with the real number line collapsed to two points — and now it even has its own native backpropagation.