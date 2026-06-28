# ATLAS techniques, dependency-free edition

This is the lab-manual version of `THE_ATLAS_TEXTBOOK.md`.

It teaches the techniques with tiny networks you can build locally. It does not
require downloaded model weights, public benchmark artifacts, transformer
libraries, datasets, notebooks, GPUs, or internet access.

Requirements:

- Python 3
- Standard library only
- A terminal

What this version removes:

- The trained second-argmax RNN weights.
- GPT-2 / transformer reproductions.
- Public benchmark dependencies.
- Any result that can only be checked by loading a model not included here.

What this version keeps:

- ReLU switches as exact gates.
- Region-local affine maps.
- Cones in no-bias networks.
- Exact region integration in 2D.
- Accuracy as angular measure.
- Reading a hand-built circuit from weights.
- Predicting a weight edit before applying it.
- The signed-fan idea on a toy residual model.
- The LayerNorm-shadow idea on a toy normalized readout.

The discipline is the same as the main document: do not trust a claim because it
sounds right. Run the code and look at the raw numbers.

---

## 1. Freeze the switches

### Idea

A ReLU is a switch. If its input is positive, it passes the value through. If its
input is negative, it outputs zero.

For a fixed input, every ReLU is either on or off. Freeze that on/off pattern and
the network has no bend left in it. It is just a linear formula:

```text
y = W2 * D * W1 * x
```

`D` is a diagonal matrix of zeros and ones. In code we do not need to build the
matrix. We can multiply each hidden activation by its gate.

### Reproduce it

```python
from random import Random

rng = Random(1)

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def matvec(W, x):
    return [dot(row, x) for row in W]

def relu(v):
    return [max(0.0, z) for z in v]

def forward(W1, W2, x):
    return matvec(W2, relu(matvec(W1, x)))[0]

def frozen_forward(W1, W2, x, gates):
    h = matvec(W1, x)
    gated = [g * z for g, z in zip(gates, h)]
    return matvec(W2, gated)[0]

W1 = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(4)]
W2 = [[rng.gauss(0, 1) for _ in range(4)]]
x = [rng.gauss(0, 1) for _ in range(3)]

h = matvec(W1, x)
gates = [1.0 if z > 0 else 0.0 for z in h]

y_real = forward(W1, W2, x)
y_frozen = frozen_forward(W1, W2, x, gates)

print("gates:", gates)
print("real:", y_real)
print("frozen:", y_frozen)
print("absolute error:", abs(y_real - y_frozen))
```

Expected result: the absolute error is zero up to floating-point roundoff.

### Technique

For each region:

1. Run the input through the network.
2. Record which units are on.
3. Replace each ReLU with that fixed zero-or-one gate.
4. The resulting affine or linear map is the network's exact computation inside
   that region.

For no-bias networks, there is no offset term. The map is linear.

---

## 2. Stay inside a region, then cross a boundary

### Idea

The frozen formula keeps working as long as the input does not flip any gate.
When a gate flips, you crossed a boundary and need the new formula.

### Reproduce it

Append this to the previous code:

```python
dx = [0.001 * rng.gauss(0, 1) for _ in range(3)]
x2 = [a + b for a, b in zip(x, dx)]

same_gates = [1.0 if z > 0 else 0.0 for z in matvec(W1, x2)]
print("same region:", same_gates == gates)
print("nudged real:", forward(W1, W2, x2))
print("nudged frozen:", frozen_forward(W1, W2, x2, gates))
print("nudged error:", abs(forward(W1, W2, x2) - frozen_forward(W1, W2, x2, gates)))

# Now deliberately cross the first gate's boundary.
w = W1[0]
h0 = dot(w, x)
ww = dot(w, w)
x_cross = [xi - 1.2 * h0 / ww * wi for xi, wi in zip(x, w)]

old_gate_error = abs(forward(W1, W2, x_cross) - frozen_forward(W1, W2, x_cross, gates))
new_gates = [1.0 if z > 0 else 0.0 for z in matvec(W1, x_cross)]
new_gate_error = abs(forward(W1, W2, x_cross) - frozen_forward(W1, W2, x_cross, new_gates))

print("crossed gates:", new_gates)
print("old frozen error after crossing:", old_gate_error)
print("new frozen error after crossing:", new_gate_error)
```

Expected result:

- The nudged point usually stays in the same region and the old frozen formula
  still works.
- After crossing the boundary, the old frozen formula fails.
- The new frozen formula works again.

### Technique

The region boundary for one hidden unit is:

```text
w_i * x = 0
```

Crossing that hyperplane flips that unit's gate.

---

## 3. No-bias regions are cones

### Idea

If the network has no biases, scaling an input by a positive number does not
change which gates are on:

```text
sign(W * (lambda x)) = sign(lambda W * x) = sign(W * x), for lambda > 0
```

So regions depend on direction, not length. In 2D they are wedges from the
origin. In higher dimensions they are cones.

### Reproduce it

```python
from random import Random

rng = Random(2)

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def matvec(W, x):
    return [dot(row, x) for row in W]

W1 = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(5)]

ok = 0
for _ in range(1000):
    x = [rng.gauss(0, 1), rng.gauss(0, 1)]
    gates_1 = [z > 0 for z in matvec(W1, x)]
    gates_2 = [z > 0 for z in matvec(W1, [2.0 * x[0], 2.0 * x[1]])]
    if gates_1 == gates_2:
        ok += 1

print("same gates after doubling:", ok, "out of 1000")
```

Expected result:

```text
same gates after doubling: 1000 out of 1000
```

### Technique

When there are no biases and inputs are isotropic, you can study directions on a
sphere instead of all of input space. In 2D that sphere is a circle.

---

## 4. Exact 2D cone integration

### Idea

For a 2-input, 2-hidden, 1-output ReLU network, the hidden units create at most
four gate patterns. In 2D, their boundaries are lines through the origin. Those
lines split the circle into arcs.

Inside each arc:

```text
y = A_region * x
```

For a standard 2D Gaussian, the expected value of `x` over an angular interval
`[a, b]` has a closed form:

```text
E[x * 1_{angle in [a,b]}]
  = sqrt(pi / 2) / (2*pi) * [sin(b)-sin(a), -cos(b)+cos(a)]
```

So the exact expected output is:

```text
sum_over_arcs A_region * E[x on that arc]
```

### Reproduce it

```python
from math import atan2, cos, sin, pi, sqrt, asin
from random import Random

rng = Random(3)

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def matvec(W, x):
    return [dot(row, x) for row in W]

def relu(v):
    return [max(0.0, z) for z in v]

def forward(W1, W2, x):
    return dot(W2[0], relu(matvec(W1, x)))

def angle_boundaries(w):
    # Boundary is w*x = 0, a line perpendicular to w.
    base = atan2(w[1], w[0]) + pi / 2
    return [base % (2*pi), (base + pi) % (2*pi)]

def interval_moment(a, b):
    c = sqrt(pi / 2) / (2 * pi)
    return [c * (sin(b) - sin(a)), c * (-cos(b) + cos(a))]

W1 = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(2)]
W2 = [[rng.gauss(0, 1), rng.gauss(0, 1)]]

angles = [0.0, 2*pi]
for w in W1:
    angles += angle_boundaries(w)
angles = sorted(set(round(a, 15) for a in angles))

exact = 0.0
prob_by_gate = {}

for a, b in zip(angles[:-1], angles[1:]):
    mid = (a + b) / 2
    u = [cos(mid), sin(mid)]
    gates = tuple(1 if z > 0 else 0 for z in matvec(W1, u))

    # Region map A = W2 * D * W1.
    A = [0.0, 0.0]
    for gate, out_weight, in_weight in zip(gates, W2[0], W1):
        A[0] += out_weight * gate * in_weight[0]
        A[1] += out_weight * gate * in_weight[1]

    m = interval_moment(a, b)
    exact += dot(A, m)
    prob_by_gate[gates] = prob_by_gate.get(gates, 0.0) + (b - a) / (2*pi)

N = 200000
mc = 0.0
mc2 = 0.0
for _ in range(N):
    x = [rng.gauss(0, 1), rng.gauss(0, 1)]
    y = forward(W1, W2, x)
    mc += y
    mc2 += y * y
mc /= N
var = mc2 / N - mc * mc
se = sqrt(var / N)

rho = dot(W1[0], W1[1]) / sqrt(dot(W1[0], W1[0]) * dot(W1[1], W1[1]))
p_both_formula = 0.25 + asin(rho) / (2*pi)

print("exact mean:", exact)
print("monte carlo mean:", mc)
print("monte carlo standard error:", se)
print("absolute difference:", abs(exact - mc))
print("gate probabilities:", prob_by_gate)
print("P(both on), arcs:", prob_by_gate.get((1, 1), 0.0))
print("P(both on), formula:", p_both_formula)
```

Expected result: the exact mean and Monte Carlo mean differ by about the Monte
Carlo standard error. The both-on probability from arcs matches:

```text
1/4 + asin(rho) / (2*pi)
```

### Technique

This is the smallest complete ATLAS move:

1. Enumerate regions.
2. Read the affine map in each region.
3. Integrate the input distribution over each region.
4. Add the pieces.

Nothing is fitted.

---

## 5. Why global Gaussian summaries can fail

### Idea

A common shortcut is:

1. Measure only the mean and standard deviation of a pre-activation.
2. Pretend the pre-activation is Gaussian.
3. Use the rectified-Gaussian formula:

```text
E[ReLU(h)] = mu * Phi(mu/sigma) + sigma * phi(mu/sigma)
```

That can be wrong because the real distribution may be a mixture of regions.
The missing structure lives between regions.

### Reproduce it

```python
from math import erf, exp, pi, sqrt
from random import Random

rng = Random(4)

def Phi(z):
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))

def phi(z):
    return exp(-0.5 * z * z) / sqrt(2.0 * pi)

def relu_normal_mean(mu, sigma):
    z = mu / sigma
    return mu * Phi(z) + sigma * phi(z)

def stats(xs):
    n = len(xs)
    mu = sum(xs) / n
    var = sum((x - mu) ** 2 for x in xs) / n
    return mu, sqrt(var)

N = 200000

# Same mean and similar standard deviation, different shape.
normal_like = [rng.gauss(0, 1) for _ in range(N)]
two_region = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(N)]

for name, xs in [("normal", normal_like), ("two-region mixture", two_region)]:
    mu, sigma = stats(xs)
    true = sum(max(0.0, x) for x in xs) / N
    predicted = relu_normal_mean(mu, sigma)
    print(name)
    print("  mu, sigma:", mu, sigma)
    print("  true E[ReLU]:", true)
    print("  Gaussian prediction:", predicted)
    print("  error:", predicted - true)
```

Expected result:

- The normal sample is well predicted by the Gaussian formula.
- The two-region mixture has similar mean and standard deviation but a different
  ReLU mean.

### Technique

When the global summary fails, do not keep tuning the global summary. Split by
the regions that the network actually uses.

---

## 6. Read a hand-built comparator

### Idea

Before reading a network whose algorithm you do not know, read one whose
algorithm you do know.

The comparator:

```text
h1 = ReLU(x0 - x1)
h2 = ReLU(x1 - x0)
y  = h1 - h2
```

This computes:

```text
y = x0 - x1
```

The decision `y > 0` is exactly `x0 > x1`.

### Reproduce it

```python
from random import Random

rng = Random(5)

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def relu(v):
    return [max(0.0, z) for z in v]

def matvec(W, x):
    return [dot(row, x) for row in W]

W1 = [[1.0, -1.0], [-1.0, 1.0]]
W2 = [[1.0, -1.0]]

def forward(x):
    return dot(W2[0], relu(matvec(W1, x)))

forms = set()
correct = 0
N = 10000

for _ in range(N):
    x = [rng.gauss(0, 1), rng.gauss(0, 1)]
    gates = [1 if z > 0 else 0 for z in matvec(W1, x)]

    A = [0.0, 0.0]
    for gate, out_weight, in_weight in zip(gates, W2[0], W1):
        A[0] += gate * out_weight * in_weight[0]
        A[1] += gate * out_weight * in_weight[1]
    forms.add(tuple(A))

    if (forward(x) > 0) == (x[0] > x[1]):
        correct += 1

print("accuracy:", correct / N)
print("region formulas:", forms)
```

Expected result:

```text
accuracy: 1.0
region formulas: {(1.0, -1.0)}
```

The two active regions share the same formula. The only boundary is the tie line
`x0 = x1`.

### Technique

A hand-built circuit is a breadboard. If the reader cannot recover a circuit you
wrote by hand, it is not ready for a trained network.

---

## 7. Predict an edit before applying it

### Idea

Inside a fixed region, changing a weight has a predictable effect.

If:

```text
y = sum_j W2[j] * gate_j * (W1[j] * x)
```

and you change `W2[k]` by `delta`, then inside the same region:

```text
new_y = old_y + delta * gate_k * (W1[k] * x)
```

### Reproduce it

Append this to the comparator code:

```python
x = [0.8, -0.3]
old_y = forward(x)
gates = [1 if z > 0 else 0 for z in matvec(W1, x)]

delta = 0.125
k = 0
predicted = old_y + delta * gates[k] * dot(W1[k], x)

W2_edited = [[W2[0][0] + delta, W2[0][1]]]
actual = dot(W2_edited[0], relu(matvec(W1, x)))

print("old y:", old_y)
print("predicted edited y:", predicted)
print("actual edited y:", actual)
print("absolute error:", abs(predicted - actual))
```

Expected result: absolute error is zero up to floating-point roundoff.

### Technique

Reading and editing are the same operation:

1. Read the region-local formula.
2. Derive the effect of a proposed weight change.
3. Predict the new output.
4. Apply the change.
5. Verify the prediction.

---

## 8. Accuracy as angular measure

### Idea

For a no-bias 2D classifier with isotropic Gaussian inputs, accuracy is arc
length on the circle.

If the true boundary and model boundary differ by angle `theta`, then the two
wrong wedges have total angular measure `2 * theta`. The error rate is:

```text
theta / pi
```

and the accuracy is:

```text
1 - theta / pi
```

### Reproduce it

```python
from math import cos, sin, pi, sqrt, acos
from random import Random

rng = Random(6)

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

true_dir = [1.0 / sqrt(2.0), -1.0 / sqrt(2.0)]
theta = pi / 12915.0

# Rotate the true readout direction by theta.
model_dir = [
    cos(theta) * true_dir[0] - sin(theta) * true_dir[1],
    sin(theta) * true_dir[0] + cos(theta) * true_dir[1],
]

exact_accuracy = 1.0 - theta / pi

N = 500000
correct = 0
for _ in range(N):
    x = [rng.gauss(0, 1), rng.gauss(0, 1)]
    if (dot(true_dir, x) > 0) == (dot(model_dir, x) > 0):
        correct += 1

mc_accuracy = correct / N

print("exact accuracy:", exact_accuracy)
print("monte carlo accuracy:", mc_accuracy)
print("absolute difference:", abs(exact_accuracy - mc_accuracy))
print("wrong angular measure:", 2 * theta)
print("illustrative circle closure:", (2 * pi - 2 * theta) + 2 * theta)
```

Expected result: Monte Carlo accuracy is close to the exact angular accuracy,
with ordinary sampling noise.

### Technique

In scale-invariant no-bias tasks, correctness is a property of direction. The
certificate is not a test-set estimate. It is a measure of the correct regions.

This toy closure is deliberately simple: `(2*pi - 2*theta) + 2*theta` always
adds back to the full circle. It illustrates what closure means, but it is not a
hard completeness test. In a real region enumeration, closure has teeth: if a
region is missing, the measured pieces do not add up to the whole sphere.

---

## 9. Signed fan on a toy residual model

### Idea

In a residual model, components write vectors into a shared stream. A readout
direction turns those writes into signed contributions.

Toy version:

```text
residual = embedding + component_1 + component_2 + ...
logit = residual * readout_direction
```

Then:

```text
logit = contribution_embedding
      + contribution_component_1
      + contribution_component_2
      + ...
```

A positive contribution is a writer. A negative contribution is a suppressor.

### Reproduce it

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

writes = {
    "embedding": [0.5, 0.0, 0.0],
    "component_A": [1.2, 0.4, 0.0],
    "component_B": [-0.7, 0.0, 0.1],
    "component_C": [0.3, -0.2, 0.0],
}

readout = [2.0, -1.0, 0.5]

residual = [0.0, 0.0, 0.0]
for write in writes.values():
    residual = [a + b for a, b in zip(residual, write)]

logit = dot(residual, readout)
contribs = {name: dot(write, readout) for name, write in writes.items()}

print("logit:", logit)
print("sum of contributions:", sum(contribs.values()))
print("residual:", logit - sum(contribs.values()))
print("contributions:")
for name, value in sorted(contribs.items(), key=lambda kv: -abs(kv[1])):
    print(" ", name, value)
```

Expected result: the logit equals the sum of signed contributions exactly up to
floating-point roundoff. At least one component may be negative.

### Technique

This is the small-model version of the signed fan:

1. Choose a readout direction.
2. Project every component write onto it.
3. Sort by signed contribution.
4. Check that the sum closes.

The closure is the proof that the accounting is complete for that readout.

---

## 10. LayerNorm shadow on a toy normalized readout

### Idea

Exact additive accounting is not always the same as causal effect. A normalizer
can divide out a component that looks large in a linear read.

A simple normalization is:

```text
LN(x) = centered(x) / rms(centered(x))
```

If a write points in the same direction as the existing centered residual, it
mostly changes the scale. The normalizer removes that scale. If a write points
orthogonally, it changes the direction and survives.

This example uses the cleanest possible shadow: the aligned write is exactly a
large multiple of the centered residual direction, so the normalized change is
machine-zero. Partial alignment gives a partial shadow instead of a perfect one.

### Reproduce it

```python
from math import sqrt

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return sqrt(dot(a, a))

def center(x):
    m = sum(x) / len(x)
    return [v - m for v in x]

def layernorm(x):
    c = center(x)
    rms = sqrt(sum(v * v for v in c) / len(c))
    return [v / rms for v in c]

def add(a, b):
    return [x + y for x, y in zip(a, b)]

residual = [3.0, -1.0, -2.0]
readout = [0.0, 1.0, -1.0]

aligned_write = [30.0, -10.0, -20.0]   # same direction as residual
orthogonal_write = [1.0, -5.0, 4.0]    # orthogonal to centered residual

base = dot(layernorm(residual), readout)
with_aligned = dot(layernorm(add(residual, aligned_write)), readout)
with_orthogonal = dot(layernorm(add(residual, orthogonal_write)), readout)

linear_aligned = dot(aligned_write, readout)
linear_orthogonal = dot(orthogonal_write, readout)
orthogonality_check = dot(center(residual), center(orthogonal_write))

print("base normalized readout:", base)
print("linear aligned contribution:", linear_aligned)
print("actual change from aligned write:", with_aligned - base)
print("orthogonality check:", orthogonality_check)
print("linear orthogonal contribution:", linear_orthogonal)
print("actual change from orthogonal write:", with_orthogonal - base)
```

Expected result:

- The aligned write has a large linear contribution but a small normalized
  effect.
- The orthogonal write changes the normalized output more directly.

### Technique

When a normalizer is present, separate two questions:

1. What signed arithmetic does a component contribute to a linear read?
2. How much of that contribution survives the normalization?

The first is accounting. The second is a causal-faithfulness check.

---

## 11. What scales, and what this document does not prove

The techniques above scale conceptually:

- Freeze local structure.
- Read the local map.
- Integrate or sum over the right regions.
- Check closure.
- Use signed contribution accounting when full enumeration is too expensive.
- Treat interventions as separate from reads.
- Predict edits before applying them.

But this dependency-free document does not reproduce claims that require missing
artifacts:

- Exact accuracy numbers for trained second-argmax RNNs.
- GPT-2 signed-fan residuals.
- Real factual-recall circuits.
- Real model edits.
- Large-model refusal circuits.
- Published grokking or compiled-program circuits.

Those are not removed because they are unimportant. They are removed because this
version is meant to be runnable from scratch.

---

## 12. The minimal workflow

Use this checklist for any new toy model you want to read:

1. Build a small no-bias network.
2. Pick an input.
3. Record its gates.
4. Build the frozen map.
5. Verify the frozen map equals the real forward pass.
6. Enumerate nearby regions if the input dimension is small.
7. Compute each region's map.
8. Add region measures or moments.
9. Compare against Monte Carlo as a sanity check, not as the source of truth.
10. Make one weight edit and predict the result before applying it.
11. Check that the prediction closes.

If any step fails on a toy model, fix the reader before moving to a trained or
larger model.
