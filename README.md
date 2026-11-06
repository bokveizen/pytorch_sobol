# PyTorch Sobol Sensitivity Analysis

Five pure PyTorch estimators for first-order sensitivity indices, with CPU/CUDA
support and gradients through model outputs. The sample-based methods work with
existing input/output pairs; the Monte Carlo method evaluates a callable model.

## Installation

Requires Python 3.10+ and PyTorch 2.2+.

```bash
# From a local checkout:
pip install .

# Or directly from GitHub:
pip install git+https://github.com/bokveizen/pytorch_sobol.git

# Development tools:
pip install -e '.[dev]'
```

Import from `pytorch_sobol`. Existing `from methods import ...` imports remain
supported, including in the installed wheel.

## Existing samples

```python
import torch
from pytorch_sobol import (
    compute_first_order_sobol_algorithm1,
    compute_first_order_sobol_jia_taflanidis_v2,
)

X = torch.rand(2048, 3, dtype=torch.float64)
Y = X[:, 0] + 2 * X[:, 1]

S_bins = compute_first_order_sobol_algorithm1(X, Y, M=32)
S_kde = compute_first_order_sobol_jia_taflanidis_v2(X, Y, chunk_size=256)
# Analytical first-order indices: [0.2, 0.8, 0.0]. Estimates have sampling
# error and, for these methods, binning or smoothing bias.
print(S_bins, S_kde)
```

All existing-sample methods accept floating `X` of shape `(n, d)` and `Y` of shape
`(n,)` or `(n, 1)`, on the same device, and return `(d,)`. Mixed dtypes are promoted;
float64 is preserved and float16/bfloat16 calculations use at least float32.
Inputs must be finite, with `n >= 2` and `d >= 1`. Multi-output tensors are rejected.
Move both inputs to CUDA to compute on GPU.

### Stratified methods

```python
compute_first_order_sobol_algorithm1(X, Y, M)
compute_first_order_sobol_algorithm2(X, Y, M)
```

Both sort by each input column and form balanced bins, with sizes differing by at
most one sample. Each bin has probability weight `p_m = n_m / n`. Require
`2 <= M <= floor(n / 2)` so every bin contains at least two observations.

- **Algorithm 1:** `sum(p_m * (mean(Y_m) - mean(Y))**2) / Var_population(Y)`.
- **Algorithm 2:** `1 - sum(p_m * Var_sample(Y_m)) / Var_sample(Y)`, using unbiased
  sample variances both inside bins and for the total output.

These are finite-sample, binned conditional-mean/variance approximations inspired
by Li & Mahadevan (2016). They retain binning bias and can differ at finite sample
counts. More bins provide finer input resolution but fewer observations per bin;
check stability across sample counts and bin counts. Tied input values may be
split between bins; discrete inputs require care. Exactly constant columns return
zero. There is no automatic bias correction or clipping.

### Revised KDE methods

```python
compute_first_order_sobol_jia_taflanidis(
    X, Y, bandwidth=0.2, chunk_size=1024
)
compute_first_order_sobol_jia_taflanidis_v2(X, Y, chunk_size=1024)
```

The historical function names are retained, but these functions now implement a
**centered kernel conditional-mean estimator inspired by Jia & Taflanidis (2016)**.
They do not reproduce the paper's auxiliary-PDF sampling procedure.

For each input column, let `y = Y - mean(Y)` and
`K[j, k] = exp(-0.5 * ((X[j, i] - X[k, i]) / h_i)**2)`. Compute
`m = (K @ y) / K.sum(dim=1)` and return `Var_population(m) / Var_population(Y)`.
Internally, output units are normalized as well to improve numerical stability.
Both kernel sums share the same block. The estimator accepts signed outputs and
is invariant to output shifts and nonzero output scaling, up to floating-point
roundoff. The query points are also training points; this is not a leave-one-out
or cross-fitted estimator.
Gaussian tails below the computation dtype's smallest positive normal value
are treated as zero to avoid overflow in bandwidth gradients.

The fixed bandwidth is a positive finite scalar in input units. It can be a
Python number or a floating scalar tensor on `X.device`; tensor dtype participates
in promotion and tensor gradients are preserved. Each column uses the same fixed
bandwidth, so input scales matter. The automatic variant uses Scott's
`h_i = n**(-1/5) * std_sample(X_i)`, keeping its derivative in the graph. Exactly
constant columns return zero without computing a zero bandwidth.

**Smoothing bias remains:** bandwidths suited to density estimation can be too
large for conditional means. For example, Scott's rule at 2,048 samples
substantially underestimates Ishigami's second index. A smaller fixed bandwidth
(e.g. `0.1` for inputs on `[-pi, pi]`) is more accurate on that benchmark. Check
sample-count and bandwidth convergence rather than assuming the automatic choice
is accurate for every model. Estimates can exceed one and are not clipped.

KDE arithmetic costs `O(d * n**2)`. The keyword-only `chunk_size` limits kernel workspace
to `O(chunk_size * n)`, in addition to input/output storage. When gradients are
needed, non-reentrant activation checkpointing recomputes kernel blocks during
backward instead of retaining all dense kernel intermediates. This trades extra
computation for lower memory. Lower `chunk_size` to reduce memory further.

## Monte Carlo

```python
import torch
from pytorch_sobol import compute_first_order_sobol_monte_carlo

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def sampler(n_samples, n_dims):
    return torch.rand(n_samples, n_dims, dtype=torch.float64, device=device)

def model(X):
    return X[:, 0] + 2 * X[:, 1]

S = compute_first_order_sobol_monte_carlo(
    model, sampler, n_samples=10000, d=3, device=device
)
print(S)  # Approximately [0.2, 0.8, 0.0].
```

The sampler is called twice with `(n_samples, d)` to create independent A/B
matrices. Its input dimensions must be mutually independent. Samples are moved to
`device` (CPU by default) and low-precision inputs are promoted before model
calls. Each hybrid matrix replaces column `i` of A with B's column. The model
returns `(n_samples,)` or `(n_samples, 1)` on the input device. There are `d + 2`
batched model calls evaluating `n_samples * (d + 2)` rows in total.

With pooled output mean `c` and population variance `V` from A/B, the centered
Saltelli estimator is `mean((f_B - c) * (f_AB_i - f_A)) / V`. Output centering and
normalization improve stability under large offsets or changes in output units.
Require integer `n_samples >= 2` and `d >= 1`.

Use a deterministic model; put neural networks in evaluation mode when needed.
The library does not change model state, seeds, or global gradient settings.
For dependent input dimensions, column swapping breaks the joint distribution.
Existing-sample methods instead estimate conditional variance ratios, which do
not provide the usual independent-input Sobol variance decomposition in that case.

## Gradients and errors

- All methods propagate gradients through outputs and therefore through model
  parameters when outputs were computed with autograd enabled.
- Stratified methods do not provide smooth derivatives through input sorting.
  Derivatives through `Y = model(X)` still propagate normally.
- KDE derivatives include input coordinates, outputs, fixed tensor bandwidth,
  and automatic Scott bandwidth. Checkpointing supports `torch.autograd.grad`.
- Exactly constant input columns have index zero. Zero output variance makes
  Sobol indices undefined and raises `ValueError`, including constant Monte Carlo
  pooled A/B outputs. No epsilon is added to disguise zero variance.
- Unsupported types (including non-floating tensors and boolean counts) raise
  `TypeError`. Invalid counts, shapes, devices, bandwidths, or nonfinite values
  raise `ValueError`. Validation and constant-column branches may synchronize CUDA.
- Estimates outside `[0, 1]` are retained. Finite samples can produce negative
  estimates or sums different from one; interactions also make the true sum of
  first-order indices less than one. Choose sample sizes and settings accordingly.

## Testing and benchmarking

```bash
python -m pytest -q
python example_usage.py
python -m build

# Compare dense/chunked CUDA forward and backward peak allocation and time:
python -m benchmarks.benchmark_kde --device cuda --backward
python -m benchmarks.benchmark_kde --device cuda
# CPU timings (CUDA allocation metrics are unavailable):
python -m benchmarks.benchmark_kde --device cpu --sizes 512 1024
```

Tests cover analytical additive and Ishigami models, the offset and bin-remainder
regressions, dtype/device rules, invalid inputs, gradient checks, and dense versus
chunked values and gradients. CUDA tests skip automatically when hardware is
unavailable. CI covers Python 3.10/PyTorch 2.2.2 and Python 3.12/PyTorch 2.6.0,
including wheel installation outside the checkout. Memory benchmarks are
informational and have no hardware-dependent CI threshold.

## Changes from the original implementation

All five public names, positional arguments, and legacy imports are preserved.
Numerical results change intentionally: the Monte Carlo estimator is centered,
bins are balanced and sample-weighted, and KDE uses the revised estimator above.
Invalid configurations now raise explicit errors instead of silently flattening
multi-output data, skipping singleton bins, or returning NaNs/infinities.
Float64 results retain their precision. Python/PyTorch minimums are now 3.10/2.2.
Total-order indices and uncertainty estimates are not included.

## References

1. Li, C., and Mahadevan, S. (2016). "An efficient modularized sample-based method
   to estimate the first-order Sobol' index." *Reliability Engineering & System
   Safety*, 153, 110–121. [Paper](https://www.sciencedirect.com/science/article/pii/S0951832016300266).
2. Jia, G., and Taflanidis, A. A. (2016). "Efficient evaluation of Sobol' indices
   utilizing samples from an auxiliary probability density function." *Journal of
   Engineering Mechanics*, 142(5), 04016012.
   [Paper](https://doi.org/10.1061/(ASCE)EM.1943-7889.0001061).
3. Saltelli, A., et al. (2010). "Variance based sensitivity analysis of model
   output. Design and estimator for the total sensitivity index." *Computer
   Physics Communications*, 181(2), 259–270.
   [Paper](https://doi.org/10.1016/j.cpc.2009.09.018).
4. Saltelli, A. (2002). "Making best use of model evaluations to compute
   sensitivity indices." *Computer Physics Communications*, 145(2), 280–297.
   [Paper](https://doi.org/10.1016/S0010-4655(02)00280-1).
