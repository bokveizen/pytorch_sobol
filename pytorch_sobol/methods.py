"""Sample-based and pick-freeze first-order sensitivity estimators.

Estimates are intentionally not clipped. See the README for the estimator
definitions, statistical assumptions, and finite-sample limitations.
"""

from collections.abc import Callable
import math
from numbers import Real

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def _count(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _floating_tensor(value: Tensor, name: str) -> None:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")


def _compute_dtype(*values: Tensor) -> torch.dtype:
    dtype = torch.float32
    for value in values:
        dtype = torch.promote_types(dtype, value.dtype)
    return dtype


def _input_samples(value: Tensor, name: str) -> None:
    _floating_tensor(value, name)
    if value.ndim != 2 or value.shape[0] < 2 or value.shape[1] < 1:
        raise ValueError(f"{name} must have shape (n, d), with n >= 2 and d >= 1")


def _output_samples(value: Tensor, n: int, device: torch.device, name: str) -> Tensor:
    _floating_tensor(value, name)
    if value.shape not in ((n,), (n, 1)):
        raise ValueError(f"{name} must have shape ({n},) or ({n}, 1)")
    if value.device != device:
        raise ValueError(f"{name} must be on the same device as the input samples")
    return value.reshape(n)


def _samples(X: Tensor, Y: Tensor) -> tuple[Tensor, Tensor]:
    _input_samples(X, "X")
    Y = _output_samples(Y, X.shape[0], X.device, "Y")
    dtype = _compute_dtype(X, Y)
    return X.to(dtype=dtype), Y.to(dtype=dtype)


def _center_and_scale(Y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Remove offsets and normalize units without detaching the gradient graph."""
    if (Y == Y[0]).all():
        raise ValueError("Output variance is zero; Sobol indices are undefined")
    center = Y.mean()
    centered = Y - center
    scale = centered.abs().amax()
    if not torch.isfinite(scale):
        raise ValueError("Output statistics overflowed; rescale the model outputs")
    if scale == 0:
        raise ValueError("Output variance is zero; Sobol indices are undefined")
    return centered / scale, center, scale


def _constant_columns(X: Tensor) -> Tensor:
    return (X == X[0]).all(dim=0)


def _stratified(X: Tensor, Y: Tensor, M: int, conditional_variance: bool) -> Tensor:
    X, Y = _samples(X, Y)
    _count(M, "M", 2)
    n, d = X.shape
    if M > n // 2:
        raise ValueError("M must be at most floor(n / 2), with at least two samples per bin")
    y, _, _ = _center_and_scale(Y)
    total_var = y.var(unbiased=conditional_variance)
    constants = _constant_columns(X)
    scores = []
    for i in range(d):
        if constants[i]:
            scores.append(y[0] * 0 + X[0, i] * 0)
            continue
        bins = torch.tensor_split(y[torch.argsort(X[:, i])], M)
        weights = y.new_tensor([part.numel() / n for part in bins])
        if conditional_variance:
            within = torch.stack([part.var(unbiased=True) for part in bins])
            scores.append(1 - (weights * within).sum() / total_var)
        else:
            means = torch.stack([part.mean() for part in bins])
            between = (weights * (means - y.mean()).square()).sum()
            scores.append(between / total_var)
    return torch.stack(scores)


def compute_first_order_sobol_algorithm1(X: Tensor, Y: Tensor, M: int) -> Tensor:
    """Estimate first-order indices from balanced, sample-weighted bin means.

    X has shape (n, d), Y has shape (n,) or (n, 1), and 2 <= M <= n // 2.
    Returns a tensor of shape (d,). Uses population variances and has residual
    binning/finite-sample bias. Gradients propagate through Y, not sort order.
    Constant columns return zero; constant outputs raise ValueError.
    """
    return _stratified(X, Y, M, conditional_variance=False)


def compute_first_order_sobol_algorithm2(X: Tensor, Y: Tensor, M: int) -> Tensor:
    """Estimate first-order indices using balanced within-bin variances.

    X has shape (n, d), Y has shape (n,) or (n, 1), and 2 <= M <= n // 2.
    Returns 1 - weighted within-bin variance / total variance, using unbiased
    sample variances. Estimates may be negative. Gradients propagate through Y,
    not sort order. Constant columns return zero; constant outputs raise ValueError.
    """
    return _stratified(X, Y, M, conditional_variance=True)


def _bandwidth(value: float | Tensor, X: Tensor) -> Tensor:
    if isinstance(value, Tensor):
        _floating_tensor(value, "bandwidth")
        if value.ndim != 0:
            raise ValueError("bandwidth must be a scalar")
        if value.device != X.device:
            raise ValueError("bandwidth must be on the same device as X")
        result = value.to(dtype=X.dtype)
    else:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("bandwidth must be a positive number or floating scalar tensor")
        result = X.new_tensor(value)
    if not torch.isfinite(result) or result <= 0:
        raise ValueError("bandwidth must be finite and positive in the computation dtype")
    return result


def _kernel_mean(query: Tensor, data: Tensor, y: Tensor, bandwidth: Tensor) -> Tensor:
    # Both density sums share this kernel. Its Gaussian normalization cancels.
    difference = query - data.T
    # Discard tails below the dtype's normal range before division. Otherwise
    # tiny bandwidths can give a finite kernel but NaN bandwidth gradients via
    # overflowing intermediate distances (zero times infinity in backward).
    cutoff = math.sqrt(-2 * math.log(torch.finfo(data.dtype).tiny))
    inside = difference.abs() <= bandwidth * cutoff
    distance = torch.where(inside, difference, 0) / bandwidth
    kernel = torch.where(inside, torch.exp(-0.5 * distance.square()), 0)
    # Each query is also a data point, so the denominator includes a unit kernel.
    return (kernel @ y) / kernel.sum(dim=1)


def _kde(X: Tensor, Y: Tensor, bandwidth: float | Tensor | None, chunk_size: int) -> Tensor:
    X, Y = _samples(X, Y)
    _count(chunk_size, "chunk_size")
    if isinstance(bandwidth, Tensor):
        dtype = _compute_dtype(X, bandwidth)
        X, Y = X.to(dtype=dtype), Y.to(dtype=dtype)
    fixed = None if bandwidth is None else _bandwidth(bandwidth, X)
    y, _, _ = _center_and_scale(Y)
    total_var = y.var(unbiased=False)
    constants = _constant_columns(X)
    scores = []
    for i in range(X.shape[1]):
        xi = X[:, i].reshape(-1, 1)
        if constants[i]:
            zero = y[0] * 0 + xi[0, 0] * 0
            scores.append(zero if fixed is None else zero + fixed * 0)
            continue
        h = fixed
        if h is None:
            h = _bandwidth(xi.std(unbiased=True) * X.shape[0] ** (-0.2), X)
        use_checkpoint = torch.is_grad_enabled() and any(
            t.requires_grad for t in (xi, y, h)
        )
        means = []
        for query in xi.split(chunk_size):
            if use_checkpoint:
                means.append(checkpoint(_kernel_mean, query, xi, y, h, use_reentrant=False))
            else:
                means.append(_kernel_mean(query, xi, y, h))
        conditional_mean = torch.cat(means)
        scores.append(conditional_mean.var(unbiased=False) / total_var)
    return torch.stack(scores)


def compute_first_order_sobol_jia_taflanidis(
    X: Tensor, Y: Tensor, bandwidth: float | Tensor = 0.2, *, chunk_size: int = 1024
) -> Tensor:
    """Revised KDE conditional-mean estimator with a fixed scalar bandwidth.

    Uses Var(kernel conditional mean of centered Y) / Var(Y), inspired by
    Jia & Taflanidis (2016), rather than reproducing their auxiliary-PDF method.
    X is (n, d), Y is (n,) or (n, 1), and the result is (d,). Bandwidth must be
    positive, finite, and in input units; tensor bandwidth must be scalar and on
    X's device. Gradients include X, Y, and tensor bandwidth. Chunking and backward
    recomputation bound kernel workspace to O(chunk_size * n); time is O(d * n^2).
    Constant input columns return zero; constant output raises ValueError.
    """
    if bandwidth is None:
        raise TypeError("bandwidth must be a positive number or floating scalar tensor")
    return _kde(X, Y, bandwidth, chunk_size)


def compute_first_order_sobol_jia_taflanidis_v2(
    X: Tensor, Y: Tensor, *, chunk_size: int = 1024
) -> Tensor:
    """Revised KDE conditional-mean estimator with Scott's per-column bandwidth.

    Shares the fixed-bandwidth estimator's behavior and shapes. Bandwidth is
    n**(-1/5) * sample_std(X_i) and remains in the autograd graph. Both the kernel
    and bandwidth contribute to input gradients. Constant columns return zero.
    """
    return _kde(X, Y, None, chunk_size)


def compute_first_order_sobol_monte_carlo(
    model: Callable[[Tensor], Tensor],
    sampler: Callable[[int, int], Tensor],
    n_samples: int,
    d: int,
    device: str | torch.device | None = None,
) -> Tensor:
    """Estimate first-order indices with centered Saltelli pick-freeze sampling.

    The sampler is called twice with (n_samples, d) and must provide independent
    draws with independent input dimensions. Samples are moved to device (CPU
    by default). The model receives (n_samples, d) and returns (n_samples,) or
    (n_samples, 1) on that device. There are d + 2 batched model calls, evaluating
    n_samples * (d + 2) rows. n_samples >= 2 and d >= 1 are required.

    Returns (d,) with gradients through model evaluations and parameters. Uses
    mean((f_B - c) * (f_AB_i - f_A)) / Var([f_A, f_B]), with pooled mean c and
    population variance, following Saltelli et al. (2010). Constant pooled output
    raises ValueError; estimates outside [0, 1] are retained.
    """
    _count(n_samples, "n_samples", 2)
    _count(d, "d")
    if not callable(model) or not callable(sampler):
        raise TypeError("model and sampler must be callable")
    target = torch.device("cpu" if device is None else device)
    inputs = []
    for label in ("A", "B"):
        value = sampler(n_samples, d)
        _input_samples(value, f"sampler {label}")
        if value.shape != (n_samples, d):
            raise ValueError(f"sampler {label} must have shape ({n_samples}, {d})")
        inputs.append(value.to(device=target))
    dtype = _compute_dtype(*inputs)
    A, B = (value.to(dtype=dtype) for value in inputs)
    f_A = _output_samples(model(A), n_samples, A.device, "model(A)")
    f_B = _output_samples(model(B), n_samples, A.device, "model(B)")
    scores = []
    for i in range(d):
        hybrid = A.clone()
        hybrid[:, i] = B[:, i]
        f_hybrid = _output_samples(model(hybrid), n_samples, A.device, "model(A_B_i)")
        dtype = _compute_dtype(A, f_A, f_B, f_hybrid)
        a, b, ab = (v.to(dtype=dtype) for v in (f_A, f_B, f_hybrid))
        base, center, scale = _center_and_scale(torch.cat((a, b)))
        b_centered = (b - center) / scale
        difference = (ab - a) / scale
        scores.append((b_centered * difference).mean() / base.var(unbiased=False))
    return torch.stack(scores)
