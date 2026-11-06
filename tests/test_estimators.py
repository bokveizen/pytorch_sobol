import pytest
import torch

import methods
import pytorch_sobol as sobol


ALGORITHM1 = sobol.compute_first_order_sobol_algorithm1
ALGORITHM2 = sobol.compute_first_order_sobol_algorithm2
FIXED_KDE = sobol.compute_first_order_sobol_jia_taflanidis
AUTO_KDE = sobol.compute_first_order_sobol_jia_taflanidis_v2
MC = sobol.compute_first_order_sobol_monte_carlo
EXISTING = [
    pytest.param(lambda x, y: ALGORITHM1(x, y, 4), id="bin-means"),
    pytest.param(lambda x, y: ALGORITHM2(x, y, 4), id="bin-variance"),
    pytest.param(lambda x, y: FIXED_KDE(x, y, chunk_size=7), id="fixed-kde"),
    pytest.param(lambda x, y: AUTO_KDE(x, y, chunk_size=7), id="auto-kde"),
]


def uniform(n, d=3, seed=42, dtype=torch.float64):
    return torch.rand(n, d, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def ishigami(x):
    return x[:, 0].sin() + 7 * x[:, 1].sin().square() + 0.1 * x[:, 2] ** 4 * x[:, 0].sin()


def test_legacy_imports_are_identical():
    for name in sobol.__all__:
        assert getattr(methods, name) is getattr(sobol, name)


@pytest.mark.parametrize("estimator", [ALGORITHM1, ALGORITHM2])
def test_stratified_additive_and_irrelevant_variable(estimator):
    x = uniform(12000)
    result = estimator(x, x[:, 0] + 2 * x[:, 1], 60)
    torch.testing.assert_close(result, x.new_tensor([0.2, 0.8, 0]), atol=0.025, rtol=0)


@pytest.mark.parametrize("estimator", [ALGORITHM1, ALGORITHM2])
def test_balanced_bin_probability_weighting(estimator):
    # n=11, M=4: populations 3, 3, 3, 2 with constant responses inside each bin.
    x = torch.arange(11, dtype=torch.float64).reshape(-1, 1)
    y = x.new_tensor([0, 0, 0, 2, 2, 2, 5, 5, 5, 20, 20])
    torch.testing.assert_close(estimator(x, y, 4), x.new_ones(1))


@pytest.mark.parametrize("estimator", [ALGORITHM1, ALGORITHM2])
def test_stratified_ishigami(estimator):
    x = uniform(16000) * (2 * torch.pi) - torch.pi
    torch.testing.assert_close(
        estimator(x, ishigami(x), 64), x.new_tensor([0.3139, 0.4424, 0]), atol=0.04, rtol=0
    )


@pytest.mark.parametrize("automatic", [False, True])
def test_kde_additive_model(automatic):
    x = uniform(2048)
    y = x[:, 0] + 2 * x[:, 1]
    estimate = AUTO_KDE(x, y, chunk_size=256) if automatic else FIXED_KDE(
        x, y, bandwidth=0.04, chunk_size=256
    )
    torch.testing.assert_close(estimate, x.new_tensor([0.2, 0.8, 0]), atol=0.08, rtol=0)


def test_fixed_kde_ishigami():
    x = uniform(2048) * (2 * torch.pi) - torch.pi
    y = ishigami(x)
    estimate = FIXED_KDE(x, y, bandwidth=0.1, chunk_size=256)
    torch.testing.assert_close(estimate, x.new_tensor([0.3139, 0.4424, 0]), atol=0.08, rtol=0)


def test_scott_kde_ishigami_convergence_and_smoothing_bias():
    # Scott's density bandwidth oversmooths sin(x2)^2 at these sample counts.
    # Test convergence explicitly rather than claiming tight Sobol accuracy.
    x = uniform(2048) * (2 * torch.pi) - torch.pi
    target = x.new_tensor([0.3139, 0.4424, 0])
    coarse = AUTO_KDE(x[:256], ishigami(x[:256]), chunk_size=256)
    fine = AUTO_KDE(x, ishigami(x), chunk_size=256)
    assert torch.linalg.vector_norm(fine - target) < torch.linalg.vector_norm(coarse - target)
    assert 0.15 < fine[1] < target[1]
    torch.testing.assert_close(fine[[0, 2]], target[[0, 2]], atol=0.08, rtol=0)


def test_monte_carlo_ishigami():
    generator = torch.Generator().manual_seed(42)
    estimate = MC(
        ishigami,
        lambda n, d: torch.rand(n, d, dtype=torch.float64, generator=generator) * (2 * torch.pi) - torch.pi,
        32768,
        3,
    )
    torch.testing.assert_close(estimate, estimate.new_tensor([0.3139, 0.4424, 0]), atol=0.025, rtol=0)


def test_monte_carlo_independent_reference_and_evaluation_count():
    a, b = uniform(8192), uniform(8192, seed=12)
    samples = iter([a, b])
    calls = []

    def model(x):
        calls.append(x.shape[0])
        return x[:, 0] + 2 * x[:, 1] + 10000

    actual = MC(model, lambda n, d: next(samples), len(a), 3)
    assert calls == [len(a)] * 5
    fa, fb = model(a), model(b)
    center = torch.cat([fa, fb]).mean()
    variance = torch.cat([fa, fb]).var(unbiased=False)
    expected = []
    for i in range(3):
        hybrid = a.clone()
        hybrid[:, i] = b[:, i]
        expected.append(((fb - center) * (model(hybrid) - fa)).mean() / variance)
    torch.testing.assert_close(actual, torch.stack(expected))
    torch.testing.assert_close(actual, actual.new_tensor([0.2, 0.8, 0]), atol=0.025, rtol=0)


@pytest.mark.parametrize("estimate", EXISTING)
@pytest.mark.parametrize("scale", [-3.5, 1e-12, 1e12])
def test_scale_invariance(estimate, scale):
    x = uniform(32)
    y = x[:, 0] + 2 * x[:, 1]
    torch.testing.assert_close(estimate(x, y), estimate(x, y * scale))


@pytest.mark.parametrize("scale", [-3.5, 1e-12, 1e12])
def test_monte_carlo_scale_invariance(scale):
    def estimate(factor):
        a = iter([uniform(64), uniform(64, seed=9)])
        return MC(lambda x: factor * (x[:, 0] + x[:, 1] ** 2), lambda n, d: next(a), 64, 3)

    torch.testing.assert_close(estimate(1), estimate(scale))


@pytest.mark.parametrize("estimate", EXISTING)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_output_dtype_and_column_y(estimate, dtype):
    x = uniform(32, dtype=torch.float32).to(dtype)
    y = x[:, 0] + 2 * x[:, 1]
    result = estimate(x, y.reshape(-1, 1))
    assert result.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert result.shape == (3,)
    assert result.device == x.device
    torch.testing.assert_close(result, estimate(x, y))


@pytest.mark.parametrize("estimate", EXISTING)
def test_mixed_precision_and_constant_columns(estimate):
    x = uniform(32, dtype=torch.float32)
    y = (x[:, 0] + x[:, 1]).double().requires_grad_()
    x[:, 2] = 0
    result = estimate(x, y)
    assert result.dtype == torch.float64
    assert result[2] == 0
    result.sum().backward()
    assert torch.isfinite(y.grad).all()


def test_estimates_are_not_clipped():
    # Each bin sees similar means and substantial conditional variance.
    x = torch.arange(8, dtype=torch.float64).reshape(-1, 1)
    y = x.new_tensor([0, 2, 0, 2, 0, 2, 0, 2])
    assert ALGORITHM2(x, y, 4)[0] < 0
    # A deliberately small sample can also yield a first-order MC estimate > 1.
    a = x.new_tensor([[0], [0], [1], [1]])
    b = x.new_tensor([[1], [1], [0], [0]])
    draws = iter([a, b])
    assert MC(lambda v: v[:, 0], lambda n, d: next(draws), 4, 1)[0] > 1
