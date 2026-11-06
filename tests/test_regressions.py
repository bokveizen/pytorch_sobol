"""Regression cases reproduced against the original implementation."""

import pytest
import torch

from methods import (
    compute_first_order_sobol_algorithm1 as algorithm1,
    compute_first_order_sobol_algorithm2 as algorithm2,
    compute_first_order_sobol_jia_taflanidis as fixed_kde,
    compute_first_order_sobol_jia_taflanidis_v2 as auto_kde,
    compute_first_order_sobol_monte_carlo as monte_carlo,
)


@pytest.fixture
def samples():
    generator = torch.Generator().manual_seed(42)
    x = torch.rand(512, 2, generator=generator, dtype=torch.float64)
    return x, x[:, 0] + 2 * x[:, 1]


@pytest.mark.parametrize("estimator", [fixed_kde, auto_kde])
def test_kde_output_shift_invariance(samples, estimator):
    x, y = samples
    torch.testing.assert_close(estimator(x, y), estimator(x, y + 10000))


def test_monte_carlo_output_shift_invariance():
    def estimate(offset):
        generator = torch.Generator().manual_seed(42)
        return monte_carlo(
            lambda x: x[:, 0] + 2 * x[:, 1] + offset,
            lambda n, d: torch.rand(n, d, generator=generator, dtype=torch.float64),
            10000,
            2,
        )

    torch.testing.assert_close(estimate(0), estimate(10000))


@pytest.mark.parametrize("estimator", [algorithm1, algorithm2])
def test_unbalanced_remainder_regression(estimator):
    x = torch.arange(149, dtype=torch.float64).reshape(-1, 1)
    result = estimator(x, x[:, 0], 50)
    torch.testing.assert_close(result, torch.ones_like(result), atol=0.002, rtol=0)


@pytest.mark.parametrize("estimator", [algorithm1, algorithm2])
def test_singleton_bin_configuration_is_rejected(samples, estimator):
    x, y = samples
    with pytest.raises(ValueError, match="M"):
        estimator(x[:99], y[:99], 50)


@pytest.mark.parametrize(
    "estimate",
    [lambda x, y: algorithm1(x, y, 16), lambda x, y: algorithm2(x, y, 16),
     fixed_kde, auto_kde],
)
def test_float64_is_preserved(samples, estimate):
    x, y = samples
    assert estimate(x, y).dtype == torch.float64


@pytest.mark.parametrize("estimator", [fixed_kde, auto_kde])
def test_constant_input_column_is_zero(samples, estimator):
    x, y = samples
    x[:, 1] = 1
    assert estimator(x, y)[1] == 0


def test_scott_bandwidth_input_gradients():
    generator = torch.Generator().manual_seed(4)
    x = torch.rand(12, 1, generator=generator, dtype=torch.float64, requires_grad=True)
    y = torch.rand(12, generator=generator, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda v: auto_kde(v, y), (x,))
