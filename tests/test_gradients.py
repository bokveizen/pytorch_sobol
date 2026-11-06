import pytest
import torch

from test_estimators import ALGORITHM1, ALGORITHM2, AUTO_KDE, FIXED_KDE, MC, uniform


@pytest.mark.parametrize("estimator", [ALGORITHM1, ALGORITHM2])
def test_stratified_output_gradients(estimator):
    x = uniform(17, 2)
    y = uniform(17, 1, seed=9).flatten().requires_grad_()
    assert torch.autograd.gradcheck(lambda output: estimator(x, output, 4), (y,))


def test_fixed_kde_input_output_and_bandwidth_gradients():
    x = uniform(13, 2).requires_grad_()
    y = uniform(13, 1, seed=9).flatten().requires_grad_()
    bandwidth = x.new_tensor(0.2, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, h: FIXED_KDE(a, b, h, chunk_size=5), (x, y, bandwidth)
    )


def test_auto_kde_input_and_output_gradients():
    x = uniform(13, 2).requires_grad_()
    y = uniform(13, 1, seed=9).flatten().requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b: AUTO_KDE(a, b, chunk_size=5), (x, y))


def test_monte_carlo_parameter_gradients():
    a, b = uniform(64, 2), uniform(64, 2, seed=8)
    parameter = a.new_tensor([0.7, 1.3], requires_grad=True)

    def estimate(p):
        draws = iter([a, b])
        return MC(lambda x: x @ p, lambda n, d: next(draws), len(a), 2)

    assert torch.autograd.gradcheck(estimate, (parameter,))


def dense_reference(x, y, bandwidth):
    centered = y - y.mean()
    scores = []
    for i in range(x.shape[1]):
        xi = x[:, i]
        h = bandwidth if bandwidth is not None else len(x) ** (-0.2) * xi.std()
        kernel = torch.exp(-0.5 * ((xi[:, None] - xi[None, :]) / h).square())
        means = (kernel @ centered) / kernel.sum(dim=1)
        scores.append(means.var(unbiased=False) / y.var(unbiased=False))
    return torch.stack(scores)


@pytest.mark.parametrize("chunk_size", [1, 7, 23, 100])
@pytest.mark.parametrize("automatic", [False, True])
def test_chunked_values_and_gradients_match_dense(chunk_size, automatic):
    x = uniform(23, 2).requires_grad_()
    y = uniform(23, 1, seed=7).flatten().requires_grad_()
    h = x.new_tensor(0.2, requires_grad=True)
    args = (x, y) if automatic else (x, y, h)
    reference = dense_reference(x, y, None if automatic else h)
    result = AUTO_KDE(x, y, chunk_size=chunk_size) if automatic else FIXED_KDE(
        x, y, h, chunk_size=chunk_size
    )
    torch.testing.assert_close(result, reference)
    actual_grads = torch.autograd.grad(result.sum(), args)
    reference_grads = torch.autograd.grad(reference.sum(), args)
    for actual, expected in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual, expected)


def test_constant_kde_column_has_zero_gradients():
    x = torch.ones(12, 2, dtype=torch.float64, requires_grad=True)
    y = torch.arange(12, dtype=x.dtype, requires_grad=True)
    h = torch.tensor(0.2, dtype=x.dtype, requires_grad=True)
    result = FIXED_KDE(x, y, h)
    for gradient in torch.autograd.grad(result.sum(), (x, y, h)):
        assert torch.count_nonzero(gradient) == 0


@pytest.mark.parametrize("dtype,bandwidth", [(torch.float32, 1e-30), (torch.float64, 1e-200)])
def test_tiny_bandwidth_has_finite_gradients(dtype, bandwidth):
    x = torch.arange(8, dtype=dtype).reshape(-1, 1).requires_grad_()
    y = x.detach().flatten().requires_grad_()
    h = x.new_tensor(bandwidth, requires_grad=True)
    result = FIXED_KDE(x, y, h, chunk_size=3)
    torch.testing.assert_close(result, x.new_ones(1))
    for gradient in torch.autograd.grad(result.sum(), (x, y, h)):
        assert torch.isfinite(gradient).all()
