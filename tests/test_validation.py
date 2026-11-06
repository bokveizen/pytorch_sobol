import pytest
import torch

from test_estimators import ALGORITHM1, ALGORITHM2, AUTO_KDE, EXISTING, FIXED_KDE, MC, uniform


@pytest.mark.parametrize("estimate", EXISTING)
@pytest.mark.parametrize("bad_x,exception", [
    (None, TypeError), (torch.ones(16, 2, dtype=torch.int64), TypeError),
    (torch.ones(16), ValueError), (torch.ones(16, 2, 1), ValueError),
    (torch.empty(0, 2), ValueError), (torch.ones(1, 2), ValueError),
    (torch.empty(16, 0), ValueError), (torch.full((16, 2), float("nan")), ValueError),
    (torch.full((16, 2), float("inf")), ValueError),
])
def test_invalid_inputs(estimate, bad_x, exception):
    with pytest.raises(exception):
        estimate(bad_x, torch.arange(16, dtype=torch.float32))


@pytest.mark.parametrize("estimate", EXISTING)
@pytest.mark.parametrize("bad_y,exception", [
    (None, TypeError), (torch.arange(16), TypeError), (torch.ones(15), ValueError),
    (torch.ones(16, 2), ValueError), (torch.ones(16, 1, 1), ValueError),
    (torch.full((16,), float("nan")), ValueError),
    (torch.full((16,), float("inf")), ValueError),
])
def test_invalid_outputs(estimate, bad_y, exception):
    with pytest.raises(exception):
        estimate(uniform(16), bad_y)


@pytest.mark.parametrize("estimate", EXISTING)
@pytest.mark.parametrize("constant", [0, 1, 1e10])
def test_constant_outputs(estimate, constant):
    with pytest.raises(ValueError, match="variance is zero"):
        estimate(uniform(16), torch.full((16,), constant, dtype=torch.float32))


@pytest.mark.parametrize("estimator", [ALGORITHM1, ALGORITHM2])
@pytest.mark.parametrize("count,exception", [
    (0, ValueError), (1, ValueError), (9, ValueError), (-1, ValueError),
    (True, TypeError), (4.0, TypeError),
])
def test_invalid_bin_counts(estimator, count, exception):
    with pytest.raises(exception, match="M"):
        estimator(uniform(16), uniform(16, 1).flatten(), count)


@pytest.mark.parametrize("estimator", [FIXED_KDE, AUTO_KDE])
@pytest.mark.parametrize("chunk,exception", [(0, ValueError), (-1, ValueError), (True, TypeError), (1.2, TypeError)])
def test_invalid_chunks(estimator, chunk, exception):
    with pytest.raises(exception, match="chunk_size"):
        estimator(uniform(16), uniform(16, 1).flatten(), chunk_size=chunk)


@pytest.mark.parametrize("bandwidth,exception", [
    (0, ValueError), (-1, ValueError), (float("nan"), ValueError),
    (float("inf"), ValueError), (None, TypeError), (True, TypeError),
    ("0.2", TypeError), ([0.2], TypeError),
    (torch.tensor([0.2]), ValueError), (torch.tensor(0), TypeError),
    (torch.tensor(float("nan")), ValueError),
])
def test_invalid_bandwidth(bandwidth, exception):
    with pytest.raises(exception, match="bandwidth"):
        FIXED_KDE(uniform(16), uniform(16, 1).flatten(), bandwidth)


def test_tensor_bandwidth_promotes_precision():
    x = uniform(16, dtype=torch.float32)
    bandwidth = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    result = FIXED_KDE(x, x.sum(1), bandwidth)
    assert result.dtype == torch.float64
    result.sum().backward()
    assert torch.isfinite(bandwidth.grad)


@pytest.mark.parametrize("name,value,exception", [
    ("n_samples", 1, ValueError), ("n_samples", 0, ValueError),
    ("n_samples", True, TypeError), ("n_samples", 4.0, TypeError),
    ("d", 0, ValueError), ("d", -1, ValueError),
    ("d", False, TypeError), ("d", 2.5, TypeError),
])
def test_invalid_monte_carlo_counts(name, value, exception):
    args = dict(n_samples=16, d=3)
    args[name] = value
    with pytest.raises(exception, match=name):
        MC(lambda x: x.sum(1), uniform, **args)


@pytest.mark.parametrize("bad_result,exception", [
    (None, TypeError), (torch.ones(16, 3, dtype=torch.int64), TypeError),
    (torch.ones(15, 3), ValueError), (torch.ones(16, 2), ValueError),
    (torch.ones(16), ValueError), (torch.ones(16, 3, 1), ValueError),
    (torch.full((16, 3), float("nan")), ValueError),
])
@pytest.mark.parametrize("call", [0, 1])
def test_invalid_sampler_outputs(bad_result, exception, call):
    draws = [uniform(16), uniform(16, seed=8)]
    draws[call] = bad_result
    iterator = iter(draws)
    with pytest.raises(exception, match="sampler"):
        MC(lambda x: x.sum(1), lambda n, d: next(iterator), 16, 3)


@pytest.mark.parametrize("bad_result,exception", [
    (None, TypeError), (torch.ones(16, dtype=torch.int64), TypeError),
    (torch.ones(15), ValueError), (torch.ones(16, 2), ValueError),
    (torch.ones(16, 1, 1), ValueError), (torch.tensor(1.), ValueError),
    (torch.full((16,), float("inf")), ValueError),
])
@pytest.mark.parametrize("call", [0, 1, 2])
def test_invalid_model_outputs(bad_result, exception, call):
    outputs = [torch.arange(16, dtype=torch.float64)] * 5
    outputs[call] = bad_result
    iterator = iter(outputs)
    with pytest.raises(exception, match="model"):
        MC(lambda x: next(iterator), uniform, 16, 3)


def test_monte_carlo_constant_outputs():
    with pytest.raises(ValueError, match="variance is zero"):
        MC(lambda x: x.new_ones(len(x)), uniform, 16, 3)


@pytest.mark.parametrize("model,sampler", [(None, uniform), (lambda x: x.sum(1), None)])
def test_monte_carlo_requires_callables(model, sampler):
    with pytest.raises(TypeError, match="callable"):
        MC(model, sampler, 16, 3)


def test_monte_carlo_dtype_promotion_and_column_output():
    draws = iter([uniform(16, dtype=torch.float32), uniform(16, seed=8)])
    result = MC(lambda x: x.sum(1, keepdim=True), lambda n, d: next(draws), 16, 3)
    assert result.dtype == torch.float64
    assert result.shape == (3,)
