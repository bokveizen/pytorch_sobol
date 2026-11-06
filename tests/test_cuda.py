import pytest
import torch

from test_estimators import AUTO_KDE, EXISTING, FIXED_KDE, MC, uniform

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")


@pytest.mark.parametrize("estimate", EXISTING)
def test_cuda_values_and_gradients(estimate):
    x = uniform(31)
    y = (x[:, 0] + x[:, 1].square()).requires_grad_()
    cpu = estimate(x, y)
    gpu_y = y.detach().cuda().requires_grad_()
    gpu = estimate(x.cuda(), gpu_y)
    assert gpu.device.type == "cuda"
    assert gpu.dtype == torch.float64
    torch.testing.assert_close(cpu, gpu.cpu())
    torch.testing.assert_close(
        torch.autograd.grad(cpu.sum(), y)[0], torch.autograd.grad(gpu.sum(), gpu_y)[0].cpu()
    )


@pytest.mark.parametrize("estimate", EXISTING)
def test_mismatched_sample_devices(estimate):
    with pytest.raises(ValueError, match="device"):
        estimate(uniform(16).cuda(), uniform(16, 1).flatten())


def test_mismatched_bandwidth_device():
    x = uniform(16).cuda()
    with pytest.raises(ValueError, match="device"):
        FIXED_KDE(x, x.sum(1), torch.tensor(0.2))


def test_monte_carlo_cuda_values_and_parameter_gradients():
    def estimate(device):
        draws = iter([uniform(64, 2), uniform(64, 2, seed=9)])
        p = torch.tensor([0.7, 1.3], dtype=torch.float64, device=device, requires_grad=True)
        result = MC(lambda x: x @ p, lambda n, d: next(draws), 64, 2, device)
        return result, torch.autograd.grad(result.sum(), p)[0]

    for cpu, gpu in zip(estimate("cpu"), estimate("cuda")):
        torch.testing.assert_close(cpu, gpu.cpu())


def test_mismatched_model_output_device():
    with pytest.raises(ValueError, match="device"):
        MC(lambda x: x.sum(1).cpu(), uniform, 16, 3, "cuda")


def test_cuda_scott_bandwidth_gradient_check():
    x = uniform(9, 1).cuda().requires_grad_()
    y = uniform(9, 1, seed=8).flatten().cuda().requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b: AUTO_KDE(a, b, chunk_size=4), (x, y))
