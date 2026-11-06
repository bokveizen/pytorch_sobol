"""Compare dense and checkpointed KDE: python -m benchmarks.benchmark_kde.

CUDA peak allocations exclude preallocated inputs. CPU timings are available,
but allocator peak measurements require CUDA. This is an informational benchmark,
not a hardware-dependent CI assertion.
"""

import argparse
import csv
import gc
import sys
import time

import torch

from pytorch_sobol import compute_first_order_sobol_jia_taflanidis_v2


def dense(x, y):
    centered = y - y.mean()
    scores = []
    for column in x.T:
        bandwidth = len(x) ** (-0.2) * column.std()
        kernel = torch.exp(-0.5 * ((column[:, None] - column[None, :]) / bandwidth).square())
        means = (kernel @ centered) / kernel.sum(dim=1)
        scores.append(means.var(unbiased=False) / centered.var(unbiased=False))
    return torch.stack(scores)


def measure(n, device, chunk_size, implementation, backward):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    generator = torch.Generator().manual_seed(42)
    x = torch.rand(n, 2, generator=generator, dtype=torch.float32).to(device).requires_grad_(backward)
    y = (x[:, 0] + 2 * x[:, 1]).detach().requires_grad_(backward)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    if device.type == "cuda":
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.set_grad_enabled(backward):
        result = dense(x, y) if implementation == "dense" else compute_first_order_sobol_jia_taflanidis_v2(
            x, y, chunk_size=chunk_size
        )
    sync()
    forward_ms = (time.perf_counter() - start) * 1000
    forward_peak = (torch.cuda.max_memory_allocated(device) - baseline) / 2**20 if device.type == "cuda" else None
    start = time.perf_counter()
    if backward:
        result.sum().backward()
        sync()
    backward_ms = (time.perf_counter() - start) * 1000 if backward else None
    total_peak = (torch.cuda.max_memory_allocated(device) - baseline) / 2**20 if device.type == "cuda" else None
    if not torch.isfinite(result).all() or (backward and not (
        torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()
    )):
        raise RuntimeError("Nonfinite benchmark result or gradient")
    return [device.type, n, implementation, backward, forward_ms, backward_ms, forward_peak, total_peak]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--backward", action="store_true")
    args = parser.parse_args()
    if min(args.sizes) < 2 or args.chunk_size < 1:
        parser.error("sizes must be >= 2 and chunk size must be positive")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    print(f"PyTorch {torch.__version__}; device={device}; chunk_size={args.chunk_size}", file=sys.stderr)
    if device.type == "cuda":
        print(torch.cuda.get_device_name(device), file=sys.stderr)
        with torch.cuda.device(device):
            torch.cuda.init()
    # Warm up imports, kernels, and checkpoint initialization outside measurements.
    for implementation in ("dense", "chunked"):
        measure(32, device, args.chunk_size, implementation, args.backward)
    writer = csv.writer(sys.stdout)
    writer.writerow(["device", "n", "implementation", "backward", "forward_ms", "backward_ms", "forward_peak_mib", "total_peak_mib"])
    for n in args.sizes:
        for implementation in ("dense", "chunked"):
            writer.writerow(measure(n, device, args.chunk_size, implementation, args.backward))


if __name__ == "__main__":
    main()
