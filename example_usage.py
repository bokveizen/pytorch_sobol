"""
Example usage of PyTorch Sobol sensitivity analysis methods
"""
import torch
from pytorch_sobol import (
    compute_first_order_sobol_algorithm1,
    compute_first_order_sobol_algorithm2,
    compute_first_order_sobol_jia_taflanidis,
    compute_first_order_sobol_jia_taflanidis_v2,
    compute_first_order_sobol_monte_carlo
)


def ishigami_function(X: torch.Tensor, a: float = 7.0, b: float = 0.1) -> torch.Tensor:
    """
    Ishigami function - a common test function for sensitivity analysis
    
    f(x1, x2, x3) = sin(x1) + a * sin(x2)^2 + b * x3^4 * sin(x1)
    
    Analytical first-order Sobol indices (for a=7, b=0.1):
    S1 ≈ 0.3139
    S2 ≈ 0.4424
    S3 ≈ 0.0
    """
    x1 = X[:, 0]
    x2 = X[:, 1]
    x3 = X[:, 2]
    return torch.sin(x1) + a * torch.sin(x2) ** 2 + b * x3 ** 4 * torch.sin(x1)


def example_with_existing_samples():
    """Example using binned and revised KDE estimators with pre-generated samples"""
    print("=" * 70)
    print("Example 1: Using existing samples (balanced bins and revised KDE)")
    print("=" * 70)
    
    # Generate samples from uniform distribution [-π, π]
    n = 4096
    d = 3
    torch.manual_seed(42)
    X = torch.rand(n, d, dtype=torch.float64) * 2 * torch.pi - torch.pi
    Y = ishigami_function(X)
    
    print(f"\nGenerated {n} samples of Ishigami function")
    print(f"True first-order Sobol indices: S1 ≈ 0.3139, S2 ≈ 0.4424, S3 ≈ 0.0\n")
    
    # Algorithm 1: Stratified conditional means
    M = 50  # Number of bins
    S1 = compute_first_order_sobol_algorithm1(X, Y, M)
    print(f"Algorithm 1 (Stratified means, M={M}):")
    for i in range(d):
        print(f"  S{i+1} = {S1[i]:.4f}")
    
    # Algorithm 2: Stratified conditional variance
    S2 = compute_first_order_sobol_algorithm2(X, Y, M)
    print(f"\nAlgorithm 2 (Stratified variance, M={M}):")
    for i in range(d):
        print(f"  S{i+1} = {S2[i]:.4f}")
    
    # Revised KDE with a fixed bandwidth suited to the Ishigami benchmark
    S3 = compute_first_order_sobol_jia_taflanidis(X, Y, bandwidth=0.1)
    print(f"\nRevised KDE (fixed bandwidth=0.1):")
    for i in range(d):
        print(f"  S{i+1} = {S3[i]:.4f}")
    
    # Scott's density bandwidth can oversmooth conditional means
    S4 = compute_first_order_sobol_jia_taflanidis_v2(X, Y)
    print(f"\nRevised KDE (Scott bandwidth; may oversmooth):")
    for i in range(d):
        print(f"  S{i+1} = {S4[i]:.4f}")


def example_monte_carlo():
    """Example using standard Monte Carlo method with a sampler"""
    print("\n" + "=" * 70)
    print("Example 2: Standard Monte Carlo method (requires sampler)")
    print("=" * 70)
    
    # Define the model
    def model(X):
        return ishigami_function(X)
    
    # Define a sampler that generates uniform samples in [-π, π]
    def uniform_sampler(n_samples, n_dims):
        return torch.rand(n_samples, n_dims, dtype=torch.float64) * 2 * torch.pi - torch.pi
    
    # Compute Sobol indices
    n_samples = 5000
    d = 3
    torch.manual_seed(42)
    
    print(f"\nUsing {n_samples} samples per matrix (total: {n_samples * (d + 2)} model evaluations)")
    print(f"True first-order Sobol indices: S1 ≈ 0.3139, S2 ≈ 0.4424, S3 ≈ 0.0\n")
    
    S_mc = compute_first_order_sobol_monte_carlo(
        model=model,
        sampler=uniform_sampler,
        n_samples=n_samples,
        d=d,
        device='cpu'
    )
    
    print(f"Monte Carlo method (Saltelli):")
    for i in range(d):
        print(f"  S{i+1} = {S_mc[i]:.4f}")


def example_with_cuda():
    """Example showing GPU acceleration (if available)"""
    if not torch.cuda.is_available():
        print("\n" + "=" * 70)
        print("Example 3: GPU acceleration - SKIPPED (CUDA not available)")
        print("=" * 70)
        return
    
    print("\n" + "=" * 70)
    print("Example 3: GPU acceleration with CUDA")
    print("=" * 70)
    
    # Generate samples on GPU
    n = 10000
    d = 3
    device = 'cuda'
    torch.manual_seed(42)
    X = (torch.rand(n, d, device=device) * 2 * torch.pi - torch.pi)
    Y = ishigami_function(X)
    
    print(f"\nRunning on GPU with {n} samples")
    
    # Algorithm 1 on GPU
    M = 50
    S1 = compute_first_order_sobol_algorithm1(X, Y, M)
    print(f"\nAlgorithm 1 (GPU):")
    for i in range(d):
        print(f"  S{i+1} = {S1[i]:.4f}")
    
    # Monte Carlo on GPU
    def model(X):
        return ishigami_function(X)
    
    def uniform_sampler(n_samples, n_dims):
        return torch.rand(n_samples, n_dims, device=device) * 2 * torch.pi - torch.pi
    
    S_mc = compute_first_order_sobol_monte_carlo(
        model=model,
        sampler=uniform_sampler,
        n_samples=2000,
        d=d,
        device=device
    )
    
    print(f"\nMonte Carlo method (GPU):")
    for i in range(d):
        print(f"  S{i+1} = {S_mc[i]:.4f}")


if __name__ == "__main__":
    example_with_existing_samples()
    example_monte_carlo()
    example_with_cuda()
    
    print("\n" + "=" * 70)
    print("All examples completed!")
    print("=" * 70)

