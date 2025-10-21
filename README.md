# PyTorch Sobol Sensitivity Analysis

A collection of PyTorch implementations for computing first-order Sobol sensitivity indices. All methods support GPU acceleration and gradient computation.

## Features

- **Pure PyTorch implementation** - supports GPU acceleration and automatic differentiation
- **Multiple methods** - 5 different algorithms for computing Sobol indices
- **Flexible interface** - works with existing samples or can generate new samples
- **Well-documented** - clear docstrings and usage examples

## Available Methods

### 1. Li & Mahadevan (2016) - Algorithm 1: Stratified Conditional Means

```python
compute_first_order_sobol_algorithm1(X, Y, M)
```

Estimates Sobol indices by stratifying samples and computing variance of conditional means.

### 2. Li & Mahadevan (2016) -Algorithm 2: Stratified Conditional Variance

```python
compute_first_order_sobol_algorithm2(X, Y, M)
```

Estimates Sobol indices by computing expected conditional variance.

### 3. Jia & Taflanidis (2016) - Fixed Bandwidth

```python
compute_first_order_sobol_jia_taflanidis(X, Y, bandwidth=0.2)
```

Uses kernel density estimation to compute density ratios.

### 4. Jia & Taflanidis (2016) - Automatic Bandwidth

```python
compute_first_order_sobol_jia_taflanidis_v2(X, Y)
```

Same as above but uses Scott's rule for automatic bandwidth selection.

### 5. Saltelli et al. (2002) - Standard Monte Carlo

```python
compute_first_order_sobol_monte_carlo(model, sampler, n_samples, d, device)
```

Classical Monte Carlo method using the Saltelli sampling scheme.

## Usage Examples

### Basic Usage with Existing Samples

```python
import torch
from methods import compute_first_order_sobol_algorithm1

# Your data
X = torch.rand(1000, 5)  # 1000 samples, 5 dimensions
Y = your_model(X)         # Model outputs

# Compute Sobol indices
M = 50  # Number of bins
S = compute_first_order_sobol_algorithm1(X, Y, M)

print("First-order Sobol indices:", S)
```

### Monte Carlo Method with Sampler

```python
import torch
from methods import compute_first_order_sobol_monte_carlo

# Define your model
def model(X):
    return torch.sum(X**2, dim=1)  # Example function

# Define a sampler (e.g., uniform distribution)
def sampler(n_samples, n_dims):
    return torch.rand(n_samples, n_dims)

# Compute Sobol indices
S = compute_first_order_sobol_monte_carlo(
    model=model,
    sampler=sampler,
    n_samples=5000,
    d=5,  # Number of input dimensions
    device='cpu'
)

print("First-order Sobol indices:", S)
```

### GPU Acceleration

```python
import torch
from methods import compute_first_order_sobol_algorithm1

# Move data to GPU
X = torch.rand(10000, 10, device='cuda')
Y = your_model(X)

# Compute on GPU
S = compute_first_order_sobol_algorithm1(X, Y, M=50)
```

## Installation

Requires:

- Python 3.7+
- PyTorch 1.9+

```bash
pip install torch
```

## Running Examples

```bash
python example_usage.py
```

This will run examples using the Ishigami function, a standard benchmark for sensitivity analysis.

## References

1. **Li & Mahadevan (2016) - Algorithms 1 & 2:** Li, Chenzhao, and Sankaran Mahadevan. "An efficient modularized sample-based method to estimate the first-order Sobol׳ index." _Reliability Engineering & System Safety_ 153 (2016): 110-121.
2. **Jia & Taflanidis (2016):** Jia, Gaofeng, and Alexandros A. Taflanidis. "Efficient evaluation of Sobol' indices utilizing samples from an auxiliary probability density function." _Journal of Engineering Mechanics_ 142.5 (2016): 04016012.
3. **Saltelli et al. (2002):** Saltelli, Andrea. "Making best use of model evaluations to compute sensitivity indices." _Computer Physics Communications_ 145.2 (2002): 280-297.
