import torch
from torch import Tensor
from typing import Callable, Optional

def compute_first_order_sobol_algorithm1(X: Tensor, Y: Tensor, M: int) -> Tensor:
    """
    Algorithm 1: Stratified conditional means method
    
    Args:
        X: Input samples of shape (n, d)
        Y: Output samples of shape (n,) or (n, 1)
        M: Number of bins for stratification
        
    Returns:
        S: First-order Sobol indices of shape (d,)
    """
    Y = Y.flatten()
    n, d = X.shape
    device = X.device
    S = torch.zeros(d, device=device)
    total_var = torch.var(Y, unbiased=True)
    
    for i in range(d):
        x_i = X[:, i]
        sorted_idx = torch.argsort(x_i)
        sorted_y = Y[sorted_idx]
        bin_size = n // M
        means = []
        for m in range(M):
            start = m * bin_size
            end = (m + 1) * bin_size if m < M - 1 else n
            y_bin = sorted_y[start:end]
            if len(y_bin) > 0:
                means.append(torch.mean(y_bin))
        if len(means) > 1:
            means_tensor = torch.stack(means)
            var_of_means = torch.var(means_tensor, unbiased=True)
            S[i] = var_of_means / total_var
        else:
            S[i] = float('nan')
    return S

def compute_first_order_sobol_algorithm2(X: Tensor, Y: Tensor, M: int) -> Tensor:
    """
    Algorithm 2: Stratified conditional variance method
    
    Args:
        X: Input samples of shape (n, d)
        Y: Output samples of shape (n,) or (n, 1)
        M: Number of bins for stratification
        
    Returns:
        S: First-order Sobol indices of shape (d,)
    """
    Y = Y.flatten()
    n, d = X.shape
    device = X.device
    S = torch.zeros(d, device=device)
    total_var = torch.var(Y, unbiased=True)
    
    for i in range(d):
        x_i = X[:, i]
        sorted_idx = torch.argsort(x_i)
        sorted_y = Y[sorted_idx]
        bin_size = n // M
        var_list = []
        for m in range(M):
            start = m * bin_size
            end = (m + 1) * bin_size if m < M - 1 else n
            y_bin = sorted_y[start:end]
            if len(y_bin) > 1:
                var_bin = torch.var(y_bin, unbiased=True)
                var_list.append(var_bin)
        if var_list:
            var_tensor = torch.stack(var_list)
            E_var_given_Xi = torch.mean(var_tensor)
            S[i] = 1 - (E_var_given_Xi / total_var)
        else:
            S[i] = float('nan')
    return S

def _gaussian_kde(x_eval: Tensor, x_data: Tensor, bandwidth: float, weights: Optional[Tensor] = None) -> Tensor:
    """
    Helper function: Gaussian KDE in PyTorch
    
    Args:
        x_eval: Points to evaluate density at, shape (n_eval, 1)
        x_data: Training data points, shape (n_data, 1)
        bandwidth: KDE bandwidth
        weights: Optional sample weights, shape (n_data,)
        
    Returns:
        Density estimates at x_eval, shape (n_eval,)
    """
    if weights is None:
        weights = torch.ones(x_data.shape[0], device=x_data.device) / x_data.shape[0]
    else:
        weights = weights / (torch.sum(weights) + 1e-12)
    
    # Compute Gaussian kernel: K(u) = (1/sqrt(2*pi)) * exp(-0.5 * u^2)
    # where u = (x_eval - x_data) / bandwidth
    diff = x_eval - x_data.T  # shape: (n_eval, n_data)
    u = diff / bandwidth
    kernel_values = torch.exp(-0.5 * u ** 2) / torch.sqrt(torch.tensor(2.0 * torch.pi, device=x_eval.device))
    
    # Weighted sum of kernels
    density = torch.sum(weights * kernel_values, dim=1) / bandwidth
    return density


def compute_first_order_sobol_jia_taflanidis(X: Tensor, Y: Tensor, bandwidth: float = 0.2) -> Tensor:
    """
    Jia & Taflanidis (2016): Auxiliary PDF method using KDE
    
    Args:
        X: Input samples of shape (n, d)
        Y: Output samples of shape (n,) or (n, 1)
        bandwidth: KDE bandwidth
        
    Returns:
        S: First-order Sobol indices of shape (d,)
    """
    Y = Y.flatten()
    n, d = X.shape
    device = X.device
    
    # Shift Y to be positive if needed
    if torch.any(Y < 0):
        Y = Y - torch.min(Y) + 1e-8

    mu_h = torch.mean(Y)
    var_h = torch.var(Y, unbiased=True)
    weights = Y / (torch.sum(Y) + 1e-12)
    S = torch.zeros(d, device=device)

    for i in range(d):
        xi = X[:, i].reshape(-1, 1)

        # KDE under original distribution
        p_xi = _gaussian_kde(xi, xi, bandwidth)

        # KDE under auxiliary distribution (weighted by output)
        pi_xi = _gaussian_kde(xi, xi, bandwidth, weights)

        # Density ratio squared
        ratio = pi_xi / (p_xi + 1e-12)
        Di_hat = torch.mean(ratio ** 2)

        # Sobol index formula
        S[i] = (mu_h ** 2 / var_h) * (Di_hat - 1)

    return S

def compute_first_order_sobol_jia_taflanidis_v2(X: Tensor, Y: Tensor) -> Tensor:
    """
    Jia & Taflanidis (2016) with automatic bandwidth selection using Scott's rule.
    
    Args:
        X: Input samples of shape (n, d)
        Y: Output samples of shape (n,) or (n, 1)
        
    Returns:
        S: First-order Sobol indices of shape (d,)
    """
    Y = Y.flatten()
    n, d = X.shape
    device = X.device
    
    # Shift Y to be positive if needed
    if torch.any(Y < 0):
        Y = Y - torch.min(Y) + 1e-8

    mu_h = torch.mean(Y)
    var_h = torch.var(Y, unbiased=True)
    weights = Y / (torch.sum(Y) + 1e-12)
    S = torch.zeros(d, device=device)

    for i in range(d):
        xi = X[:, i].reshape(-1, 1)
        
        # --- Automatic Bandwidth Selection (Scott's Rule) ---
        # The 'd' in Scott's rule is the dimensionality of the data for the KDE, which is 1 here.
        bandwidth = n**(-1./(1 + 4)) * torch.std(xi, unbiased=True)
        # ---------------------------------------------------

        # KDE under original distribution
        p_xi = _gaussian_kde(xi, xi, bandwidth.item())

        # KDE under auxiliary distribution (weighted by output)
        pi_xi = _gaussian_kde(xi, xi, bandwidth.item(), weights)

        # Density ratio squared
        ratio = pi_xi / (p_xi + 1e-12)
        Di_hat = torch.mean(ratio ** 2)

        # Sobol index formula
        S[i] = (mu_h ** 2 / var_h) * (Di_hat - 1)

    return S


def compute_first_order_sobol_monte_carlo(
    model: Callable[[Tensor], Tensor],
    sampler: Callable[[int, int], Tensor],
    n_samples: int,
    d: int,
    device: Optional[str] = None
) -> Tensor:
    """
    Standard Monte Carlo method for computing first-order Sobol indices.
    
    This method requires the ability to sample from the input distribution.
    It uses the Saltelli sampling scheme: for each input dimension, we generate
    two independent sample matrices and compute variance-based sensitivity indices.
    
    Args:
        model: Function that takes input X of shape (n, d) and returns Y of shape (n,) or (n, 1)
        sampler: Function that takes (n_samples, n_dims) and returns samples of shape (n_samples, n_dims)
        n_samples: Number of Monte Carlo samples (total samples will be n_samples * (d + 2))
        d: Number of input dimensions
        device: Device to use ('cpu', 'cuda', etc.). If None, uses CPU.
        
    Returns:
        S: First-order Sobol indices of shape (d,)
        
    Reference:
        Saltelli, A. (2002). Making best use of model evaluations to compute sensitivity indices.
        Computer Physics Communications, 145(2), 280-297.
    """
    if device is None:
        device = 'cpu'
    
    # Generate two independent sample matrices A and B
    A = sampler(n_samples, d).to(device)  # shape: (n_samples, d)
    B = sampler(n_samples, d).to(device)  # shape: (n_samples, d)
    
    # Evaluate model on A and B
    f_A = model(A).flatten()  # shape: (n_samples,)
    f_B = model(B).flatten()  # shape: (n_samples,)
    
    # Compute base statistics
    mean_A = torch.mean(f_A)
    mean_B = torch.mean(f_B)
    total_var = torch.var(torch.cat([f_A, f_B]), unbiased=True)  # Total variance using both samples
    
    S = torch.zeros(d, device=device)
    
    for i in range(d):
        # Create matrix A_B^i: copy of A with dimension i from B
        # This measures the effect of varying x_i while keeping other dimensions fixed at A values
        A_B_i = A.clone()
        A_B_i[:, i] = B[:, i]
        
        # Evaluate model on A_B^i
        f_A_B_i = model(A_B_i).flatten()  # shape: (n_samples,)
        
        # Compute first-order Sobol index using the covariance formula:
        # S_i = Cov(f(B), f(A_B^i)) / Var(f)
        # where A_B^i differs from A only in the i-th dimension (taken from B)
        cov = torch.mean(f_B * f_A_B_i) - mean_B * mean_A
        S[i] = cov / (total_var + 1e-12)
    
    return S