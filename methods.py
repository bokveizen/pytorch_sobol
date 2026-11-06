"""Compatibility imports; new code can import directly from :mod:`pytorch_sobol`."""

from pytorch_sobol import (
    compute_first_order_sobol_algorithm1,
    compute_first_order_sobol_algorithm2,
    compute_first_order_sobol_jia_taflanidis,
    compute_first_order_sobol_jia_taflanidis_v2,
    compute_first_order_sobol_monte_carlo,
)

__all__ = [
    "compute_first_order_sobol_algorithm1",
    "compute_first_order_sobol_algorithm2",
    "compute_first_order_sobol_jia_taflanidis",
    "compute_first_order_sobol_jia_taflanidis_v2",
    "compute_first_order_sobol_monte_carlo",
]
