"""dcboot: drug- and cell-clustered bootstrap, Holm correction and power analysis for drug response benchmarks."""
from .core import two_way_weights, compare, compare_pooled, holm, power_grid, drugs_needed, variance_decomposition, Z80
__version__ = "0.2.0"
__all__ = ["two_way_weights", "compare", "compare_pooled", "holm", "power_grid", "drugs_needed", "variance_decomposition", "Z80", "__version__"]
