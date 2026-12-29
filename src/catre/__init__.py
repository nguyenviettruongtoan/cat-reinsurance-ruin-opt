"""cat-reinsurance-ruin-opt: Heavy-tailed catastrophe ruin & optimal reinsurance engine."""

from .backend import CPP_AVAILABLE, active_backend

__version__ = "1.0.0"
__all__ = ["CPP_AVAILABLE", "active_backend", "__version__"]
