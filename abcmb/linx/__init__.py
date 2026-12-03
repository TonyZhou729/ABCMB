import importlib
import sys
import warnings

from ..utils.deprecation import _REGISTRY

for _name in ("abundances", "background", "const", "nuclear", "reactions",
              "special_funcs", "thermo", "weak_rates"):
    globals()[_name] = sys.modules[f"{__name__}.{_name}"] = importlib.import_module(f"linx.{_name}")

warnings.warn("abcmb.linx is deprecated since ABCMB 1.0.0 and will be removed in 1.2.0. "
              "Use linx (pip install linx-bbn) instead.", FutureWarning, stacklevel=2)
_REGISTRY.append(("abcmb.linx", "1.2.0"))