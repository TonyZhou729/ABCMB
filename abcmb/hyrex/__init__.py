import importlib
import sys
import warnings

from ..utils.deprecation import _REGISTRY

for _name in ("array_with_padding", "helium", "hydrogen", "hyrex", "recomb_functions"):
    globals()[_name] = sys.modules[f"{__name__}.{_name}"] = importlib.import_module(f"hyrex.{_name}")

warnings.warn("abcmb.hyrex is deprecated since ABCMB 1.0.0 and will be removed in 1.2.0. "
              "Use hyrex (pip install hyrexy) instead.", FutureWarning, stacklevel=2)
_REGISTRY.append(("abcmb.hyrex", "1.2.0"))