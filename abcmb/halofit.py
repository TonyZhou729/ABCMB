  import sys
  import warnings

  from .external import halofit as _halofit
  from .utils.deprecation import _REGISTRY

  warnings.warn("abcmb.halofit is deprecated since ABCMB 1.0.0 and will be removed in 1.2.0. "
                "Use abcmb.external.halofit instead.", FutureWarning, stacklevel=2)
  _REGISTRY.append(("abcmb.halofit", "1.2.0"))
  sys.modules[__name__] = _halofit