"""
Alias namespace: geovocab2.train → geofractal

If the geofractal system is installed, this namespace becomes a
full transparent alias to the geofractal package.

If geofractal is not installed, this module provides a safe
fallback stub with a clear warning directing users to the new repo.
"""

import warnings
import types

_PROTECTED_ATTRS = frozenset({
    "__name__",
    "__doc__",
    "__package__",
    "__loader__",
    "__spec__",
    "__path__",
    "__file__",
    "__cached__",
    "__builtins__",
})

try:
    # Try resolving actual geofractal package
    import geofractal as _gf

    # --- ALIAS MODE ACTIVE ---
    # Mirror geofractal's public namespace into geovocab2.train while preserving
    # geovocab2.train's own package metadata (__path__, __package__, __spec__, etc.)
    # so `import geovocab2.train.<submodule>` continues to resolve cleanly.
    for _k, _v in _gf.__dict__.items():
        if _k not in _PROTECTED_ATTRS and not _k.startswith("__"):
            globals()[_k] = _v

    available = True
    __all__ = list(
        getattr(
            _gf,
            "__all__",
            [k for k in _gf.__dict__.keys() if not k.startswith("_")],
        )
    )

except ImportError:
    # --- FALLBACK/STUB MODE ---
    warnings.warn(
        "\n"
        "⚠️  The `geovocab2.train` module has moved!\n"
        "   The new model system lives in the 'geofractal' package.\n"
        "\n"
        "   Install it with:\n"
        "       pip install geofractal\n"
        "\n"
        "   Repo:\n"
        "       https://github.com/AbstractEyes/geofractal\n",
        category=ImportWarning,
        stacklevel=2,
    )

    def _stub_error(*args, **kwargs):
        raise ModuleNotFoundError(
            "The `geovocab2.train` module is no longer part of geovocab2.\n"
            "Install geofractal to access model, fractal, and training code:\n"
            "    pip install geofractal\n"
        )

    error = _stub_error
    available = False
    __all__ = ["error", "available"]
