# shapes/formula/__init__.py
import inspect
import pkgutil
import importlib
from pathlib import Path
from .formula_base import FormulaBase

_all_classes = ['FormulaBase']
_exported = {'FormulaBase'}

# Scan subdirectories in deterministic order, loading 'experimental' last so
# modules inside experimental/ can safely import core formulas from this package.
_subpackages = sorted(
    (modname for _, modname, ispkg in pkgutil.iter_modules(__path__) if ispkg),
    key=lambda name: (name == 'experimental', name),
)

for modname in _subpackages:
    subpackage = importlib.import_module(f".{modname}", package=__name__)
    if not getattr(subpackage, "__file__", None):
        continue
    subpath = Path(subpackage.__file__).parent

    submodules = sorted(
        sub_modname
        for _, sub_modname, sub_ispkg in pkgutil.iter_modules([str(subpath)])
        if not sub_ispkg
    )
    for sub_modname in submodules:
        module = importlib.import_module(f".{modname}.{sub_modname}", package=__name__)

        for name, obj in inspect.getmembers(module, inspect.isclass):
            if (
                obj.__module__ == module.__name__
                and issubclass(obj, FormulaBase)
                and obj is not FormulaBase
                and name not in _exported
            ):
                globals()[name] = obj
                _all_classes.append(name)
                _exported.add(name)

__all__ = _all_classes