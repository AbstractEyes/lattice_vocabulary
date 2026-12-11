"""Type stub for geovocab2.shapes.factory."""

from .factory_base import FactoryBase as FactoryBase
from .cantor_route_factory import (
    CantorRouteFactory as CantorRouteFactory,
    RouteMode as RouteMode,
    SimplexConfig as SimplexConfig,
)
from .fractal_factory import (
    FractalFactory as FractalFactory,
    FractalMode as FractalMode,
    FRACTAL_REGIONS as FRACTAL_REGIONS,
)
from .legacy_factory import LegacyFactory as LegacyFactory
from .shape_factory import SimpleShapeFactory as SimpleShapeFactory
from .simplex_factory import SimplexFactory as SimplexFactory

__all__: list[str]
