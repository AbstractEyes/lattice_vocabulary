"""
Fusion & Multimodal Composition Exports
"""

from .composition_base import (
    CompositionBase,
    TokenTensorCompositor,
    CardinalAxesCompositor,
    CharacterCompositor,
    HashCompositor,
)
from .lexical_simplex_synthesizer import LexicalSimplexSynthesizer
from .wordnet_synthesizer import WordNetSynthesizer

__all__ = [
    "CompositionBase",
    "TokenTensorCompositor",
    "CardinalAxesCompositor",
    "CharacterCompositor",
    "HashCompositor",
    "LexicalSimplexSynthesizer",
    "WordNetSynthesizer",
]
