"""Structures: ordered collections of layers, plus ready-made designs."""

from .base import Structure
from .stacks import (
    between_polarizers,
    circular_polarizer_sheet,
    crossed_polarizers,
    lyot_filter,
    parallel_polarizers,
    solc_fan,
    solc_folded,
)

__all__ = [
    "between_polarizers", "circular_polarizer_sheet", "crossed_polarizers", "lyot_filter",
    "parallel_polarizers", "solc_fan", "solc_folded", "Structure",
]
