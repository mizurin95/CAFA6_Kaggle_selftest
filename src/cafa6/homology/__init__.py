"""Homology transfer with DIAMOND (ticket 08)."""
from .aggregate import AGGREGATIONS, aggregate_hits
from .diamond import DiamondSearcher
from .predictor import HomologyPredictor

__all__ = ["AGGREGATIONS", "DiamondSearcher", "HomologyPredictor", "aggregate_hits"]
