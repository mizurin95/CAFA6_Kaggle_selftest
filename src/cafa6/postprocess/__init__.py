"""Post-processor: Prediction propagation and the per-protein term limit (ticket 05)."""
from .propagation import ANCESTOR_POLICIES, PostprocessConfig, postprocess

__all__ = ["ANCESTOR_POLICIES", "PostprocessConfig", "postprocess"]
