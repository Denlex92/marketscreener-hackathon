"""Public entry points for the decision layer. No trading actions."""

from src.extended.fusion import RuleFusion, features_from_outputs
from src.extended.decision import decision_labels

__all__ = ["RuleFusion", "features_from_outputs", "decision_labels"]
