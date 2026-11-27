"""Short names for the answer metrics: `metrics.f1`, `metrics.em`, `metrics.contains`."""
from .eval.metrics import contains_answer as contains
from .eval.metrics import exact_match as em
from .eval.metrics import f1_score as f1

__all__ = ["f1", "em", "contains"]
