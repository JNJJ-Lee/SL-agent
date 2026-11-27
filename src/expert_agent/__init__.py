"""Evidence-first expert agent for strong gravitational lens inspection."""

from .core.state import ExpertState
from .core.workflow import ExpertWorkflow

__version__ = "0.30.0"

__all__ = ["ExpertState", "ExpertWorkflow", "VisionPipeline"]


def __getattr__(name):
    # Backend rule/replay tools need no native image or WCS dependencies.
    # Preserve the public vision API, loading it only when explicitly requested.
    if name == "VisionPipeline":
        from .vision import VisionPipeline
        globals()[name] = VisionPipeline
        return VisionPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
