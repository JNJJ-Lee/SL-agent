__all__ = ["VisionPipeline"]


def __getattr__(name):
    # Native read-only tools do not need the FITS/WCS discovery pipeline.
    if name == "VisionPipeline":
        from .pipeline import VisionPipeline
        globals()[name] = VisionPipeline
        return VisionPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
