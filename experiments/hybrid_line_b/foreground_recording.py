"""B-only traditional foreground execution with passive process capture.

Not called by the dashboard or by cache-backed historical experiments.
"""
from pathlib import Path
from .process_records import capture_program_foreground


def run_foreground(image,config,directory,*,foreground_override=None):
    """New opt-in fit entry. Use <new_run>/program/foreground as directory.

    The existing foreground pipeline receives exactly the supplied config.
    Modeling/decomposition network products are not inputs to this function.
    Learned support is rejected: this entry is for traditional fits only.
    """
    if config.foreground_support_model_path is not None:
        raise ValueError('B traditional foreground recorder requires no learned support model')
    from expert_agent.vision.preprocess import preprocess
    from expert_agent.vision.foreground_models import fit_foreground_model_bank
    from expert_agent.vision.foreground_capture import final
    with capture_program_foreground(Path(directory)):
        prep=preprocess(image,config,foreground_override=foreground_override)
        prep,comparison=fit_foreground_model_bank(prep,config)
        final(prep,comparison)
        return prep,comparison
