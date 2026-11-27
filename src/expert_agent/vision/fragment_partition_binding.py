"""Required publication/replay guard for fitted direct-fragment models."""


def validate_model_binding(model_document, run_signature, initial_sources, current_sources):
    if model_document.get('source_signature') != run_signature:
        raise ValueError('Fragment model run signature mismatch')
    actual=model_document.get('model_sources',initial_sources)
    if actual != initial_sources or current_sources != initial_sources:
        raise ValueError('Fragment model source changed from initial training implementation')
    return True
