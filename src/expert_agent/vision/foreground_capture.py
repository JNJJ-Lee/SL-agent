"""Opt-in, copy-only capture of the *actual* foreground fit, never a refit.

No capture is active in the normal pipeline. Context-local storage also keeps
unrelated runs from sharing candidates. Scientific arrays are copied on receipt.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import hashlib
import numpy as np

_active = ContextVar('foreground_capture', default=None)


def array_hash(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode() + str(value.shape).encode() + value.tobytes()).hexdigest()


class Capture:
    def __init__(self):
        self.arrays = {}
        self.candidates = []
        self.metadata = {}
        self.profiles = []

    def array(self, name, value):
        if value is not None:
            self.arrays[name] = np.array(value, copy=True)
            return {'key': name, 'sha256': array_hash(self.arrays[name]),
                    'dtype': str(self.arrays[name].dtype), 'shape': list(self.arrays[name].shape)}
        return None

    def candidate(self, cid, stage, model, residual, **metadata):
        self.candidates.append(dict(candidate_id=cid, attempt_id=cid, stage=stage,
            model=self.array(cid + '_model', model), residual=self.array(cid + '_residual', residual),
            **deepcopy(metadata)))


@contextmanager
def capture_foreground():
    capture = Capture()
    token = _active.set(capture)
    try:
        yield capture
    finally:
        _active.reset(token)


def profile(isolist):
    c = _active.get()
    if c is not None:
        c.profiles.append(dict(isophote_count=len(isolist), valid_positive_isophote_count=sum(
            bool(s.valid and np.isfinite(s.intens) and s.intens > 0 and np.isfinite(s.sma)) for s in isolist)))


def initial(prep):
    c = _active.get()
    if c is not None:
        c.metadata['initial_fit'] = deepcopy(prep.initial_fit_audit)
        c.metadata['initial_profiles'] = deepcopy(c.profiles)
        c.candidate('initial_sma5', 'initial', prep.model if prep.model_success else None,
                    prep.residual if prep.model_success else None, success=prep.model_success,
                    method=prep.model_method, audit=prep.initial_fit_audit,
                    model_center_xy=list(reversed(prep.nucleus_yx)), constraint_group='initial_fit')
        if not prep.model_success:
            c.array('failed_preview_model', prep.model)
            c.array('failed_preview_residual', prep.residual)


def trial(index, attempt, model=None, residual=None):
    c = _active.get()
    if c is not None:
        c.candidate(f'r03_{index}', 'R03', model, residual,
                    success=bool(attempt.get('reconstruction_success')), audit=attempt,
                    constraint_group='r03_fixed_pre_attempt_protection')


def bank(prep, all_candidates, scored, audit):
    c = _active.get()
    if c is None:
        return
    c.metadata['bank_entry'] = dict(model_success=prep.model_success,
        model_method=prep.model_method, nucleus_yx=list(prep.nucleus_yx),
        center_selection=deepcopy(prep.center_selection),
        multistart=deepcopy(prep.initial_ellipse_recovery))
    for name in ('fit_mask', 'source_mask', 'segmentation', 'source_protection_weight',
                 'human_foreground_seed', 'human_fit_exclude', 'human_analysis_exclude'):
        c.array('machine_' + name, getattr(prep, name))
    c.array('bank_entry_model', prep.model)
    c.array('bank_entry_residual', prep.residual)
    for index, candidate in enumerate(all_candidates):
        row = next((r for r in scored if r[2] is candidate), None)
        protected_fit = index < 3 or candidate.method == "photutils_learned_support_isophote"
        c.candidate(f'bank_{index}', 'bank', candidate.model, candidate.residual,
            success=bool(candidate.success), method=candidate.method,
            flags=candidate.flags, fit_diagnostics=candidate.fit_diagnostics,
            quality=row[3] if row else None, selection_score=row[0] if row and np.isfinite(row[0]) else None,
            competition_eligible=row is not None,
            exclusion_reason=None if row else 'initial_fit_not_eligible_under_existing_boundary_or_manual_policy',
            constraint_group='protected_bank' if protected_fit else 'pre_boundary_initial_fit',
            model_center_xy=(list(prep.center_selection.get('selected_centroid_xy', list(reversed(prep.nucleus_yx))))
                             if protected_fit else list(reversed(prep.nucleus_yx))),
            array_role='actual_fit' if candidate.success else 'failed_attempt_or_retained_preview_only')


def final(prep, comparison):
    c = _active.get()
    if c is not None:
        c.metadata.update(bank=deepcopy(prep.foreground_fit_candidates),
            final_model_success=bool(prep.model_success), final_model_method=prep.model_method,
            flags=list(prep.flags), center_selection=deepcopy(prep.center_selection),
            nucleus_yx=list(prep.nucleus_yx), comparison_method=comparison.method,
            comparison_success=bool(comparison.success))
        for name, value in dict(data=prep.image.data, rms=prep.image.rms, psf=prep.image.psf,
                model=prep.model, residual=prep.residual, residual_snr=prep.residual_snr,
                comparison_model=comparison.model, comparison_residual=comparison.residual).items():
            c.array(name, value)
