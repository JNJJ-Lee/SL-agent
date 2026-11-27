"""One packaged visual configuration for normal CLI/UI/Agent execution."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from .config import VisionConfig

PROFILE_PATH=Path(__file__).resolve().parents[1]/'models'/'current_visual.json'


def current_vision_config(*, experimental_foreground_pool: bool = False, **overrides) -> VisionConfig:
    if overrides.get('band','VIS')!='VIS':
        if experimental_foreground_pool:
            raise ValueError("The experimental foreground pool requires VIS")
        values=dict(foreground_support_model_path=None,sep_extraction_backend='isolated_seeded')
        values.update(overrides)
        return VisionConfig(**values)
    profile=json.loads(PROFILE_PATH.read_text(encoding='utf-8'))
    filename=profile['model_file']
    if Path(filename).name!=filename:
        raise ValueError('Current visual model must be a packaged filename')
    path=PROFILE_PATH.parent/filename
    if hashlib.sha256(path.read_bytes()).hexdigest()!=profile['model_sha256']:
        raise ValueError('Current visual model checksum mismatch')
    values=dict(foreground_support_model_path=str(path),sep_extraction_backend='isolated_seeded')
    if profile.get('structure_model_file'):
        filename=profile['structure_model_file']
        if Path(filename).name!=filename:raise ValueError('Current structure model must be a packaged filename')
        structure_path=PROFILE_PATH.parent/filename
        if hashlib.sha256(structure_path.read_bytes()).hexdigest()!=profile['structure_model_sha256']:
            raise ValueError('Current structure model checksum mismatch')
        values['structure_support_model_path']=str(structure_path)
    if profile.get('structure_pixel_model_file'):
        filename=profile['structure_pixel_model_file']
        if Path(filename).name!=filename:raise ValueError('Current pixel model must be a packaged filename')
        pixel_path=PROFILE_PATH.parent/filename
        if hashlib.sha256(pixel_path.read_bytes()).hexdigest()!=profile['structure_pixel_model_sha256']:
            raise ValueError('Current pixel model checksum mismatch')
        values['structure_pixel_model_path']=str(pixel_path)
    if profile.get('structure_boundary_policy_file'):
        filename=profile['structure_boundary_policy_file']
        if Path(filename).name!=filename:raise ValueError('Boundary policy must be a packaged filename')
        boundary_path=PROFILE_PATH.parent/filename
        if hashlib.sha256(boundary_path.read_bytes()).hexdigest()!=profile['structure_boundary_policy_sha256']:
            raise ValueError('Current boundary policy checksum mismatch')
        from ..vision.structure_boundary import load_policy
        load_policy(boundary_path)
        values['structure_boundary_policy_path']=str(boundary_path)
    if experimental_foreground_pool:
        preference = PROFILE_PATH.parent / "foreground_preference_pilot_20261114.json"
        expected = "bcd10fd8d053e5a2decef835341ccd1e065ae612628be8330f8284e7738b35df"
        if hashlib.sha256(preference.read_bytes()).hexdigest() != expected:
            raise ValueError("Foreground preference model checksum mismatch")
        values.update(enable_foreground_candidate_pool=True, foreground_preference_model_path=str(preference))
    values.update(overrides)
    return VisionConfig(**values)
