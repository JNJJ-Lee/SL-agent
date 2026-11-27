"""Operational selected/not-selected targets, authorized 2026-10-24.

Outside a substantially complete hand mask means 'not requested for selection',
not physical background or confirmed non-lens. Preserve the feature cache's
original partial-label protocol; this is a separately versioned policy.
"""
import numpy as np
from scipy import ndimage as ndi

def complete_targets(protection,ignore,boundary_tolerance=2.):
    p=np.asarray(protection,bool);ignored=np.asarray(ignore,bool)
    if p.shape!=ignored.shape:raise ValueError('Target and ignore shapes differ')
    y=np.full(p.shape,-1,np.int8)
    outside=(ndi.distance_transform_edt(~p)>boundary_tolerance) if p.any() else ~p
    y[outside&~ignored]=0
    y[p&~ignored]=1
    return y
