"""
Grid signal generators (synthetic).
- flow_traced_intensity: smooth diurnal curve (gCO2/kWh)
- marginal_intensity: can be negatively correlated w.r.t. flow_traced
"""
from __future__ import annotations
import numpy as np

def flow_traced_intensity(T:int, dt:float, base:float=350.0, amp:float=120.0, phase:float=0.0, noise:float=10.0, seed:int=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, T*dt, dt)
    diurnal = base + amp*np.sin(2*np.pi*(t/86400.0)+phase)
    return diurnal + rng.normal(0.0, noise, size=len(t))

def marginal_intensity(flow:np.ndarray, negate_corr:bool=True, amp_scale:float=1.0, noise:float=15.0, seed:int=1):
    rng = np.random.default_rng(seed)
    # start as scaled/shifted version
    m = flow.copy().astype(float)
    m = (m - m.mean()) * ( -1.0 if negate_corr else 1.0) * amp_scale + m.mean()
    m = m + rng.normal(0.0, noise, size=len(m))
    return m

def normalize_g_per_kwh(g):
    """Return nonnegative signal clipped to sensible bounds."""
    g = np.asarray(g, dtype=float)
    g = np.clip(g, 0.0, None)
    return g
