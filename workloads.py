"""
Workload profiles (synthetic). Three scenarios:
- S1: moderate, heterogeneous
- S2: bursty heavy load
- S3: moderate uniform
"""
from __future__ import annotations
import numpy as np

def scenario_arrivals(T:int, dt:float, scenario:str, base_rate:float, burst:int=0, seed:int=0):
    """Return per-second arrival rates array length T/dt."""
    rng = np.random.default_rng(seed)
    steps = int(T/dt)
    lam = np.full(steps, base_rate, dtype=float)
    if scenario.upper()=="S2":
        # insert bursts segments
        num_bursts = 6 if burst==0 else burst
        seg = steps//(num_bursts*2+1)
        for b in range(num_bursts):
            i0 = (2*b+1)*seg
            i1 = min(steps, i0+seg)
            lam[i0:i1] = base_rate*1.6  # 60% spike
    elif scenario.upper()=="S1":
        # gentle heterogeneity with low‑freq modulation
        t = np.arange(steps)
        lam = base_rate * (1.0 + 0.25*np.sin(2*np.pi*t/ (steps/2)))
    elif scenario.upper()=="S3":
        lam[:] = base_rate
    return np.clip(lam, 0.0, None)
