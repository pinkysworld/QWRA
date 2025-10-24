"""
Scheduling policies:
- least_loaded: choose server with max headroom
- pagerank_rw: simple random-walk/PageRank-inspired bias by degree
- qwra: quantum-walk-inspired scores using qwra.py primitives
"""
from __future__ import annotations
import numpy as np
from qwra import capacity_biased_generator, projector_time_average, softclip, base_scores

def least_loaded(queues, caps, rng):
    headroom = caps - queues
    return int(np.argmax(headroom))

def pagerank_rw(A, queues, caps, rng):
    """Bias by degree (proxy for PageRank); sample among top-k headroom nodes."""
    deg = A.sum(axis=1)
    headroom = np.maximum(0.0, caps - queues)
    score = 0.7*(headroom/np.maximum(1e-9,caps)) + 0.3*(deg/np.maximum(1e-9,deg.max()))
    probs = score / np.sum(score)
    return int(rng.choice(len(queues), p=probs))

def qwra_policy(A, caps, queues, lam, mu, beta, rng, tau=0.2):
    """Compute QWRA probabilities and sample a target server."""
    N = len(caps)
    # headroom
    h = np.maximum(0.0, caps - queues)
    h_hat = (h - h.min()) / (np.ptp(h) + 1e-12)
    h_tilde = softclip(h_hat, tau=tau)
    # generator
    Hp = capacity_biased_generator(A, caps, beta)
    # init psi0 ~ sqrt(h + eps)
    eps = 1e-9
    psi0 = np.sqrt(h + eps); psi0 = psi0/np.linalg.norm(psi0)
    rho_bar = projector_time_average(Hp, psi0)
    probs = base_scores(rho_bar, h_tilde, lam, mu)
    return int(rng.choice(N, p=probs)), probs, rho_bar, h_tilde
