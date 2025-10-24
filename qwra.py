"""
QWRA core formulas (NumPy). Unique, minimal implementation.
- Capacity‑biased generator: H' = -L(A) - beta * diag(c_hat)
- Cesàro time‑average via spectral projectors (degeneracy‑safe)
- Non‑degenerate shortcut
- Base and carbon‑aware scores
"""
from __future__ import annotations
import numpy as np

def laplacian(A: np.ndarray) -> np.ndarray:
    d = np.sum(A, axis=1)
    return np.diag(d) - A

def capacity_biased_generator(A: np.ndarray, c: np.ndarray, beta: float) -> np.ndarray:
    L = laplacian(A)
    c = np.asarray(c, dtype=float)
    c_hat = c / max(1e-12, np.max(c))
    return -L - beta * np.diag(c_hat)

def projector_time_average(Hp: np.ndarray, psi0: np.ndarray) -> np.ndarray:
    """Time‑average (Cesàro) using spectral projectors. Real‑symmetric expected."""
    w, V = np.linalg.eigh(Hp)
    tol = max(1e-10, 1e-12 * np.linalg.norm(w, ord=2))
    groups, used = [], np.zeros(len(w), dtype=bool)
    for i, wi in enumerate(w):
        if used[i]: continue
        grp = [i]; used[i] = True
        for j in range(i+1, len(w)):
            if not used[j] and abs(w[j]-wi) < tol:
                grp.append(j); used[j]=True
        groups.append(grp)
    psi0 = np.asarray(psi0, dtype=float)
    alpha = V.T @ psi0
    N = len(psi0); rho_bar = np.zeros(N)
    for grp in groups:
        proj_vec = (V[:, grp] @ alpha[grp])   # Pi * psi0
        rho_bar += proj_vec**2                # real case: |.|^2
    s = np.sum(rho_bar)
    return rho_bar / s if s>0 else rho_bar

def nondegenerate_time_average(Hp: np.ndarray, psi0: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(Hp)
    alpha = V.T @ psi0
    weights = (alpha**2)  # real case
    rho_bar = np.sum((V**2) * weights[np.newaxis, :], axis=1)
    s = np.sum(rho_bar)
    return rho_bar / s if s>0 else rho_bar

def softclip(x: np.ndarray, tau: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x / (1.0 + np.exp(-(x - tau) / max(1e-8, tau)))

def softmax_scores(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x); e = np.exp(x); return e / np.sum(e)

def base_scores(rho_bar, h_hat, lam, mu):
    logits = lam * rho_bar + mu * h_hat
    return softmax_scores(logits)

def carbon_scores(rho_bar, h_hat, g_hat_alpha, lam, mu, eta, kappa=0.0, C_emb=None):
    logits = lam * rho_bar + mu * h_hat - eta * g_hat_alpha
    if C_emb is not None and kappa != 0.0:
        logits = logits - kappa * C_emb
    return softmax_scores(logits)
