"""
hkk_selection.py -- operator selection for ADAPT-VQE based on the local quadratic /
two-level model  E(theta) ~ E0 + g*theta + 1/2*H_kk*theta^2.

Works with the sparse-matrix ADAPT code (pool.spmat_ops, curr_state, sig = H|psi>).
Every quantity is computed for the *current* ADAPT state and for the operator *as
normalised in the pool*, so it is valid for any pool (SD, GSD, qubit, ...).

Quantities for one anti-Hermitian generator A (A^dagger = -A), state |psi>, sig = H|psi>:
    sigma = A|psi>
    N     = <sigma|sigma>                      (= -<A^2>, operator 'weight' on psi)
    g     = 2 Re <sig|sigma>                   (same as pool.compute_gradient_i)
    H_kk  = 2 Re <sig|A sigma> + 2 <sigma|H|sigma>      (= <[[H,A],A]>, exact)
Two-level model (exact at a determinant for a single excitation):
    Delta = H_kk / (2N),  V = g / (2 sqrt N)
    dE    = 1/2 (Delta - sqrt(Delta^2 + 4 V^2))          (always <= 0, no divergence)
    theta*= -1/2 atan2(2V, Delta) / sqrt(N)               (-> -g/H_kk when |g| small)
"""
import numpy as np


def operator_quantities(A, psi, sig, H):
    """Exact g, N, H_kk for one pool operator (sparse A, H; column vectors psi, sig)."""
    sigma = A.dot(psi)
    N = float(np.real(sigma.conj().T.dot(sigma)[0, 0]))
    if N < 1e-14:                       # operator annihilates the state
        return 0.0, 0.0, 0.0
    g = 2.0 * float(np.real(sig.conj().T.dot(sigma)[0, 0]))
    Hsigma = H.dot(sigma)
    hkk = 2.0 * float(np.real(sig.conj().T.dot(A.dot(sigma))[0, 0])) \
        + 2.0 * float(np.real(sigma.conj().T.dot(Hsigma)[0, 0]))
    return g, N, hkk


def fock_hkk(op, spin_energies, N):
    """Cheap estimate H_kk ~ 2 N (sum eps_created - sum eps_annihilated).

    Only meaningful for occ->vir excitation pools (singlet_SD); returns None for
    generalised (GSD) operators, whose excitation 'direction' is undefined.
    Uses the excitation part of A (terms that create more high-energy orbitals)."""
    deltas = []
    for term in op.terms:
        d = sum(spin_energies[i] if act == 1 else -spin_energies[i] for i, act in term)
        deltas.append(d)
    deltas = np.array(deltas)
    if np.any(np.abs(deltas) < 1e-8):
        return None
    d = deltas[deltas > 0]
    if len(d) == 0 or not np.allclose(d, d[0], atol=1e-6):
        return None                     # mixed directions / generalised operator
    return 2.0 * N * d[0]


def two_level(g, N, hkk):
    """Predicted energy lowering dE (<=0) and optimal angle theta* of the two-level model."""
    if N <= 0.0:
        return 0.0, 0.0
    delta = hkk / (2.0 * N)
    V = g / (2.0 * np.sqrt(N))
    dE = 0.5 * (delta - np.sqrt(delta * delta + 4.0 * V * V))
    theta = -0.5 * np.arctan2(2.0 * V, delta) / np.sqrt(N)
    return dE, theta


def select_operator(pool, curr_state, sig, H, mode='exact', spin_energies=None):
    """Return (index, g, theta0, scores) of the operator chosen by `mode`.

    mode = 'grad'  : |g|                         (standard ADAPT)
           'exact' : -dE_two-level with exact H_kk (statevector; reference/oracle)
           'fock'  : -dE_two-level with H_kk ~ 2 N Delta_eps (SD pool only)
    """
    scores, gs, thetas = np.zeros(pool.n_ops), np.zeros(pool.n_ops), np.zeros(pool.n_ops)
    for k in range(pool.n_ops):
        A = pool.spmat_ops[k]
        g, N, hkk_exact = operator_quantities(A, curr_state, sig, H)
        gs[k] = g
        if mode == 'grad':
            scores[k] = abs(g)
            continue
        if mode == 'exact':
            hkk = hkk_exact
        elif mode == 'fock':
            hkk = fock_hkk(pool.fermi_ops[k], spin_energies, N)
            if hkk is None:
                raise ValueError('fock mode needs an occ->vir pool (singlet_SD)')
        else:
            raise ValueError(mode)
        dE, th = two_level(g, N, hkk)
        scores[k], thetas[k] = -dE, th
    k = int(np.argmax(scores))
    return k, gs[k], (thetas[k] if mode != 'grad' else 0.0), scores


def exact_line_min(A, psi, H, theta_max=np.pi):
    """Exact 1-D energy lowering min_theta <psi|e^{-tA} H e^{tA}|psi> - E0 (diagnostic)."""
    from scipy.sparse.linalg import expm_multiply
    from scipy.optimize import minimize_scalar
    E0 = float(np.real(psi.conj().T.dot(H.dot(psi))[0, 0]))
    def E(t):
        v = expm_multiply(t * A, psi)
        return float(np.real(v.conj().T.dot(H.dot(v))[0, 0]))
    ts = np.linspace(-theta_max / 2, theta_max / 2, 25)
    t0 = ts[np.argmin([E(t) for t in ts])]
    r = minimize_scalar(E, bracket=(t0 - 0.1, t0, t0 + 0.1))
    return r.fun - E0, r.x
