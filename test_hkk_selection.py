"""Checks of hkk_selection.py on a random 4-spatial-orbital Hamiltonian (no openfermion)."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
import hkk_selection as hs

rng = np.random.default_rng(5)
n = 8                                             # spin orbitals
I, Z = sp.identity(2, format='csr'), sp.diags([1., -1.]).tocsr()
lo = sp.csr_matrix(np.array([[0, 1], [0, 0.]]))
def ann(p):
    m = sp.identity(1, format='csr')
    for k in range(n): m = sp.kron(m, Z if k < p else (lo if k == p else I), format='csr')
    return m
a = [ann(p) for p in range(n)]; ad = [x.T.tocsr() for x in a]
# random real Hermitian two-body H
H = sp.csr_matrix((2 ** n, 2 ** n))
for _ in range(60):
    p, q, r, s = rng.integers(0, n, 4)
    T = rng.normal() * (ad[p] @ ad[q] @ a[s] @ a[r]); H = H + T + T.T
for p in range(n):
    for q in range(n):
        T = rng.normal() * (ad[p] @ a[q]); H = H + T + T.T
H = H.tocsr()
# spin-adapted-like normalised generator (same convention as the pool: sum coeff^2 = 1)
tau = (ad[4] @ a[0] + ad[5] @ a[1])               # singlet single 0->2
A = (tau - tau.T); A = A / np.sqrt(4.0)
# (1) exact H_kk and g vs finite differences on a random state
psi = rng.normal(size=(2 ** n, 1)); psi /= np.linalg.norm(psi)
E = lambda t: float((expm_multiply(t * A, psi).T @ (H @ expm_multiply(t * A, psi)))[0, 0])
g, N, hkk = hs.operator_quantities(A, psi, H @ psi, H)
d = 1e-4
print('g    :', g, (E(d) - E(-d)) / (2 * d))
print('H_kk :', hkk, (E(d) - 2 * E(0) + E(-d)) / d ** 2)
# (2) two-level model exact at a determinant for a single (non-spin-adapted) excitation
idx = sum(1 << (n - 1 - k) for k in [0, 1, 2, 3])
phi = np.zeros((2 ** n, 1)); phi[idx] = 1
B = (ad[6] @ a[2]); B = (B - B.T) * 0.7            # arbitrary normalisation 0.7
g, N, hkk = hs.operator_quantities(B, phi, H @ phi, H)
dE, th = hs.two_level(g, N, hkk)
dEx, thx = hs.exact_line_min(B, phi, H)
print('two-level dE vs exact 1-D min:', dE, dEx, ' theta*:', th, thx)
