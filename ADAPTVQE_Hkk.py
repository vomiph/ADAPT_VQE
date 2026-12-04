"""
ADAPT-VQE thuần (không downfold, không OBMP2, không NO) với 3 tiêu chí chọn toán tử:
  grad  : |g_k|                              (ADAPT chuẩn)
  fock  : g_k^2 / (2 N_k * dE_k)  với dE_k lấy từ Fock RHF canonical (đường chéo)
  exact : Hkk chính xác (oracle, chỉ để so sánh)

Hamiltonian: CASCI trên orbital RHF canonical, active space chọn từ ADAPT_INPUT.json.
Các thành phần chung với pipeline cũ: vqe_methods_hkk, hkk_selection, operator_pools,
pyscf_helper, tVQE, minor_helper.
"""
import os
import sys
import json
import math
import random
import time

import numpy as np
import scipy
import scipy.sparse
import scipy.sparse.linalg
import openfermion
from openfermion import FermionOperator
import pyscf
from pyscf import gto, scf, mcscf, ao2mo

sys.path.append('/home/vmphuoc/VQE')
import vqe_methods_hkk
import operator_pools
import pyscf_helper
import minor_helper as minor

INPUTFILE = 'ADAPT_INPUT.json'


# ============================== INPUT ==============================
def load_parameters(inputfile):
    with open(inputfile, 'r') as f:
        data = json.load(f)
    p = {}
    for key in ("BOND_LENGTH", "STEP", "THRESHOLD", "ADAPT_MAXITER", "BASIS", "MOLECULE",
                "OPENSHELL", "NUM_of_ORBITALS", "PYSCF", "ORBITAL", "SELECTION", "ACTIVE_SPACE"):
        p.update(data.get(key, {}))
    return p


params = load_parameters(INPUTFILE)

if params.get('openshell', False):
    raise ValueError("Script này chỉ hỗ trợ closed-shell (openshell = false).")

r_ini, r_final, step = params['r_ini'], params['r_final'], params['step']
adapt_thresh, gtol, ftol, xtol = params['adapt_thresh'], params['gtol'], params['ftol'], params['xtol']
adapt_maxiter = params['maxiter']
basis, molecule, spin = params['basis'], params['molecule'], params['spin']
n_orbital = params['n_orbital']
ini_pyscf_dm = params['initial_pyscf_dm']
pool_type = params.get('pool', 'GSD')

# Chế độ chọn toán tử: lấy các mục true trong SELECTION
selected_modes = [m for m in ('grad', 'fock', 'exact') if params.get(m, False)]
if not selected_modes:
    raise ValueError("Chưa chọn scheme nào: đặt grad/fock/exact = true trong SELECTION.")
if 'fock' in selected_modes and pool_type != 'SD':
    print("WARNING: scheme fock yêu cầu pool SD (occ->vir); bỏ qua fock.")
    selected_modes = [m for m in selected_modes if m != 'fock']

r_array = np.linspace(r_ini, r_final, int(round((r_final - r_ini) / step)) + 1)
folder_name = f"{molecule}_Hkk_pure_{pool_type}"
os.makedirs(folder_name, exist_ok=True)

n_atoms, _, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2, H2O = minor.pick(molecule)


def make_atoms(r):
    """Hình học giống các file trước."""
    if H2:
        return [['H', (0, 0, 0)], ['H', (0, 0, r)]]
    if H4:
        return [['H', (0, 0, k * r)] for k in range(4)]
    if H6:
        return [['H', (0, 0, k * r)] for k in range(6)]
    if H6ring:
        return [['H', (0, r * np.cos(k * 2 * np.pi / 6), r * np.sin(k * 2 * np.pi / 6))] for k in range(n_atoms)]
    if H4lattice:
        return [['H', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)], ['H', (r, 0.0, 0.0)], ['H', (r, r, 0.0)]]
    if H6lattice:
        return [['H', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)], ['H', (0, 2 * r, 0.0)],
                ['H', (r, 0.0, 0.0)], ['H', (r, r, 0.0)], ['H', (r, 2 * r, 0.0)]]
    if LiH:
        return [['Li', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)]]
    if N2:
        return [['N', (0.0, 0.0, 0.0)], ['N', (0.0, 0.0, r)]]
    if BeH2:
        return [['Be', (0.0, 0.0, 0.0)], ['H', (0.0, 0.0, -r)], ['H', (0.0, 0.0, r)]]
    if C2H2:
        CH = 1.06
        return [['C', (0.0, 0.0, -r)], ['C', (0.0, 0.0, r)],
                ['H', (0.0, 0.0, -r - CH)], ['H', (0.0, 0.0, r + CH)]]
    if H2O:
        half = np.radians(104.5 / 2.0)
        return [['O', (0.0, 0.0, 0.0)],
                ['H', (0.0, r * np.sin(half), r * np.cos(half))],
                ['H', (0.0, -r * np.sin(half), r * np.cos(half))]]
    raise ValueError(f"Unsupported molecule: {molecule}")


def choose_active(mol, myrhf):
    """Active space: full_space > caslist > nact > n_orbital (cùng thứ tự với bản Hkk_NO)."""
    nmo = mol.nao_nr()
    if params.get('full_space', False):
        caslist = list(range(1, nmo + 1))
    elif params.get('caslist'):
        caslist = [int(c) for c in params['caslist']]
    else:
        nact = int(params.get('nact') or n_orbital)
        caslist = list(range(1, nact + 1))
    if max(caslist) > nmo or min(caslist) < 1:
        raise ValueError(f"caslist {caslist} nằm ngoài [1, {nmo}]")
    return caslist, nmo


def closed_shell_nelec(myrhf, active_space):
    n_el = int(sum(myrhf.mo_occ[active_space]))
    return n_el // 2, n_el // 2


# ============================== MAIN ==============================
for r in r_array:
    print(f"\n==================== Bondlength: {r:.4f} ====================")
    t0 = time.time()

    mol = gto.Mole()
    mol.basis = basis
    mol.spin = spin
    mol.max_memory = 10000
    mol.atom = make_atoms(r)
    mol.build()

    myrhf = scf.RHF(mol)
    myrhf.init_guess = ini_pyscf_dm
    myrhf.kernel()

    caslist, nmo = choose_active(mol, myrhf)
    nact = len(caslist)
    active_space = [c - 1 for c in caslist]
    nelec_a, nelec_b = closed_shell_nelec(myrhf, active_space)
    print(f"nmo = {nmo} | nact = {nact} | caslist = {caslist} | nelec_active = ({nelec_a},{nelec_b})")

    # ---- Hamiltonian active trên orbital RHF canonical (không OBDF) ----
    cas = mcscf.CASCI(myrhf, nact, (nelec_a, nelec_b))
    Cact = cas.sort_mo(active_space, base=0)
    h1, ecore = cas.get_h1eff(Cact)
    h2 = ao2mo.restore(1, cas.get_h2eff(Cact), nact)
    e_casci_hf = None

    S = myrhf.get_ovlp()
    sq_ham = pyscf_helper.SQ_Hamiltonian()
    sq_ham.init(h1, h2, Cact, S)
    hf_act = sq_ham.energy_of_determinant(range(nelec_a), range(nelec_b))
    hf_ene = ecore + hf_act
    print(f"E_HF (Hamiltonian active) = {hf_ene:.10f} | E_HF (RHF) = {myrhf.e_tot:.10f}")
    if abs(hf_ene - myrhf.e_tot) > 1e-6:
        print("WARNING: E_HF không khớp RHF; kiểm tra quy ước h2 (chemist/physicist) của pyscf_helper.")

    fermi_ham = sq_ham.export_FermionOperator()
    hamiltonian = openfermion.get_sparse_operator(fermi_ham)

    occupied_list = [2 * i for i in range(nelec_a)] + [2 * i + 1 for i in range(nelec_b)]
    reference_ket = scipy.sparse.csc_matrix(
        openfermion.jw_configuration_state(occupied_list, 2 * nact)).transpose()

    [e0, _] = scipy.sparse.linalg.eigsh(hamiltonian.real, 1, which='SA', v0=reference_ket.todense())
    e_fci_active = float(e0[0]) + ecore
    print(f"E_FCI (active) = {e_fci_active:.10f}")

    fermi_ham += FermionOperator((), ecore)
    s2 = vqe_methods_hkk.Make_S2(nact)

    # ---- Năng lượng orbital canonical cho tiêu chí fock ----
    eps_act = np.asarray(myrhf.mo_energy)[active_space]
    spin_energies = np.repeat(eps_act, 2)          # thứ tự spin-orbital 0a,0b,1a,1b,...

    # ---- Pool ----
    pool = operator_pools.singlet_SD() if pool_type == 'SD' else operator_pools.singlet_GSD()
    pool.init(nact, nelec_a, nelec_b, nact - nelec_a, nact - nelec_b)

    for mode in selected_modes:
        hot = True if mode in ('fock', 'exact') else False
        tag = f"{mode}_{pool_type}"
        print(f"\n--- scheme: {tag} | hot_start = {hot} ---")
        random.seed(10)
        t_mode = time.time()
        [e, v, params_opt, n_iter, t_grad, t_opt] = vqe_methods_hkk.adapt_vqe(
            fermi_ham, pool, reference_ket, 'norm', adapt_thresh,
            gtol, ftol, xtol, adapt_maxiter,
            psi4_filename="psi4_%12.12f" % random.random(),
            spin_energies=spin_energies if mode == 'fock' else None,
            select_mode=mode,
            hot_start=hot,
        )
        s2_val = float(np.real(v.conj().T.dot(s2.dot(v))[0, 0]))
        err = e - e_fci_active
        print(f"E_ADAPT = {e:.10f} | err_FCI = {err:.3e} | <S2> = {s2_val:.6f} | iter = {n_iter + 1}")

        out = os.path.join(folder_name,
                           f"{molecule}_Hkk_pure_{tag}_{nact}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}"
                           f"_GradThre=1e{math.log10(gtol):.0f}.txt")
        with open(out, "a") as f:
            f.write(f"{r:>6.3f} {e:>18.10f} HF_ene: {hf_ene:>18.10f} FCI_active: {e_fci_active:>18.10f} "
                    f"err_FCI: {err:.6e} n_iter: {n_iter + 1} mode: {tag} "
                    f"gradcal_time: {t_grad:.2f} optimize_time: {t_opt:.2f} "
                    f"total_time: {time.time() - t_mode:.2f}\n")
    print(f"Total time for r = {r:.3f}: {time.time() - t0:.1f} s")