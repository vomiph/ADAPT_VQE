"""
ADAPT-VQE + OBMP2 downfolding in the natural-orbital (NO) basis, with a USER-DEFINED active space.

Workflow
--------
1.  First run with   "inspect_only": true   in ADAPT_INPUT.json:
        the script runs RHF + OBMP2, builds the NOs, prints a table (index, block, NOON, role),
        writes  {molecule}_NO_orbitals_r{r}.molden  (orbital k in the viewer = NO index k-1) and stops.
2.  Look at the table / orbital shapes and pick the NOs you want.
3.  Put them in ADAPT_INPUT.json:

        "ACTIVE_SPACE": {
            "act_occ": [2, 3, 4],
            "act_vir": [5, 6, 7],
            "inspect_only": false
        }

    NO indices are 0-based and GLOBAL, in the NOON-descending order printed in the table:
        occupied NOs : 0 ... nocc-1        (act_occ must be chosen from these)
        virtual  NOs : nocc ... nmo-1      (act_vir must be chosen from these)
    Occupied NOs that are not in act_occ become the frozen core; virtual NOs that are not in act_vir are external.
    Number of active electrons = 2 * len(act_occ); number of active orbitals = len(act_occ) + len(act_vir).

    If "act_occ"/"act_vir" are missing, a contiguous default is used:
    act_occ = [n_core, nocc), act_vir = [nocc, n_core + n_orbital), with n_core = 2 (H2O), 4 (N2), 6 (C2H2), else 0.
    When both lists are given, "n_orbital" from the JSON is ignored (it is replaced by len(act_occ)+len(act_vir)).

Everything (mo_coeff, fock_hf, c1, tmp1, tmp1_bar, mo_energy) is rotated with ONE matrix U_ordered
(= NO rotation + permutation to [core | act_occ | act_vir | ext]), so all inputs of OBMP2_downfold stay consistent.
"""
import warnings
import numpy as np
import math
import random
import openfermion
from openfermion import *
import pyscf
from pyscf import gto, scf, mcscf, fci, ao2mo, lo, cc
from pyscf.tools import molden
import sys
sys.path.append('/home/vmphuoc/pyCMF/src/')
sys.path.append('/home/vmphuoc/VQE')
from pycmf.OBMP import OBMP2
from pycmf.OBDF import OBMP2_downfold
import obdf_no_pycmf
import scipy
import scipy.sparse
import scipy.sparse.linalg
import vqe_methods
import operator_pools
import time
import pyscf_helper
from tVQE import *
import os
import json
import minor_helper as minor

INPUTFILE = 'ADAPT_INPUT.json'


def load_parameters(inputfile):
    if not os.path.exists(inputfile):
        print(f"ERROR: Cannot find input file: {inputfile}")
        return None
    try:
        print(f"Taking data from {inputfile}")
        with open(inputfile, 'r') as f:
            data = json.load(f)
        params = {}
        params.update(data.get("BOND_LENGTH", {}))
        params.update(data.get("STEP", {}))
        params.update(data.get("THRESHOLD", {}))
        params.update(data.get("ADAPT_MAXITER", {}))
        params.update(data.get("BASIS", {}))
        params.update(data.get("MOLECULE", {}))
        params.update(data.get("OPENSHELL", {}))
        params.update(data.get("NUM_of_ORBITALS", {}))
        params.update(data.get("PYSCF", {}))
        params.update(data.get("ORBITAL", {}))
        params.update(data.get("ACTIVE_SPACE", {}))      # NEW: manual active space in NO basis
        return params
    except json.JSONDecodeError:
        print(f"ERROR: Invalid input file. Please check file: {inputfile}.")
        return None
    except Exception as e:
        print(f"ERROR when reading input file {inputfile}: {e}")
        return None


params = load_parameters(INPUTFILE)
if params is None:
    sys.exit(1)


def get_params(params):
    r_final = params['r_final']
    r_ini = params['r_ini']
    step = params['step']
    theta_thresh = params['theta_thresh']
    adapt_thresh = params['adapt_thresh']
    param_thresh = params['param_thresh']
    adapt_maxiter = params['maxiter']
    basis = params['basis']
    molecule = params['molecule']
    openshell = params['openshell']
    n_orbital = params['n_orbital']
    spin = params['spin']
    ini_pyscf_dm = params['initial_pyscf_dm']
    orbital = params['orbital']
    gtol = params['gtol']
    ftol = params['ftol']
    xtol = params['xtol']
    return (r_final, r_ini, step, theta_thresh, adapt_thresh, param_thresh, adapt_maxiter, basis,
            molecule, openshell, n_orbital, spin, ini_pyscf_dm, orbital, gtol, ftol, xtol)

r_final, r_ini, step, adapt_thresh, param_thresh, adapt_maxiter, basis, molecule, openshell, n_orbital, spin, ini_pyscf_dm, orbital, gtol, ftol, xtol = get_params(params)

# user active-space request (read BEFORE the loop, because `params` must not be overwritten later)
act_occ_user = params.get('act_occ')
act_vir_user = params.get('act_vir')
inspect_only = bool(params.get('inspect_only', False))

if openshell:
    raise NotImplementedError("NO active-space scheme is implemented for closed-shell RHF-based OBMP2 only.")

mol = gto.Mole()
mol.basis = basis
mol.spin = spin
mol.max_memory = 10000
print("mol.max_memory =", mol.max_memory)

n_atoms, folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2, H2O = minor.pick(molecule)

folder_name += "_DF_NO"
os.makedirs(folder_name, exist_ok=True)

N_CORE_DEFAULT = 4 if N2 else 6 if C2H2 else 2 if H2O else 0   # only used when no manual lists are given

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)


# ---- helpers begin ----
def natural_orbitals_blockwise(rdm1, nocc):
    """Diagonalise the occ-occ and vir-vir blocks of the MO-basis rdm1 separately (no occ/vir mixing),
    NOON sorted descending inside each block. Returns block-diagonal U and noon."""
    nmo = rdm1.shape[0]
    U = np.zeros((nmo, nmo))
    noon = np.zeros(nmo)
    for sl in (slice(0, nocc), slice(nocc, nmo)):
        blk = 0.5 * (rdm1[sl, sl] + rdm1[sl, sl].T)
        w, v = np.linalg.eigh(blk)
        o = np.argsort(w)[::-1]
        U[sl, sl] = v[:, o]
        noon[sl] = w[o]
    k = np.argmax(np.abs(U), axis=0)                 # fix the sign of every column
    U *= np.sign(U[k, np.arange(nmo)])
    return U, noon


def compress_indices(idx):
    """[2,3,4,6] -> '2-4+6'  (used in file names)."""
    idx = sorted(idx)
    if not idx:
        return 'none'
    parts, start, prev = [], idx[0], idx[0]
    for p in idx[1:] + [None]:
        if p is not None and p == prev + 1:
            prev = p
            continue
        parts.append(f'{start}' if start == prev else f'{start}-{prev}')
        if p is not None:
            start = prev = p
    return '+'.join(parts)


def _warn_boundary(noon, selected, block, label, tol):
    unsel = [p for p in block if p not in selected]
    if selected and unsel:
        gap = min(abs(noon[s] - noon[u]) for s in selected for u in unsel)
        if gap < tol:
            print(f"WARNING: the {label} selection cuts through (near-)degenerate NOONs "
                  f"(min gap = {gap:.2e}). Which NO of the degenerate set is taken is arbitrary.")


def resolve_active_space(noon, nocc, act_occ, act_vir, n_core_default, n_orbital, tol=1e-6):
    """Validate / build the lists of active NO indices (0-based, global, NOON-descending order)."""
    nmo = len(noon)
    if act_occ is None and act_vir is None:
        act_occ = list(range(n_core_default, nocc))
        act_vir = list(range(nocc, n_core_default + n_orbital))
        source = f'default contiguous (n_core={n_core_default}, n_orbital={n_orbital})'
    elif act_occ is None or act_vir is None:
        raise ValueError("Give act_occ and act_vir together (or neither of them).")
    else:
        source = 'manual (ADAPT_INPUT.json)'
    act_occ = [int(p) for p in act_occ]
    act_vir = [int(p) for p in act_vir]
    if len(set(act_occ)) != len(act_occ) or len(set(act_vir)) != len(act_vir):
        raise ValueError("Duplicated index in act_occ / act_vir.")
    bad_o = [p for p in act_occ if not (0 <= p < nocc)]
    bad_v = [p for p in act_vir if not (nocc <= p < nmo)]
    if bad_o:
        raise ValueError(f"act_occ must be in [0, {nocc - 1}] (occupied NOs), got {bad_o}")
    if bad_v:
        raise ValueError(f"act_vir must be in [{nocc}, {nmo - 1}] (virtual NOs), got {bad_v}")
    if len(act_occ) < 1 or len(act_vir) < 1:
        raise ValueError("Active space needs at least one occupied and one virtual NO.")
    act_occ, act_vir = sorted(act_occ), sorted(act_vir)
    _warn_boundary(noon, act_occ, list(range(nocc)), 'occupied', tol)
    _warn_boundary(noon, act_vir, list(range(nocc, nmo)), 'virtual', tol)
    print(f"Active space source: {source}")
    return act_occ, act_vir


def print_no_table(noon, nocc, core, act_occ, act_vir):
    role = {p: 'core' for p in core}
    role.update({p: 'ACTIVE occ' for p in act_occ})
    role.update({p: 'ACTIVE vir' for p in act_vir})
    print(" idx | block | NOON         | role")
    for p in range(len(noon)):
        print(f" {p:3d} | {'occ' if p < nocc else 'vir'}   | {noon[p]:.8f} | {role.get(p, 'ext')}")
# ---- helpers end ----


def tenfile(folder_name, n_orb_act, as_tag):
    OUTPUTFILE = (f'{molecule}_NO_AdaptDF_NormThre=1e{math.log10(adapt_thresh):.0f}'
                  f'_GradThre=1e{math.log10(gtol):.0f}_{n_orb_act}o_{basis}_{as_tag}.txt')
    return os.path.join(folder_name, OUTPUTFILE)


for r in r_array:
    print(f"Bondlength: {r:2f}")
    print(f"ADAPT Norm convergence threshold: {adapt_thresh}")
    print(f"ADAPT optimizer gradient threshold gtol: {gtol}")
    start = time.time()

    def build_mol(H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2, H2O):
        if H2:
            mol.atom = [['H', (0, 0, 0)], ['H', (0, 0, r)]]
            mol.build()
        elif H4:
            mol.atom = [['H', (0, 0, 0)], ['H', (0, 0, r)], ['H', (0, 0, 2*r)], ['H', (0, 0, 3*r)]]
            mol.build()
        elif H6:
            mol.atom = [['H', (0, 0, 0)], ['H', (0, 0, r)], ['H', (0, 0, 2*r)],
                        ['H', (0, 0, 3*r)], ['H', (0, 0, 4*r)], ['H', (0, 0, 5*r)]]
            mol.build()
        elif H6ring:
            mol.atom = [['H', (0, r*np.cos(k*2*np.pi/6), r*np.sin(k*2*np.pi/6))] for k in range(n_atoms)]
            mol.build()
        elif H4lattice:
            mol.atom = [['H', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)], ['H', (r, 0.0, 0.0)], ['H', (r, r, 0.0)]]
            mol.build()
        elif H6lattice:
            mol.atom = [['H', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)], ['H', (0, 2*r, 0.0)],
                        ['H', (r, 0.0, 0.0)], ['H', (r, r, 0.0)], ['H', (r, 2*r, 0.0)]]
            mol.build()
        elif LiH:
            mol.atom = [['Li', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)]]
            mol.build()
        elif N2:
            mol.atom = [['N', (0.0, 0.0, 0.0)], ['N', (0.0, 0.0, r)]]
            mol.build()
        elif BeH2:
            mol.atom = [['Be', (0.0, 0.0, 0.0)], ['H', (0.0, 0.0, -r)], ['H', (0.0, 0.0, r)]]
            mol.build()
        elif C2H2:
            CH_bond = 1.06
            mol.atom = [['C', (0.0, 0.0, -r)], ['C', (0.0, 0.0, r)],
                        ['H', (0.0, 0.0, -r - CH_bond)], ['H', (0.0, 0.0, r + CH_bond)]]
            mol.build()
        elif H2O:
            angle_deg = 104.5
            half_angle_rad = np.radians(angle_deg / 2.0)
            mol.atom = [
                ['O', (0.0, 0.0, 0.0)],
                ['H', (0.0, r * np.sin(half_angle_rad), r * np.cos(half_angle_rad))],
                ['H', (0.0, -r * np.sin(half_angle_rad), r * np.cos(half_angle_rad))]]
            mol.build()
        else:
            raise ValueError(f"Unsupported molecule: {molecule}")

    build_mol(H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2, H2O)

    # ============================== SCF ==============================
    myrhf = scf.RHF(mol)
    myrhf.init_guess = ini_pyscf_dm
    myrhf.kernel()
    S = myrhf.get_ovlp()

    # ============================== OBMP2 (canonical, full space) ==============================
    print("USING OBMP2 ORBITALS")
    obmp2 = OBMP2(myrhf)
    obmp2.second_order = True
    obmp2.kernel()
    nocc = obmp2.nocc

    # ============================== NATURAL ORBITALS ==============================
    rdm1 = obmp2.make_rdm1()
    print("max |rdm1_ov| (should be ~0):", np.abs(rdm1[:nocc, nocc:]).max(),
          "| trace(rdm1) =", np.trace(rdm1), "| nelectron =", mol.nelectron)
    U, noon = natural_orbitals_blockwise(rdm1, nocc)
    nmo = len(noon)

    # NOs in NOON order: orbital k (1-based) in the viewer = NO index k-1 used in act_occ / act_vir
    C_no_sorted = obmp2.mo_coeff @ U
    molden_no = os.path.join(folder_name, f'{molecule}_NO_orbitals_r{r:.2f}.molden')
    molden.from_mo(mol, molden_no, C_no_sorted, occ=noon)
    print(f"Written: {molden_no}")

    # ============================== ACTIVE SPACE (manual) ==============================
    act_occ, act_vir = resolve_active_space(noon, nocc, act_occ_user, act_vir_user,
                                            N_CORE_DEFAULT, n_orbital)
    core = [p for p in range(nocc) if p not in act_occ]
    ext = [p for p in range(nocc, nmo) if p not in act_vir]
    print_no_table(noon, nocc, core, act_occ, act_vir)

    if inspect_only:
        print("inspect_only = True: stop here for this bond length (no downfold / VQE).")
        continue

    n_core_no = len(core)
    nocc_act = len(act_occ)
    n_orb_act = nocc_act + len(act_vir)                  # number of active spatial orbitals
    n_electrons = 2 * nocc_act
    num_elec_a = (n_electrons + mol.spin) // 2
    num_elec_b = (n_electrons - mol.spin) // 2
    nelec = (num_elec_a, num_elec_b)
    print(f'NUMBER OF SPATIAL ACTIVE ORBITALS: {n_orb_act} | electrons in active space: {n_electrons} '
          f'| core NOs: {core} | act_occ: {act_occ} | act_vir: {act_vir}')

    as_tag = f'AS_occ{compress_indices(act_occ)}_vir{compress_indices(act_vir)}'
    OUTPUTPATH = tenfile(folder_name, n_orb_act, as_tag)
    with open(OUTPUTPATH, "a") as f:
        f.write('\n')

    # ---- ONE matrix: NO rotation + permutation to [core | act_occ | act_vir | ext] ----
    order = core + act_occ + act_vir + ext
    U_ord = U[:, order]
    noon_ord = noon[order]
    rotated = obdf_no_pycmf.rotate_obdf_inputs(obmp2, U_ord)

    C_full = rotated['mo_coeff']                          # (nao x nmo), square in MO space, downfold order
    C_act = C_full[:, n_core_no:n_core_no + n_orb_act]     # (nao x n_orb_act), for SQ_Hamiltonian
    print("order =", order)
    print("C_full shape =", C_full.shape, "| C_act shape =", C_act.shape)
    print("NO orthonormality error:", np.abs(C_full.T @ S @ C_full - np.eye(C_full.shape[1])).max())

    # ============================== DOWNFOLD ==============================
    print("Downfold starts")
    robact = OBMP2_downfold(myrhf, nact=n_orb_act, nocc_act=nocc_act)
    robact.mo_coeff = C_full
    robact.mo_energy = rotated['mo_energy']
    robact.c1 = rotated['c1']
    robact.fock_hf = rotated['fock_hf']
    robact.tmp1 = rotated['tmp1']
    robact.tmp1_bar = rotated['tmp1_bar']
    robact.c0_tot = getattr(obmp2, "c0_tot", None)
    robact.ene_tot = getattr(obmp2, "ene_tot", None)
    robact.second_order = True
    robact.kernel()

    h1 = robact.h1mo_act_eff
    h2 = robact.h2mo_act
    ene_inact = robact.ene_inact

    assert h1.shape[0] == C_act.shape[1], "h1 must have size n_orb_act x n_orb_act"
    sq_ham = pyscf_helper.SQ_Hamiltonian()
    sq_ham.init(h1, h2, C_act, S)
    hf_ene = ene_inact + sq_ham.energy_of_determinant(range(nelec[0]), range(nelec[1]))
    print("Reference Energy: %12.8f" % hf_ene)

    fermi_ham = sq_ham.export_FermionOperator()
    hamiltonian = openfermion.get_sparse_operator(fermi_ham)

    s2 = vqe_methods.Make_S2(n_orb_act)

    occupied_list = []
    for i in range(num_elec_a):
        occupied_list.append(i * 2)
    for i in range(num_elec_b):
        occupied_list.append(i * 2 + 1)

    print("Build reference state with %4i alpha and %4i beta electrons" % (num_elec_a, num_elec_b), occupied_list)

    reference_ket = scipy.sparse.csc_matrix(
        openfermion.jw_configuration_state(occupied_list, 2 * n_orb_act)).transpose()

    [e, v] = scipy.sparse.linalg.eigsh(hamiltonian.real, 1, which='SA', v0=reference_ket.todense())

    for ei in range(len(e)):
        S2 = v[:, ei].conj().T.dot(s2.dot(v[:, ei]))
        print(" State %4i: %12.8f au  <S2>: %12.8f" % (ei, e[ei] + ene_inact, S2))

    fermi_ham += FermionOperator((), ene_inact)
    molden.from_mo(mol, f"{folder_name}/{molecule}_geometry_r{r:.2f}.molden", sq_ham.C)

    pool = operator_pools.singlet_GSD()
    pool.init(n_orb_act, num_elec_a, num_elec_b, n_orb_act - num_elec_a, n_orb_act - num_elec_b)

    adapt_conver = 'norm'
    random.seed(10)

    [e, v, adapt_params, n_iter_final, gradcal_totaltime, optimize_totaltime] = vqe_methods.adapt_vqe(
        fermi_ham, pool, reference_ket, adapt_conver, adapt_thresh,
        gtol, ftol, xtol, adapt_maxiter,
        psi4_filename="psi4_%12.12f" % random.random())

    print("Final ADAPT-VQE energy: %12.15f" % e)
    print("<S^2> of final state  : %12.8f" % (v.conj().T.dot(s2.dot(v))[0, 0].real))

    end = time.time()
    elapsed_time = end - start
    with open(OUTPUTPATH, "a") as f:
        f.write(f"{r:>4.2f} {e:>10.16f} ref_ene: {hf_ene:>10.16f} total_runtime: {elapsed_time:>8.2f} "
                f"gradcal_time: {gradcal_totaltime:>8.2f} optimize_time: {optimize_totaltime:>8.2f} "
                f"{n_iter_final + 1:4d} Norm_threshold: 1e{math.log10(adapt_thresh):.0f} "
                f"gtol: 1e{math.log10(gtol):.0f}\n")