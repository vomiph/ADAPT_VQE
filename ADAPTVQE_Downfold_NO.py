import warnings
import numpy as np
import math
import random
import openfermion
from openfermion import *
import pyscf
from pyscf import gto, scf, mcscf, fci, ao2mo, lo, cc
import sys
sys.path.append('/home/vmphuoc/pyCMF/src/')
sys.path.append('/home/vmphuoc/VQE')
from pycmf.OBMP import OBMP2
from pycmf.OBDF import OBMP2_downfold
import obdf_no_pycmf
import scipy
import vqe_methods
import operator_pools
import time
import pyscf_helper
from tVQE import *
import os
import json
import minor_helper as minor
from no_mapping import map_canonical_to_no, order_no_for_downfold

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
        return params
    except json.JSONDecodeError:
        print(f"ERROR: Invalid input file. Please check file: {inputfile}.")
        return None
    except Exception as e:
        print(f"ERROR when reading inout file {inputfile}: {e}")
        return None


params = load_parameters(INPUTFILE)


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


(r_final, r_ini, step, adapt_thresh, param_thresh, adapt_maxiter, basis, molecule,
 openshell, n_orbital, spin, ini_pyscf_dm, orbital, gtol, ftol, xtol) = get_params(params)

mol = gto.Mole()
mol.basis = basis
mol.spin = spin
mol.max_memory = 10000
print("mol.max_memory =", mol.max_memory)
print(f"Basis: {basis}")
n_atoms, folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2, H2O = minor.pick(molecule)

folder_name += "_DF_NO"

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)


def tenfile(folder_name, N2):
    if N2:
        OUTPUTFILE = (f'{molecule}_NO_AdaptDF_NormThre=1e{math.log10(adapt_thresh):.0f}'
                      f'_GradThre=1e{math.log10(gtol):.0f}_AS_5678910_{n_orbital}o_{basis}.txt')
    else:
        OUTPUTFILE = (f'{molecule}_NO_AdaptDF_NormThre=1e{math.log10(adapt_thresh):.0f}'
                      f'_GradThre=1e{math.log10(gtol):.0f}_{n_orbital}o_{basis}.txt')
    return os.path.join(folder_name, OUTPUTFILE)


def permute_rotated_for_downfold(rotated, order, nocc):
    """
    Hoán vị các tensor đã rotate (basis NO chưa sắp) sang thứ tự downfold `order`.
    Phải gọi SAU rotate_obdf_inputs vì rotate dựa vào khối occ/vir của ma trận chưa sắp.
    tmp1 có layout [I, A, J, B]: I, J là occupied, A, B là virtual.
    """
    order = np.asarray(order)
    occ_new = order[:nocc]
    assert set(occ_new.tolist()) == set(range(nocc)), \
        "Khối occupied của ordering downfold không khớp khối occupied của NO."
    vir_new = order[nocc:] - nocc
    nvir = rotated['mo_coeff'].shape[1] - nocc
    assert sorted(vir_new.tolist()) == list(range(nvir)), \
        "Khối virtual của ordering downfold không khớp khối virtual của NO."

    ix_tmp = np.ix_(occ_new, vir_new, occ_new, vir_new)
    return dict(
        fock_hf=rotated['fock_hf'][np.ix_(order, order)],
        c1=rotated['c1'][np.ix_(order, order)],
        mo_energy=rotated['mo_energy'][order],
        tmp1=rotated['tmp1'][ix_tmp],
        tmp1_bar=rotated['tmp1_bar'][ix_tmp],
    )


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

    OUTPUTPATH = tenfile(folder_name, N2)
    with open(OUTPUTPATH, "a") as f:
        f.write('\n')

    n_act = [n_orbital, n_orbital]
    if N2:
        n_core = [4, 4]
        caslist_a = [5, 6, 7, 8, 9, 10]
        caslist_b = [5, 6, 7, 8, 9, 10]
    elif C2H2:
        n_core = [6, 6]
    elif LiH:
        n_core = [0, 0]
        if n_orbital == 8:
            caslist_a = [1, 2, 3, 6, 7, 15, 16, 19]
            caslist_b = [1, 2, 3, 6, 7, 15, 16, 19]
        elif n_orbital == 6:
            caslist_a = [1, 2, 6, 15, 16, 19]
            caslist_b = [1, 2, 6, 15, 16, 19]
        elif n_orbital == 4:
            caslist_a = [1, 2, 3, 7]
            caslist_b = [1, 2, 3, 7]
    elif H2O:
        n_core = [2, 2]
        caslist_a = [3, 4, 5, 6, 7, 8]
        caslist_b = [3, 4, 5, 6, 7, 8]
    else:
        n_core = [0, 0]
        caslist_a = list(range(n_core[0] + 1, n_act[0] + n_core[0] + 1))
        caslist_b = list(range(n_core[1] + 1, n_act[1] + n_core[1] + 1))

    num_particles = [n_atoms // 2, n_atoms - n_atoms // 2]
    print('NUMBER OF SPATIAL ACTIVE ORBITALS: ' + str(n_orbital))
    caslist = [caslist_a, caslist_b]

    active_space = (np.array(caslist_a) - 1).tolist()

    # ============================== SCF ==============================
    if openshell:
        myuhf = scf.UHF(mol)
        myuhf.init_guess = ini_pyscf_dm
        myuhf.kernel()
    else:
        myrhf = scf.RHF(mol)
        myrhf.init_guess = ini_pyscf_dm
        myrhf.kernel()

    n_electrons = int(sum(myrhf.mo_occ[active_space]))
    print(f'Number of electrons in active space = {n_electrons}')

    num_elec_a = (n_electrons + mol.spin) // 2
    num_elec_b = (n_electrons - mol.spin) // 2
    nelec = (num_elec_a, num_elec_b)

    # ============================== OBMP2 + NATURAL ORBITALS ==============================
    print("USING OBMP2 ORBITALS")
    if openshell:
        obmp2 = OBMP2(myuhf)
    else:
        obmp2 = OBMP2(myrhf)
    obmp2.second_order = True
    obmp2.kernel()

    # Chéo hoá RDM1 OBMP2 -> NO, sắp theo occupation giảm dần
    obmp2_rdm1 = obmp2.make_rdm1()
    obmp2_noon, nomo = np.linalg.eigh(obmp2_rdm1)
    idx = np.argsort(obmp2_noon)[::-1]
    obmp2_noon = obmp2_noon[idx]
    nomo = nomo[:, idx]

    # Rotate TRƯỚC (basis NO chưa sắp, giữ đúng khối occ/vir)
    rotated_dict = obdf_no_pycmf.rotate_obdf_inputs(obmp2, nomo)

    # Chọn NO theo nội dung (ghép cặp 1-1 với canonical active)
    info = map_canonical_to_no(obmp2, myrhf, caslist_a,
                               nocc_expected=(n_atoms - sum(n_core)) // 2)
    no_active = info['no_active']
    print(f"no_active (0-based) = {no_active}")

    # Sắp thứ tự downfold: [inact occ | act occ | act vir | ext]
    ordi = order_no_for_downfold(myrhf, info)
    order = np.asarray(ordi['order'], dtype=int)
    nocc = obmp2.nocc
    print("order =", order)
    print("nact =", ordi['nact'], "| nocc_act =", ordi['nocc_act'],
          "| n_inact =", ordi['n_inact'], "| C_full shape =", ordi['C'].shape)
    assert len(order[:nocc]) == nocc and set(order[:nocc].tolist()) == set(range(nocc)), \
        "Ordering downfold không tách đúng khối occupied; kiểm tra lại noon/occ_thresh."

    # Hoán vị tensor NO sang thứ tự downfold (sau rotate)
    perm = permute_rotated_for_downfold(rotated_dict, order, nocc)

    # C_full: ma trận VUÔNG (AO x nmo) theo thứ tự downfold -> đưa vào OBMP2_downfold
    C_full = ordi['C']
    # C_act: chỉ khối active (AO x nact) -> đưa vào SQ_Hamiltonian (h1 có kích thước nact x nact)
    C_act = ordi['Cact']
    assert C_full.shape[0] == C_full.shape[1], "C_full phải là ma trận vuông"
    assert C_act.shape == (C_full.shape[0], ordi['nact']), "C_act phải có đúng nact cột"
    print("C_full shape =", C_full.shape, "(vuông, dùng cho downfold)")
    print("C_act shape  =", C_act.shape, "(chỉ active, dùng cho SQ_Hamiltonian)")
    print("caslist_no =", info['caslist_no'])

    # ============================== DOWNFOLD ==============================
    print("Downfold starts")
    robact = OBMP2_downfold(myrhf, nact=ordi['nact'], nocc_act=ordi['nocc_act'])
    robact.mo_coeff = C_full
    robact.mo_energy = perm['mo_energy']
    robact.c1 = perm['c1']
    robact.fock_hf = perm['fock_hf']
    robact.tmp1 = perm['tmp1']
    robact.tmp1_bar = perm['tmp1_bar']

    robact.c0_tot = getattr(obmp2, "c0_tot", None)
    robact.ene_tot = getattr(obmp2, "ene_tot", None)
    robact.second_order = True
    robact.kernel()

    h1mo_act_eff = robact.h1mo_act_eff
    h2mo_act = robact.h2mo_act
    ene_inact = robact.ene_inact

    h1 = h1mo_act_eff
    h2 = h2mo_act

    mf = scf.RHF(mol).run()
    S = mf.get_ovlp()

    assert h1.shape[0] == C_act.shape[1], "h1 phải có kích thước nact x nact"
    sq_ham = pyscf_helper.SQ_Hamiltonian()
    sq_ham.init(h1, h2, C_act, S)
    hf_ene = ene_inact + sq_ham.energy_of_determinant(range(nelec[0]), range(nelec[1]))
    print("Reference Energy: %12.8f" % hf_ene)

    fermi_ham = sq_ham.export_FermionOperator()
    hamiltonian = openfermion.get_sparse_operator(fermi_ham)

    s2 = vqe_methods.Make_S2(n_orbital)

    occupied_list = []
    for i in range(num_elec_a):
        occupied_list.append(i * 2)
    for i in range(num_elec_b):
        occupied_list.append(i * 2 + 1)

    print("Build reference state with %4i alpha and %4i beta electrons" % (num_elec_a, num_elec_b), occupied_list)

    reference_ket = scipy.sparse.csc_matrix(
        openfermion.jw_configuration_state(occupied_list, 2 * n_orbital)).transpose()

    [e, v] = scipy.sparse.linalg.eigsh(hamiltonian.real, 1, which='SA', v0=reference_ket.todense())

    for ei in range(len(e)):
        S2 = v[:, ei].conj().T.dot(s2.dot(v[:, ei]))
        print(" State %4i: %12.8f au  <S2>: %12.8f" % (ei, e[ei] + ene_inact, S2))

    fermi_ham += FermionOperator((), ene_inact)
    pyscf.tools.molden.from_mo(mol, f"{folder_name}/{molecule}_geometry_r{r:.2f}.molden", sq_ham.C)

    pool = operator_pools.singlet_GSD()
    pool.init(n_orbital, num_elec_a, num_elec_b, n_orbital - num_elec_a, n_orbital - num_elec_b)

    adapt_conver = 'norm'
    random.seed(10)

    [e, v, params, n_iter_final, gradcal_totaltime, optimize_totaltime] = vqe_methods.adapt_vqe(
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

with open(OUTPUTPATH, "a") as f:
    pass