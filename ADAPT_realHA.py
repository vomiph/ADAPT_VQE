import warnings
import numpy as np
import math
import random
import openfermion 
from openfermion import *
import pyscf
from pyscf import lib
from pyscf import gto, scf, mcscf, fci, ao2mo, lo, cc
from pyscf.cc import ccsd
from pyscf.tools import molden
from pycmf.OBMP import OBMP2
from pycmf.OBDF import obmp2_downfold
import scipy
import scipy.linalg
import operator_pools
import pyscf_helper 
from tVQE import *
import os
import json
import time
import sys
import minor_helper as minor
import psutil

# Import native SciPy HA-ADAPT-VQE engine
from vqe_methods_realHA import HA_OpenFermion_Study

sys.path.append('/home/vmphuoc/VQE')

lib.param.MAX_MEMORY = 40000
print("lib.param.MAX_MEMORY = ", lib.param.MAX_MEMORY)
print("available memory = ", psutil.virtual_memory().available / 1024**3)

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
    except Exception as e:
        print(f"ERROR when reading input file {inputfile}: {e}")
        return None

params = load_parameters(INPUTFILE)      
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

mol = gto.Mole()
mol.basis = basis
mol.spin = spin
mol.max_memory = 10000
print("mol.max_memory =", mol.max_memory)

n_atoms, folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2, H2O = minor.pick(molecule)
folder_name += "_realHA"

def tenfile(folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2):
    tag = "HA_ADAPT"
    if N2: 
        if orbital == 'hf':
            OUTPUTFILE = f'{molecule}_{n_orbital}o_{basis}_HF_{tag}_Thre=1e{math.log10(adapt_thresh):.0f}_AS_5678910.txt'
        elif orbital == 'obmp2':
            OUTPUTFILE = f'{molecule}_{n_orbital}o_{basis}_ROBMP2_{tag}_Thre=1e{math.log10(adapt_thresh):.0f}_AS_5678910.txt'
    else:
        if orbital == 'hf':
            OUTPUTFILE = f'{molecule}_{n_orbital}o_{basis}_HF_{tag}_Thre=1e{math.log10(adapt_thresh):.0f}.txt'
        elif orbital == 'obmp2':
            OUTPUTFILE = f'{molecule}_{n_orbital}o_{basis}_ROBMP2_{tag}_Thre=1e{math.log10(adapt_thresh):.0f}.txt'
    OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
    return OUTPUTFILE, OUTPUTPATH

OUTPUTFILE, OUTPUTPATH = tenfile(folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2)

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)

with open(OUTPUTPATH, "a") as f:
    f.write('\n')

HA_LOG_PATH = f"{molecule}.txt"
print(f"Molecule: {molecule}")
for point_idx, r in enumerate(r_array):
    print(f"\n==========================================")
    print(f"Bondlength: {r}")
    print(f"ADAPT convergence threshold: {adapt_thresh}")
    start = time.time()
    
    # 1. Molecular geometry specification
    if H2:
        mol.atom = [['H', (0, 0, 0)], ['H', (0, 0, r)]]
    elif H4:
        mol.atom = [['H', (0, 0, 0)], ['H', (0, 0, r)], ['H', (0, 0, 2*r)], ['H', (0, 0, 3*r)]]
    elif H6:
        mol.atom = [['H', (0, 0, 0)], ['H', (0, 0, r)], ['H', (0, 0, 2*r)], ['H', (0, 0, 3*r)], ['H', (0, 0, 4*r)], ['H', (0, 0, 5*r)]]
    elif H6ring:
        mol.atom = [['H', (0, r*np.cos(k*2*np.pi/6), r*np.sin(k*2*np.pi/6))] for k in range(n_atoms)]
    elif H4lattice:
        mol.atom = [['H', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)], ['H', (r, 0.0, 0.0)], ['H', (r, r, 0.0)]]
    elif H6lattice:
        mol.atom = [['H', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)], ['H', (0, 2*r, 0.0)], ['H', (r, 0.0, 0.0)], ['H', (r, r, 0.0)], ['H', (r, 2*r, 0.0)]]
    elif LiH:
        mol.atom = [['Li', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)]]
    elif N2:
        mol.atom = [['N', (0.0, 0.0, 0.0)], ['N', (0.0, 0.0, r)]]
    elif BeH2:  
        mol.atom = [['Be', (0.0, 0.0, 0.0)], ['H', (0.0, 0.0, r)], ['H', (0.0, 0.0, -r)]]
    elif C2H2:
        CH_bond = 1.06
        mol.atom = [['C', (0.0, 0.0, -r)], ['C', (0.0, 0.0, r)], ['H', (0.0, 0.0, -r - CH_bond)], ['H', (0.0, 0.0, r + CH_bond)]]
    elif H2O:
        angle_deg = 104.5
        half_angle_rad = np.radians(angle_deg / 2.0)
        mol.atom = [
            ['O', (0.0, 0.0, 0.0)],
            ['H', (0.0,  r * np.sin(half_angle_rad), r * np.cos(half_angle_rad))],
            ['H', (0.0, -r * np.sin(half_angle_rad), r * np.cos(half_angle_rad))]
        ]
    else: 
        raise ValueError(f"Unsupported molecule: {molecule}")
    
    mol.build()
    n_act = [n_orbital, n_orbital]
    
    # 2. Active space indices
    if N2 or C2H2:
        caslist_a = [5, 6, 7, 8, 9, 10]
        caslist_b = [5, 6, 7, 8, 9, 10]
    elif LiH:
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
        caslist_a = [3, 4, 5, 6, 7, 8]
        caslist_b = [3, 4, 5, 6, 7, 8]
    else:
        caslist_a = list(range(1, n_act[0] + 1))
        caslist_b = list(range(1, n_act[1] + 1))
    
    active_space = (np.array(caslist_a) - 1).tolist()
    num_orbitals = len(active_space)
    
    if openshell:
        myuhf = scf.UHF(mol)
        myuhf.init_guess = ini_pyscf_dm
        myuhf.kernel()
    else:
        myrhf = scf.RHF(mol)
        myrhf.init_guess = ini_pyscf_dm
        myrhf.kernel()

    n_electrons = int(sum(myrhf.mo_occ[active_space]))
    num_elec_a = (n_electrons + mol.spin) // 2 
    num_elec_b = (n_electrons - mol.spin) // 2 
    nelec = (num_elec_a, num_elec_b)
    
    # 3. CASCI integrals calculation
    if orbital == 'hf':
        cas = mcscf.CASCI(myuhf if openshell else myrhf, n_act[0], nelec)
        Cact = cas.sort_mo(active_space, base=0)
    elif orbital == 'obmp2':
        obmp2 = OBMP2(myuhf if openshell else myrhf)
        obmp2.second_order = True
        obmp2.kernel()
        cas = mcscf.CASCI(myuhf if openshell else myrhf, n_act[0], nelec)
        Cact = cas.sort_mo(active_space, base=0)
        
    h1, ene_in_act = cas.get_h1cas(Cact)
    h2 = ao2mo.restore(1, cas.get_h2cas(Cact), n_act[0])

    # CASCI-FCI reference energy within the active space, used only to let
    # the pruning threshold self-correct (see HA_OpenFermion_Study.
    # _prune_check). This adds one extra CI diagonalization per bond
    # length; if it becomes too slow for a large active space, it is safe
    # to skip -- just leave fci_energy as None below and the adaptive
    # tightening of prune_tol is simply skipped (everything else runs the
    # same way).
    try:
        cas_fci = mcscf.CASCI(myuhf if openshell else myrhf, n_act[0], nelec)
        e_tot_fci, *_ = cas_fci.kernel(Cact)
        fci_energy = e_tot_fci
        print(f"CASCI-FCI reference energy: {fci_energy:>10.16f} au")
    except Exception as ex:
        print(f"WARNING: could not compute CASCI-FCI reference energy ({ex}); "
              f"adaptive pruning threshold self-correction will be skipped.")
        fci_energy = None
    
    # 4. Second-quantized Hamiltonian and Reference State
    S = (myuhf if openshell else myrhf).get_ovlp()
    sq_ham = pyscf_helper.SQ_Hamiltonian()
    sq_ham.init(h1, h2, Cact, S)
    hf_ene = ene_in_act + sq_ham.energy_of_determinant(range(nelec[0]), range(nelec[1]))
    
    fermi_ham = sq_ham.export_FermionOperator()
    fermi_ham += FermionOperator((), ene_in_act)
    
    occupied_list = []
    for i in range(num_elec_a):
        occupied_list.append(i * 2)
    for i in range(num_elec_b):
        occupied_list.append(i * 2 + 1)
        
    reference_ket = scipy.sparse.csc_matrix(
        openfermion.jw_configuration_state(occupied_list, 2 * n_orbital)
    ).transpose()
    
    # 5. Build Operator Pool
    pool = operator_pools.singlet_GSD()
    pool.init(n_orbital, num_elec_a, num_elec_b, n_orbital - num_elec_a, n_orbital - num_elec_b)
    
    # ==========================================
    # 6. EXECUTE HA-ADAPT-VQE SCIPY ENGINE
    # ==========================================
    print(">>> Running HA-ADAPT-VQE (Native OpenFermion/SciPy)...")
    t_opt_start = time.time()
    
    ha_solver = HA_OpenFermion_Study(
        fermi_ham=fermi_ham,
        n_orbitals=n_orbital,
        reference_ket=reference_ket,
        pool=pool,
        max_iter=adapt_maxiter,
        tol=adapt_thresh,
        gtol=gtol,
        fci_energy=fci_energy,
        hf_energy=hf_ene
    )

    e, v_final = ha_solver.run()
    optimize_totaltime = ha_solver.total_optimize_time
    gradcal_totaltime = ha_solver.total_gradcal_time
    n_iter_final = len(ha_solver.ansatz_ops)
    total_mcounts = ha_solver.mcounts[-1] if ha_solver.mcounts else 0

    if e is None:
        # The adaptive loop exited on its very first iteration (norm of the
        # candidate thetas was already below tol) -- e.g. HF is already a
        # stationary point for every operator in the (filtered) pool.
        # Guard against crashing on `{None:12.16f}` and fall back to the HF
        # energy so the output line for this bond length is still valid.
        print("WARNING: HA-ADAPT-VQE added no operators (converged immediately at HF). "
              "Falling back to the HF energy for this point.")
        e = hf_ene
        n_iter_final = 0
        total_mcounts = 0

    print(f"Final HA-ADAPT-VQE energy: {e:12.16f} au")
    print(f"Total ansatz size: {n_iter_final} operators")
    print(f"Total measurement counts: {total_mcounts}")

    # Log energys/errors/mcounts/size_his for this point into the shared
    # JSON file, in the same {method: {point_N: {...}}} schema vqe_methods.py
    # uses, under method="ha_adapt" so it lines up with read_data()/
    # draw_errors()/draw_mcounts().
    ha_solver.save_log(HA_LOG_PATH, point=point_idx)
    print(f"HA-ADAPT-VQE log for point_{point_idx} written to {HA_LOG_PATH}")
    
    end = time.time()
    elapsed_time = end - start
    
    # 7. Write outputs
    with open(OUTPUTPATH, "a") as f:
        f.write(f"{r:>4.2f} {e:>10.16f} HF_ene: {hf_ene:>10.16f} total_runtime: {elapsed_time:>10.2f} "
                f"gradcal_time: {gradcal_totaltime:>10.2f} optimize_time: {optimize_totaltime:>10.2f} "
                f"{n_iter_final:4d} mcounts: {total_mcounts:<8d} TotalNorm_threshold: 1e{math.log10(adapt_thresh):.0f} gtol: 1e{math.log10(gtol):.0f} \n")

with open(OUTPUTPATH, "a") as f:
    f.write('\n ------------------------------ \n')