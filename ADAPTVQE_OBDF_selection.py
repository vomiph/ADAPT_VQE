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
#from pyscf.mp import UOBMP2_faster, UOBMP2_downfold, OBMP2_faster, obmp2_faster, ROBMP2_downfold
#from pyscf.fci import direct_uhf, direct_spin1, sci_uhf
import sys
sys.path.insert(0, '/home/vmphuoc/pyCMF/src/')
from pycmf.OBMP import OBMP2
from pycmf.OBDF import OBMP2_downfold
import scipy
import scipy.linalg
import vqe_methods
import vqe_methods_hkk
import operator_pools
import time
import pyscf_helper 
from tVQE import *
import os
import json
import time
import minor_helper as minor
import psutil
sys.path.append('/home/vmphuoc/VQE')

'''
lib.param.MAX_MEMORY=50000
print("lib.param.MAX_MEMORY = ", lib.param.MAX_MEMORY)
print("available memory = ",psutil.virtual_memory().available / 1024**3)
'''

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
        params.update(data.get("SELECTION", {}))
        return params
        
    except json.JSONDecodeError:
        print(f"ERROR: Invalid input file. Please check file: {inputfile}.")
        return None
    except Exception as e:
        print(f"ERROR when reading inout file {inputfile}: {e}")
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
pool_type = params.get('pool', 'GSD')
select_mode = 'grad'
for _m in ('exact', 'fock'):
    if params.get(_m, False):
        select_mode = _m
energy_source = params.get('energy_source', 'obmp2')   # 'active_fock' | 'obmp2'
hot_start = bool(params.get('hot_start', False)) and select_mode != 'grad'
if select_mode == 'fock' and pool_type != 'SD':
    raise ValueError('scheme fock chi chay voi pool SD (dat pool = SD)')
print(f'SELECTION: mode = {select_mode} | pool = {pool_type} | energy_source = {energy_source} | hot_start = {hot_start}')

# Mot so initial guess khac nhu 'atom', 'minao', 'hcore', '1e'...
# Initial guess mac dinh la 'sad' - superposition of atomic densities

mol = gto.Mole()
mol.basis = basis
mol.spin = spin
mol.max_memory=10000
print("mol.max_memory =", mol.max_memory)

H2 = False
H4 = False
H6 = False
H6ring = False
H4lattice = False
H6lattice = False
LiH = False
BeH2 = False
N2 = False
C2H2 = False
H2O = False
n_atoms = 0
folder_name = "" 

n_atoms, folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2, H2O = minor.pick(molecule)

folder_name += "_DF"

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)

def tenfile(folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2):
  if N2: 
      OUTPUTFILE = f'{molecule}_DownFold_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(gtol):.0f}_AS_5678910.txt'
      OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
      OUTPUT_HF = os.path.join(folder_name, f'{molecule}_HF_DownFold_ROBMP2_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(gtol):.0f}_AS_5678910.txt')
      
  else:
      OUTPUTFILE = f'{molecule}_DownFold_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(gtol):.0f}.txt'
      OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
      OUTPUT_HF = os.path.join(folder_name, f'{molecule}_HF_DownFold_ROBMP2_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(gtol):.0f}.txt')
      
  return OUTPUTFILE, OUTPUTPATH

def active_fock(h1, h2, nocc):
    """Fock dong vo: f_pq = h_pq + sum_j [2 (pq|jj) - (pj|jq)]   (h2 o ky hieu chemist (pq|rs))."""
    h1 = np.asarray(h1)
    h2 = np.asarray(h2)
    return (h1
            + 2.0 * np.einsum('pqjj->pq', h2[:, :, :nocc, :nocc])
            - np.einsum('pjjq->pq', h2[:, :nocc, :nocc, :]))


def closed_shell_det_energy(h1, h2, nocc):
    """E(det) = 2 sum_i h_ii + sum_ij [2 (ii|jj) - (ij|ji)]  (khong gom ene_inact)."""
    h1 = np.asarray(h1)
    h2 = np.asarray(h2)
    e1 = 2.0 * np.trace(h1[:nocc, :nocc])
    j = np.einsum('iijj->', h2[:nocc, :nocc, :nocc, :nocc])
    k = np.einsum('ijji->', h2[:nocc, :nocc, :nocc, :nocc])
    return e1 + 2.0 * j - k


def build_spin_energies(h1, h2, nocc, n_orb, e_det_ref, obmp2_energies, source, is_open_shell, tol=1e-6):
    """Tra ve (spin_energies, nguon_thuc_su_dung). Thu tu spin-orbital: 0a,0b,1a,1b,..."""
    if source == 'active_fock' and not is_open_shell:
        try:
            h2a = np.asarray(h2)
            if h2a.shape == (n_orb,) * 4:
                e_chk = closed_shell_det_energy(h1, h2a, nocc)
                if abs(e_chk - e_det_ref) < tol:
                    f_act = active_fock(h1, h2a, nocc)
                    off = np.max(np.abs(f_act - np.diag(np.diag(f_act))))
                    print(f"Active Fock OK (E_det check {e_chk:.10f} vs {e_det_ref:.10f}); "
                          f"max |off-diagonal| = {off:.3e}")
                    print("  diag(f_act) =", np.round(np.diag(f_act), 6))
                    return np.repeat(np.diag(f_act), 2), 'active_fock'
                print(f"WARNING: E_det check FAILED ({e_chk:.10f} vs {e_det_ref:.10f}): h2 co the khong phai "
                      f"ky hieu chemist. Quay ve obmp2.mo_energy.")
            else:
                print(f"WARNING: h2 shape {h2a.shape} khong phai ({n_orb},)*4. Quay ve obmp2.mo_energy.")
        except Exception as ex:
            print(f"WARNING: khong dung duoc Fock active ({ex}). Quay ve obmp2.mo_energy.")
    elif source == 'active_fock' and is_open_shell:
        print("WARNING: Fock active chi cai dat cho dong vo. Dung obmp2.mo_energy.")
    return np.repeat(np.asarray(obmp2_energies), 2), 'obmp2'



for r in r_array:
  print(f"Bondlength: {r:.2f}")
  print(f"ADAPT Norm convergence threshold: {adapt_thresh}")
  print(f"ADAPT optimizer gradient threshold gtol: {gtol}")
  print(f"ADAPT param (CUT) threshold: {param_thresh}")
  start = time.time()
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
    ['H', (0.0, -r * np.sin(half_angle_rad), r * np.cos(half_angle_rad))]]
  else: 
    raise ValueError(f"Unsupported molecule: {molecule}")

  mol.build()
  
  OUTPUTFILE, OUTPUTPATH = tenfile(folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2)
  _tag = select_mode + f'_{pool_type}' + (f'_{energy_source}' if select_mode == 'fock' else '')
  OUTPUTPATH = OUTPUTPATH.replace('.txt', f'_{_tag}.txt')
  with open(OUTPUTPATH, "a") as f:
    f.write('\n')
  #with open(OUTPUT_HF, "a") as f:
    f.write('\n')
  #with open(OUTPUT_CUT, "a") as f:
    f.write('\n')
    
  n_act = [n_orbital, n_orbital]    # Closed shell -> spin a = spin b
  if N2: 
    n_core = [4,4]
    caslist_a = [5,6,7,8,9,10]   
    caslist_b = [5,6,7,8,9,10]
  elif C2H2:
    n_core = [6,6]
  elif LiH:
    n_core = [0,0]
    if n_orbital == 8:
      caslist_a = [1,2,3,6,7,15,16,19]   
      caslist_b = [1,2,3,6,7,15,16,19]
    elif n_orbital == 6:
      caslist_a = [1,2,6,15,16,19]   
      caslist_b = [1,2,6,15,16,19]
    elif n_orbital == 4:
      caslist_a = [1,2,3,7]   
      caslist_b = [1,2,3,7]
  elif H2O:
    n_core = [2,2]
    caslist_a = [3,4,5,6,7,8]   
    caslist_b = [3,4,5,6,7,8]
  else:
    n_core = [0,0]    
    caslist_a = list(range(n_core[0] + 1, n_act[0] + n_core[0] + 1))    
    caslist_b = list(range(n_core[1] + 1, n_act[1] + n_core[1] + 1))
               
  num_particles = [n_atoms//2, n_atoms - n_atoms//2]  # Closed shell -> num_particles_a = num_particles_b
  print(H2O)
  print(caslist_a)
  print('NUMBER OF ACTIVE ORBITALS: ' + str(n_orbital))
  caslist = [caslist_a, caslist_b]
  
  active_space = (np.array(caslist_a) - 1).tolist()
  num_orbitals = len(active_space)
  
  #==============================Thong tin dau vao==============================
  
  if openshell:
    myuhf = scf.UHF(mol)
    myuhf.init_guess = ini_pyscf_dm
    myuhf.kernel()
  else:
    myrhf = scf.RHF(mol)
    myrhf.init_guess = ini_pyscf_dm
    myrhf.kernel()
    
  n_electrons = int(sum(myrhf.mo_occ[active_space]))  # Number of electrons in the active space
  print(f'Number of electrons in active space = {n_electrons}')
  
  num_elec_a = (n_electrons + mol.spin) // 2 
  num_elec_b = (n_electrons - mol.spin) // 2 
  nelec = (num_elec_a, num_elec_b)
  
  print("USING OBMP2 ORBITALS")
  if openshell:
    obmp2 = OBMP2(myuhf)
    obmp2.second_order = True
    obmp2.kernel()
    cas = mcscf.CASCI(obmp2, n_act[0], nelec)
    Cact = cas.sort_mo(active_space, base=0)
    #print(Cact)
  else:
    obmp2 = OBMP2(myrhf)
    obmp2.second_order = True
    obmp2.kernel()
    cas = mcscf.CASCI(obmp2, n_act[0], nelec)  
    Cact = cas.sort_mo(active_space, base=0)
    #print(Cact)
  
  
  ''' 
  n_frozen = nocc_inact[0]
  print('n_frozen: '+str(n_frozen))
  
  active_space = range(n_frozen, nocc_inact[0]+n_act[0])
  print('active_space: '+str(active_space))
  
  num_orbitals = len(active_space)
  print('num_orbitals: ' + str(num_orbitals))
  
  myscf = pyscf.scf.RHF(mol).run()
  
  n_electrons = int(sum(myscf.mo_occ[active_space]))
  print('n_electrons: '+ str(n_electrons))
  
  num_elec_a = (n_electrons + mol.spin) // 2 
  num_elec_b = (n_electrons - mol.spin) // 2 
  nelec = (num_elec_a, num_elec_b)
  print('mol.spin: '+str(mol.spin))
  print('num_elec_a: '+str(num_elec_a))
  print('num_elec_b: '+str(num_elec_b))
  
  nalpha, nbeta = num_particles
  norb = n_act[0]

  myrhf = scf.RHF(mol)
  myrhf.kernel()
  
  robmp = OBMP2_faster(myrhf)
  robmp.second_order = True
  robmp.kernel()

  mycas = pyscf.mcscf.CASCI(myrhf, ncas=n_act[0], nelecas=sum(nelec))
  
  '''
  Cact = cas.sort_mo(active_space, base=0)
  #==============================Dfold==============================
  print("Downfold starts")
  print(f' = {Cact.shape}')
  print(f'num_particles[0] = {num_particles[0]}')
  nocc_act = (n_atoms - sum(n_core))//2
  print(f'nocc_act = {nocc_act}')
  robact = OBMP2_downfold(myrhf, nact=n_act[0], nocc_act=nocc_act)
  robact.mo_coeff = Cact
  robact.mo_energy = obmp2.mo_energy
  robact.c0_tot = getattr(obmp2, "c0_tot", None)
  robact.ene_tot = getattr(obmp2, "ene_tot", None)
  robact.fock_hf = getattr(obmp2, "fock_hf", None)
  robact.c1 = getattr(obmp2, "c1", None)
  robact.second_order = True 
  
  robact.tmp1 = obmp2.tmp1
  robact.tmp1_bar = obmp2.tmp1_bar
  robact.kernel()

  h1mo_act_eff = robact.h1mo_act_eff   
  h2mo_act = robact.h2mo_act   
  ene_inact = robact.ene_inact 
  #nuclear_repulsion_energy=ene_inact
  
  #h1a, h1b = h1mo_act_eff
  #h2aa = h2mo_act[0]
  #h2ab = h2mo_act[1]
  #h2bb = h2mo_act[3]

  h1 = h1mo_act_eff
  h2 = h2mo_act
  
  mf = scf.RHF(mol).run()
  S = mf.get_ovlp()
  #print(np.array(mo_sorted).shape)
  #print(np.array(mo_sorted)[0,nocc_inact[0] : nocc_inact[0]+n_act[0], nocc_inact[0] : nocc_inact[0]+n_act[0]].shape)
  #Cact=mo_sorted
  #print(np.array(mo_sorted)[0,nocc_inact[0] : nocc_inact[0]+n_act[0], nocc_inact[0] : nocc_inact[0]+n_act[0]].shape)
  #print(Cact.shape)
  
  sq_ham = pyscf_helper.SQ_Hamiltonian()
  sq_ham.init(h1, h2, Cact, S)
  hf_ene = ene_inact + sq_ham.energy_of_determinant(range(nelec[0]),range(nelec[1]))
  print("HF Energy: %12.8f" %hf_ene)
  
  fermi_ham  = sq_ham.export_FermionOperator()
  hamiltonian = openfermion.get_sparse_operator(fermi_ham)
  
  s2 = vqe_methods.Make_S2(n_orbital)
  
  occupied_list = []
  for i in range(num_elec_a):
      occupied_list.append(i*2)
  for i in range(num_elec_b):
      occupied_list.append(i*2+1)
  
  print(" Build reference state with %4i alpha and %4i beta electrons" %(num_elec_a,num_elec_b), occupied_list)
  
  reference_ket = scipy.sparse.csc_matrix(openfermion.jw_configuration_state(occupied_list, 2*n_orbital)).transpose()
  
  [e,v] = scipy.sparse.linalg.eigsh(hamiltonian.real,1,which='SA',v0=reference_ket.todense())
  
      
  for ei in range(len(e)):
      S2 = v[:,ei].conj().T.dot(s2.dot(v[:,ei]))
      print(" State %4i: %12.8f au  <S2>: %12.8f" %(ei,e[ei]+ene_inact,S2))
  
  fermi_ham += FermionOperator((),ene_inact)
  pyscf.tools.molden.from_mo(mol, "full.molden", sq_ham.C)
  
  pool = operator_pools.singlet_SD() if pool_type == 'SD' else operator_pools.singlet_GSD()
  pool.init(n_orbital, num_elec_a, num_elec_b, n_orbital - num_elec_a, n_orbital - num_elec_b)
  
  adapt_conver= 'norm'
  random.seed(10)
  e_det_ref = sq_ham.energy_of_determinant(range(nelec[0]), range(nelec[1]))
  spin_energies, _src = build_spin_energies(h1, h2, num_elec_a, n_orbital, e_det_ref,
                                            obmp2.mo_energy[active_space], energy_source, openshell)
  print('spin energies source used:', _src)
  [e,v,params,n_iter_final, gradcal_totaltime, optimize_totaltime] = vqe_methods_hkk.adapt_vqe(fermi_ham, pool, reference_ket, adapt_conver, adapt_thresh, 
                                       gtol, ftol, xtol, adapt_maxiter,
                                      psi4_filename   = "psi4_%12.12f"%random.random(),
                                      spin_energies   = spin_energies,
                                      select_mode     = select_mode,
                                      hot_start       = hot_start)
  
                                      
  print(" Final ADAPT-VQE energy: %12.15f" %e)
  print(" <S^2> of final state  : %12.8f" %(v.conj().T.dot(s2.dot(v))[0,0].real))
  
  end = time.time()
  elapsed_time = end - start
  with open(OUTPUTPATH, "a") as f:
    f.write(f"{r:>4.2f} {e:>10.16f} ref_ene: {hf_ene:>10.16f} total_runtime: {elapsed_time:>10.2f} gradcal_time: {gradcal_totaltime:>10.2f} optimize_time: {optimize_totaltime:>10.2f} {n_iter_final + 1:4d} TotalNorm_threshold: 1e{math.log10(adapt_thresh):.0f} gtol: 1e{math.log10(gtol):.0f} \n")
  
with open(OUTPUTPATH, "a") as f:
  f.write('\n ------------------------------ \n')