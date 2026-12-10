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
#from pyscf.mp import UOBMP2_faster, UOBMP2_downfold, OBMP2_faster, obmp2_faster
import pycmf
from pycmf.OBMP import OBMP2
from pycmf.OBDF import obmp2_downfold
#from pyscf.fci import direct_uhf, direct_spin1, sci_uhf
import scipy
import scipy.linalg
import vqe_methods
import vqe_methods_hkk
import operator_pools
import pyscf_helper 
from tVQE import *
import os
import json
import time
import sys
import minor_helper as minor
import psutil
sys.path.append('/home/vmphuoc/VQE')

lib.param.MAX_MEMORY=40000
print("lib.param.MAX_MEMORY = ", lib.param.MAX_MEMORY)
print("available memory = ",psutil.virtual_memory().available / 1024**3)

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
hot_start = bool(params.get('hot_start', False)) and select_mode != 'grad'
if select_mode == 'fock' and pool_type != 'SD':
    raise ValueError('scheme fock chi chay voi pool SD (dat pool = SD)')
print(f'SELECTION: mode = {select_mode} | pool = {pool_type} | hot_start = {hot_start}')
# Mot so initial guess khac nhu 'atom', 'minao', 'hcore', '1e'...
# Initial guess mac dinh la 'sad' - superposition of atomic densities

mol = gto.Mole()
mol.basis = basis
mol.spin = spin
mol.max_memory = 10000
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

def tenfile(folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2):
  if N2: 
    if orbital == 'hf':
      OUTPUTFILE = f'{molecule}_{n_orbital}o_{basis}_HF_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(gtol):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}_AS_5678910.txt'
      OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
  
  
    elif orbital == 'obmp2':
    
      OUTPUTFILE = f'{molecule}_{n_orbital}o_{basis}_ROBMP2_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(gtol):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}_AS_5678910.txt'
      OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
     
      
  else:
    if orbital == 'hf':
      OUTPUTFILE = f'{molecule}_{n_orbital}o_{basis}_HF_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(gtol):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}.txt'
      OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
     
      
    elif orbital == 'obmp2':
      OUTPUTFILE = f'{molecule}_{n_orbital}o_{basis}_ROBMP2_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(gtol):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}.txt'
      OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
  return OUTPUTFILE, OUTPUTPATH


OUTPUTFILE, OUTPUTPATH = tenfile(folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2)
_tag = select_mode + f'_{pool_type}'
OUTPUTPATH = OUTPUTPATH.replace('.txt', f'_{_tag}.txt')

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)

with open(OUTPUTPATH, "a") as f:
  f.write('\n')

for r in r_array:
  print(f"Bondlength: {r}")
  print(f"ADAPT conervgence threshold: {adapt_thresh}")
  print(f"gtol = {gtol}")
  print(f"ftol = {ftol}")
  print(f"xtol = {xtol}")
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
  n_act = [n_orbital, n_orbital]    # Closed shell -> spin a = spin b
  if N2: 
    n_core = [4,4]
    caslist_a = [5,6,7,8,9,10]   
    caslist_b = [5,6,7,8,9,10]
  elif C2H2:
    n_core = [6,6]
    caslist_a = [5,6,7,8,9,10]   
    caslist_b = [5,6,7,8,9,10]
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
    
  
  print(f'CASLIST_a: {caslist_a} \n CASLIST_b: {caslist_b}')
  
  active_space = (np.array(caslist_a) - 1).tolist()
  num_orbitals = len(active_space)
  
  caslist = [caslist_a, caslist_b]
  
  print('NUMBER OF ACTIVE ORBITALS: ' + str(num_orbitals))
  
  if openshell:
    myuhf = scf.UHF(mol)
    myuhf.init_guess = ini_pyscf_dm
    myuhf.kernel()
  else:
    myrhf = scf.RHF(mol)
    myrhf.init_guess = ini_pyscf_dm
    myrhf.kernel()

  # Suppose closed shell:
  n_electrons = int(sum(myrhf.mo_occ[active_space]))  # Number of electrons in the active space
  print(f'Number of electrons in active space = {n_electrons}')
  
  num_elec_a = (n_electrons + mol.spin) // 2 
  num_elec_b = (n_electrons - mol.spin) // 2 
  
  nelec = (num_elec_a, num_elec_b)
  
  print(f'Number of alpha electrons in active space: {num_elec_a}')
  print(f'Number of beta electrons in active space: {num_elec_b}')
  
  #============================== FCI ==============================

  #cisolver = fci.FCI(mol, myscf.mo_coeff)
  #efci, fcivec = cisolver.kernel()
  #print("PYSCF: FCI energy: %12.8f" %(efci))
  
  #==============================RHF/UHF + CASCI==============================
  
  if orbital == 'hf':
    print("USING HARTREE-FOCK ORBITALS")
    if openshell:
      cas = mcscf.CASCI(myuhf, n_act[0], nelec)
      Cact = cas.sort_mo(active_space, base=0)
      #print(Cact)
    else:
      cas = mcscf.CASCI(myrhf, n_act[0], nelec)
      Cact = cas.sort_mo(active_space, base=0)
      print(f'Cact.shape = {Cact.shape}')
      
  elif orbital == 'obmp2':
    print("USING OBMP2 ORBITALS")
    if openshell:
      obmp2 = OBMP2(myuhf)
      obmp2.second_order = True
      obmp2.kernel()
      cas = mcscf.CASCI(myuhf, n_act[0], nelec)
      Cact = cas.sort_mo(active_space, base=0)
      #print(Cact)
    else:
      obmp2 = OBMP2(myrhf)
      obmp2.second_order = True
      obmp2.kernel()
      cas = mcscf.CASCI(myrhf, n_act[0], nelec)  
      Cact = cas.sort_mo(active_space, base=0)
      print(f'Cact.shape = {Cact.shape}')
  else: 
    raise ValueError(f"Unsupported orbital type: {orbital}")
  
  h1, ene_in_act = cas.get_h1cas(Cact)
  h2 = ao2mo.restore(1, cas.get_h2cas(Cact), n_act[0])
  
  print(f'h1.shape: {h1.shape} \n h2.shape: {h2.shape}')
  
  #==============================ADAPT-VQE==============================
  
  if openshell:
    S = myuhf.get_ovlp()
  else:
    S = myrhf.get_ovlp()
    
  sq_ham = pyscf_helper.SQ_Hamiltonian()
  sq_ham.init(h1, h2, Cact, S)
  #print(f'h2aa: {h2aa.shape()}')
  hf_ene = ene_in_act + sq_ham.energy_of_determinant(range(nelec[0]),range(nelec[1]))
  print("HF Energy (CASCI): %12.8f" %hf_ene)
  
  fermi_ham  = sq_ham.export_FermionOperator()
  fermi_ham += FermionOperator((),ene_in_act)
  hamiltonian = openfermion.get_sparse_operator(fermi_ham)
  
  s2 = vqe_methods.Make_S2(n_orbital)
  
  occupied_list = []
  for i in range(num_elec_a):
      occupied_list.append(i*2)
  for i in range(num_elec_b):
      occupied_list.append(i*2+1)
   
  print(" Build reference state with %4i alpha and %4i beta electrons" %(num_elec_a,num_elec_b), occupied_list)
  
  reference_ket = scipy.sparse.csc_matrix(openfermion.jw_configuration_state(occupied_list, 2*n_orbital)).transpose()
  print(f'REF KET Hartree-Fock: {reference_ket}')
  
  [e,v] = scipy.sparse.linalg.eigsh(hamiltonian.real,1,which='SA',v0=reference_ket.todense())
  
  for ei in range(len(e)):
    S2 = v[:,ei].conj().T.dot(s2.dot(v[:,ei])) 
    print(" State %4i: %12.8f au  <S2>: %12.8f" %(ei,e[ei]+ene_in_act,S2))
  
  '''
  hamil = openfermion.get_sparse_operator(fermi_ham) 
  with open('fermi_ham.txt', 'a') as f:
    f.write(str(hamil))
  '''
  pyscf.tools.molden.from_mo(mol, f"/home/vmphuoc/VQE/JMOL/{molecule}/{molecule}_{r:.2f}_{basis}.molden", sq_ham.C)
  
  pool = operator_pools.singlet_SD() if pool_type == 'SD' else operator_pools.singlet_GSD()
  pool.init(n_orbital, num_elec_a, num_elec_b, n_orbital - num_elec_a, n_orbital - num_elec_b)
  
  adapt_conver= 'norm' 
  random.seed(10)
  vqe_methods.max_memory = 10000
  eps_act = np.asarray(myrhf.mo_energy)[active_space] if not openshell else np.asarray(myuhf.mo_energy[0])[active_space]
  spin_energies = np.repeat(eps_act, 2)
  [e,v,params,n_iter_final, gradcal_totaltime, optimize_totaltime] = vqe_methods_hkk.adapt_vqe(fermi_ham, pool, reference_ket, adapt_conver, adapt_thresh, 
                                      gtol, ftol, xtol, adapt_maxiter,
                                      psi4_filename   = "psi4_%12.12f"%random.random(),
                                      spin_energies   = spin_energies,
                                      select_mode     = select_mode,
                                      hot_start       = hot_start)
  
  print("Final ADAPT-VQE energy: %12.16f" %e)
  print("<S^2> of final state  : %12.8f" %(v.conj().T.dot(s2.dot(v))[0,0].real))
  
  end = time.time()
  elapsed_time = end - start
  
  with open(OUTPUTPATH, "a") as f:
    f.write(f"{r:>4.2f} {e:>10.16f} HF_ene: {hf_ene:>10.16f} total_runtime: {elapsed_time:>10.2f} gradcal_time: {gradcal_totaltime:>10.2f} optimize_time: {optimize_totaltime:>10.2f} {n_iter_final + 1:4d} TotalNorm_threshold: 1e{math.log10(adapt_thresh):.0f} gtol: 1e{math.log10(gtol):.0f}  ftol: 1e{math.log10(ftol):.0f}  xtol: 1e{math.log10(xtol):.0f} \n")
   
with open(OUTPUTPATH, "a") as f:
  f.write('\n ------------------------------ \n')