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
from pyscf.mp import UOBMP2_faster, UOBMP2_downfold, OBMP2_faster, obmp2_faster, ROBMP2_downfold
from pyscf.fci import direct_uhf, direct_spin1, sci_uhf
import scipy
import scipy.linalg
import vqe_methods 
import operator_pools
import time
import pyscf_helper 
from tVQE import *
import os
import json
import time
import sys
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

# Mot so initial guess khac nhu 'atom', 'minao', 'hcore', '1e'...
# Initial guess mac dinh la 'sad' - superposition of atomic densities

mol = gto.Mole()
mol.basis = basis
mol.spin = spin
mol.max_memory=10000
print("mol.max_memory =", mol.max_memory)

H6ring = False
H4lattice = False
H6lattice = False 
n_atoms = 0
folder_name = ""

n_atoms, folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2 = minor.pick(molecule)


def tenfile(folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2):
  if N2: 
    if orbital == 'hf':
      OUTPUTFILE = f'{molecule}_DownFold_CUT_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}_AS_5678910.txt'
      OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
      OUTPUT_HF = os.path.join(folder_name, f'{molecule}_HF_DownFold_CUT_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}_AS_5678910.txt')
      OUTPUT_CUT = os.path.join(folder_name, f'{molecule}_DownFold_CUT_DISCARDED_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}_AS_5678910.txt')
    elif orbital == 'obmp2':
      OUTPUTFILE = f'{molecule}_DownFold_CUT_{n_orbital}o_{basis}_ROBMP2_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}_AS_5678910.txt'
      OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
      OUTPUT_HF = os.path.join(folder_name, f'{molecule}_HF_DownFold_CUT_ROBMP2_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}_AS_5678910.txt')
      OUTPUT_CUT = os.path.join(folder_name, f'{molecule}_DownFold_CUT_ROBMP2_DISCARDED_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}_AS_5678910.txt')
  else:
    if orbital == 'hf':
      OUTPUTFILE = f'{molecule}_DownFold_CUT_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}.txt'
      OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
      OUTPUT_HF = os.path.join(folder_name, f'{molecule}_HF_DownFold_CUT_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}.txt')
      OUTPUT_CUT = os.path.join(folder_name, f'{molecule}_DownFold_CUT_DISCARDED_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}.txt')
    elif orbital == 'obmp2':
      OUTPUTFILE = f'{molecule}_DownFold_CUT_{n_orbital}o_{basis}_ROBMP2_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}.txt'
      OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
      OUTPUT_HF = os.path.join(folder_name, f'{molecule}_HF_DownFold_CUT_ROBMP2_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}.txt')
      OUTPUT_CUT = os.path.join(folder_name, f'{molecule}_DownFold_CUT_ROBMP2_DISCARDED_{n_orbital}o_{basis}_NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(theta_thresh):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}.txt')
    return OUTPUTFILE, OUTPUTPATH, OUTPUT_HF, OUTPUT_CUT

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)

with open(OUTPUTPATH, "a") as f:
  f.write('\n')
with open(OUTPUT_HF, "a") as f:
  f.write('\n')

for r in r_array:
  start = time.time()  
  if H6ring:
    mol.atom = [['H', (0, r*np.cos(k*2*np.pi/6), r*np.sin(k*2*np.pi/6))] for k in range(n_atoms)]
  elif H4lattice:
    mol.atom = [['H', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)], ['H', (r, 0.0, 0.0)], ['H', (r, r, 0.0)]]
  elif H6lattice:
    mol.atom = [['H', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)], ['H', (0, 2*r, 0.0)], ['H', (r, 0.0, 0.0)], ['H', (r, r, 0.0)], ['H', (r, 2*r, 0.0)]]
  else:
    mol.atom = [['H', (0.0, 0.0, i * r)] for i in range(n_atoms)]

  mol.build()
  
  n_act = [n_orbital, n_orbital]
  nocc_inact = [0, 0]     
  num_particles = [n_atoms//2, n_atoms - n_atoms//2]   # 2 electron: 1 alpha, 1 beta
  caslist_a = list(range(nocc_inact[0]+1,n_act[0]+nocc_inact[0]+1))
 
  caslist_b = caslist_a
  caslist = [caslist_a, caslist_b]
  #==============================Thong tin dau vao==============================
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
  mo_sorted = mcscf.sort_mo(mycas, robmp.mo_coeff, caslist_a)
  
  #==============================Dfold==============================
  
  robact = ROBMP2_downfold(myrhf, nact=n_act[0], nocc_act=num_particles[0])
  robact.mo_coeff = mo_sorted
  robact.mo_energy = robmp.mo_energy
  robact.c0_tot = getattr(robmp, "c0_tot", None)
  robact.ene_tot = getattr(robmp, "ene_tot", None)
  robact.fock_hf = getattr(robmp, "fock_hf", None)
  robact.c1 = getattr(robmp, "c1", None)
  robact.second_order = True 
  
  robact.tmp1 = robmp.tmp1
  robact.tmp1_bar = robmp.tmp1_bar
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
  Cact=mo_sorted
  #print(np.array(mo_sorted)[0,nocc_inact[0] : nocc_inact[0]+n_act[0], nocc_inact[0] : nocc_inact[0]+n_act[0]].shape)
  #print(Cact.shape)
  
  sq_ham = pyscf_helper.SQ_Hamiltonian()
  sq_ham.init(h1, h2, Cact, S)
  hf_ene = ene_inact + sq_ham.energy_of_determinant(range(nelec[0]),range(nelec[1]))
  print("HF Energy: %12.8f" %hf_ene)
  
  fermi_ham  = sq_ham.export_FermionOperator()
  hamiltonian = openfermion.get_sparse_operator(fermi_ham)
  
  s2 = vqe_methods.Make_S2(norb)
  
  occupied_list = []
  for i in range(num_elec_a):
      occupied_list.append(i*2)
  for i in range(num_elec_b):
      occupied_list.append(i*2+1)
  
  print(" Build reference state with %4i alpha and %4i beta electrons" %(num_elec_a,num_elec_b), occupied_list)
  
  reference_ket = scipy.sparse.csc_matrix(openfermion.jw_configuration_state(occupied_list, 2*norb)).transpose()
  
  [e,v] = scipy.sparse.linalg.eigsh(hamiltonian.real,1,which='SA',v0=reference_ket.todense())
  
      
  for ei in range(len(e)):
      S2 = v[:,ei].conj().T.dot(s2.dot(v[:,ei]))
      print(" State %4i: %12.8f au  <S2>: %12.8f" %(ei,e[ei]+ene_inact,S2))
  
  fermi_ham += FermionOperator((),ene_inact)
  pyscf.tools.molden.from_mo(mol, "full.molden", sq_ham.C)
  
  pool = operator_pools.singlet_GSD()
  pool.init(norb, num_elec_a, num_elec_b, norb - num_elec_a, norb - num_elec_b)
  
  #adapt_maxiter = 50 
  adapt_conver= 'norm'
  random.seed(10) 
  #vqe_methods.max_memory = 10000

  [e, v, params, n_iter_final, discarded, gradcal_totaltime, optimize_totaltime] = vqe_methods.adapt_vqe(fermi_ham, pool, reference_ket, adapt_conver, adapt_thresh, 
                                      theta_thresh, adapt_maxiter,
                                      psi4_filename   = "psi4_%12.12f"%random.random())
  
  print(" Final ADAPT-VQE energy: %12.15f" %e)
  print(" <S^2> of final state  : %12.8f" %(v.conj().T.dot(s2.dot(v))[0,0].real))
  
  end = time.time()
  elapsed_time = end - start
  with open(OUTPUTPATH, "a") as f:
    f.write(f"{r:>4.2f} {e:>10.16f} total_runtime: {elapsed_time:>10.2f} gradcal_time: {gradcal_totaltime:>10.2f} optimize_time: {optimize_totaltime:>10.2f} {n_iter_final + 1:>4.0f} ADAPT_threshold: {adapt_thresh:>5.8f} Optimizer_threshold: {theta_thresh:>5.8f} Param_threshold: {param_thresh:>12.12f}  \n")
  with open(OUTPUT_HF, "a") as f:
    f.write(f"{r:>4.2f} {hf_ene:>10.16f} total_runtime: {elapsed_time:>10.2f} gradcal_time: {gradcal_totaltime:>10.2f} optimize_time: {optimize_totaltime:>10.2f} {n_iter_final + 1:>4.0f} ADAPT_threshold: {adapt_thresh:>5.8f} Optimizer_threshold: {theta_thresh:>5.8f} Param_threshold: {param_thresh:>12.12f}  \n")
  
with open(OUTPUTPATH, "a") as f:
  f.write('\n ------------------------------ \n')