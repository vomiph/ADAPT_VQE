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
import operator_pools_pauli
import time
import pyscf_helper 
from tVQE import *
import os
import json
import time
import sys
sys.path.append('/home/vmphuoc/VQE')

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
adapt_maxiter = params['maxiter']
basis = params['basis']
molecule = params['molecule']
openshell = params['openshell']
n_orbital = params['n_orbital']
spin = params['spin']

ini_pyscf_dm = params['initial_pyscf_dm']
# Mot so initial guess khac nhu 'atom', 'minao', 'hcore', '1e'...
# Initial guess mac dinh la 'sad' - superposition of atomic densities

mol = gto.Mole()
mol.basis = basis
mol.spin = spin

ring = False
if molecule == 'H2':
    n_atoms = 2
    folder_name = "H2"
elif molecule == 'H4':
    n_atoms = 4
    folder_name = "H4"
elif molecule == 'H6':
    n_atoms = 6
    folder_name = "H6"
elif molecule == 'H6_Ring':
    n_atoms = 6
    folder_name = "H6"
    ring = True
else:
    raise ValueError("Not supported molecule!")

OUTPUTFILE = f'{molecule}_tetris_DFold_{n_orbital}o_{basis}_ROBMP2.txt'
OUTPUTFILE_TETRIS = f'Tetris_data_{molecule}_DFold_{n_orbital}o_{basis}_ROBMP2.txt'
OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
OUTPUTPATH_TETRIS = os.path.join(folder_name, OUTPUTFILE_TETRIS)
file_out = open(OUTPUTPATH_TETRIS, 'w')

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)

with open(OUTPUTPATH, "a") as f:
  f.write('\n')

for r in r_array:
  start = time.time()  
  if ring:
    mol.atom = [['H', (0, r*np.cos(k*2*np.pi/6), r*np.sin(k*2*np.pi/6))] for k in range(n_atoms)]
  else:
    mol.atom = [['H', (0.0, 0.0, i * r)] for i in range(n_atoms)]

  mol.build()
  
  n_act = [n_orbital, n_orbital]
  nocc_inact = [0, 0]      # không có orbital core đóng băng
  num_particles = [n_atoms//2, n_atoms - n_atoms//2]   # 2 electron: 1 alpha, 1 beta
  caslist_a = list(range(nocc_inact[0]+1,n_act[0]+nocc_inact[0]+1))
 
  caslist_b = caslist_a
  caslist = [caslist_a, caslist_b]
  #==============================Thông tin đầu vào==============================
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
  # Bước này in ra Converged SCF Energy
  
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
  

  pool = operator_pools_pauli.Pauli_qubit()
  pool.init(norb, num_elec_a, num_elec_b, norb - num_elec_a, norb - num_elec_b)
  
  adapt_thresh = 1e-4
  theta_thresh = 1e-4
  adapt_maxiter = 200
  adapt_conver= 'norm'
  random.seed(10)
  [e,v,params] = vqe_methods.adapt_vqe_tetris(fermi_ham, pool, reference_ket, file_out, True, adapt_conver, adapt_thresh, 
                                      theta_thresh, adapt_maxiter,
                                      psi4_filename   = "psi4_%12.12f"%random.random())
  
  print(" Final ADAPT-VQE energy: %12.15f" %e)
  print(" <S^2> of final state  : %12.8f" %(v.conj().T.dot(s2.dot(v))[0,0].real))
  
  end = time.time()
  elapsed_time = end - start
  with open(OUTPUTPATH, "a") as f:
    f.write(f"{hf_ene:>10.6f} {e:>10.6f} {r:>4.2f} {adapt_thresh:>5.4f} {theta_thresh:>5.4f} time: {elapsed_time:>10.4f}\n")
  
with open(OUTPUTPATH, "a") as f:
  f.write('\n ------------------------------ \n')