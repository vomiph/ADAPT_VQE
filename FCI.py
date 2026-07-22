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
from pyscf.mp import UOBMP2_faster, UOBMP2_downfold, OBMP2_faster, obmp2_faster
from pyscf.fci import direct_uhf, direct_spin1, sci_uhf
import scipy
import scipy.linalg
import vqe_methods 
import operator_pools
import pyscf_helper 
from tVQE import *
import os
import json
import time
import sys
import minor_helper as minor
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
#n_orbital = params['n_orbital']
spin = params['spin']

mol = gto.Mole()
mol.basis = basis
mol.spin = spin

H6ring = False
H4lattice = False
H6lattice = False 
n_atoms = 0
folder_name = ""

n_atoms, folder_name, H6ring, H4lattice, H6lattice = minor.pick(molecule)

OUTPUTFILE = f'{molecule}_FCI_{basis}.txt'
OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)

#with open(OUTPUTPATH, "a") as f:
#  f.write('\n')
  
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
  n_orbital = mol.nao_nr() 
  n_act = [n_orbital, n_orbital]    # Closed shell -> spin a = spin b
  nocc_inact = [0, 0]               
  num_particles = [n_atoms//2, n_atoms - n_atoms//2]
  caslist_a = list(range(1,mol.nao_nr() + 1))    
  caslist_b = caslist_a
  nact = [len(caslist_a), len(caslist_b)]
  
  print(f'CASLIST_a: {caslist_a} \n CASLIST_b: {caslist_b}')
  
  #nact = [len(caslist_a), len(caslist_b)]
  
  #active_space = (np.array(caslist_a) - 1).tolist()
  
  active_space = [
      (np.array(caslist_a) - 1).tolist(), 
      (np.array(caslist_b) - 1).tolist()
  ]
  num_orbitals = len(active_space)
  
  caslist = [caslist_a, caslist_b]
  
  print('NUMBER OF ACTIVE ORBITALS: ' + str(num_orbitals))
  
  myuhf = scf.UHF(mol).run()
  
  #n_electrons = int(sum(myuhf.mo_occ[active_space]))
  n_alphas = int(sum(myuhf.mo_occ[0][active_space[0]]))    
  # Ngoac vuong dau tien tro den list spin alpha CUA TOAN BO ORBITAL trong basis (vi du nhu basis co 20 orbital thi no se to den list co 20 phan tu, moi phan tu la occupy number cua     spin alpha [1 1 1 1 1 0 0 0...], dau ngoac vuong thu 2 co muc dich la ghep cac index tu active space (vi du chon active space co 4 orbital chay tu orbital thu 2 den thu 6 thi no se ghep voi ngoac dau tien de loc ra xem trong active space co bao nhieu spin alpha, trong truong hop vi du nay la loc ra [1 1 1 1 0 0 ...]
  n_betas = int(sum(myuhf.mo_occ[1][active_space[1]]))
  
  n_electrons = n_alphas + n_betas
  
  print('n_electrons = {n_electrons}')
  
  num_elec_a = (n_electrons + mol.spin) // 2 
  num_elec_b = (n_electrons - mol.spin) // 2 
  
  nelec = (num_elec_a, num_elec_b)
  
  print('num_elec_a: '+str(num_elec_a))
  print('num_elec_b: '+str(num_elec_b))
  
  nalpha, nbeta = num_particles
  norb = n_act[0]
  
  cas = mcscf.CASCI(myuhf, ncas=nact[0], nelecas=num_particles)
  robmp = UOBMP2_faster(myuhf).run()
  
  cas_lists = [list(active_space[0]), list(active_space[1])]
  #Cact = cas.sort_mo(myuhf.mo_coeff, caslist_a, base=0)
  #ca = cas.sort_mo(myuhf.mo_coeff[0], cas_lists[0], base=0)
  #cb = cas.sort_mo(myuhf.mo_coeff[1], cas_lists[1], base=0)
  #Cact = [ca, cb]
  mo_sorted = mcscf.sort_mo(cas, robmp.mo_coeff, caslist_a)
  #Cact = mo_sorted[0]
  
  #h1a, ene_in_act = cas.get_h1cas(Cact)
  #h2aa = ao2mo.restore(1, cas.get_h2cas(Cact), n_act[0])

  robact = UOBMP2_downfold(myuhf, nact=nact, nocc_act=num_particles)
  
  robact.mo_coeff = mo_sorted
  robact.mo_energy = robmp.mo_energy
  robact.c0_tot = getattr(robmp, "c0_tot", None)
  robact.ene_tot = getattr(robmp, "ene_tot", None)
  robact.fock_hf = getattr(robmp, "fock_hf", None)
  robact.c1 = getattr(robmp, "c1", None)
  #robact.second_order = True
  robact.tmp1 = robact.sort_tmp1(robmp.tmp1, caslist)
  robact.tmp1_bar = robact.sort_tmp1(robmp.tmp1_bar, caslist)
  robact.kernel()
  
  h1mo_act_eff = robact.h1mo_act_eff   
  h2mo_act = robact.h2mo_act   
  ene_inact = robact.ene_inact 
  
  h1a, h1b = h1mo_act_eff
  h2aa = h2mo_act[0]
  h2ab = h2mo_act[1]
  h2bb = h2mo_act[3]

  cis = direct_uhf.FCI()
  cis.nroots = 1
  cis.max_memory=10000
  e_dfold_fci, _ = cis.kernel((h1a,h1b), (h2aa, h2ab, h2bb), norb , (nalpha,nbeta))
  e_dfold_fci = e_dfold_fci + ene_inact
  end = time.time()
  elapsed_time = end - start
  
  with open(OUTPUTPATH, "a") as f:
    f.write(f"{r:>10.2f} {e_dfold_fci:>10.16f} runtime: {elapsed_time:>20.4f}\n")
   
with open(OUTPUTPATH, "a") as f:
  f.write('\n ------------------------------ \n')