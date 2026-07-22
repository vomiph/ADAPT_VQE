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
import psutil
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

norb = 4
num_elec_a = num_elec_b = 2
min_options = {'gtol': 1e-5, 'disp':False}
theta_threshold = 1e-5

mol = gto.Mole()
mol.basis = basis
mol.spin = spin

H6ring = False
H4lattice = False
H6lattice = False
LiH = False
n_atoms = 0
folder_name = ""

n_atoms, folder_name, H6ring, H4lattice, H6lattice, LiH = minor.pick(molecule)

OUTPUTFILE = f'{molecule}_ADAPT_{n_orbital}o_{basis}_RAMenhanced.txt'
OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
OUTPUT_HF = os.path.join(folder_name, f'{molecule}_HFADAPT_{n_orbital}o_{basis}_RAMenhanced.txt')

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)
for r in r_array:
  print("Collecting atomic info")
  mol.atom = [['H', (0.0, 0.0, i * r)] for i in range(4)]
  mol.build()
  
  n_act = [norb,norb]
  num_particles = [n_atoms//2, n_atoms - n_atoms//2]
  nelec = (num_particles[0], num_particles[1])
  n_qubits = 2 * n_act[0]
  caslist_a = list(range(1, n_act[0] + 1)) 
  active_space = (np.array(caslist_a) - 1).tolist()
  myrhf = scf.RHF(mol).run()
  cas = mcscf.CASCI(myrhf, n_act[0], nelec)
  Cact = cas.sort_mo(active_space, base=0)
    
  h1a, ene_in_act = cas.get_h1cas(Cact)
  h2aa = ao2mo.restore(1, cas.get_h2cas(Cact), n_act[0])
  
  h, ene_in_act = cas.get_h1cas(Cact)
  v = ao2mo.restore(1, cas.get_h2cas(Cact), n_act[0])
  
  from scipy.sparse.linalg import expm_multiply


  pool_operators = []
  
  
  for p in range(num_elec_a, norb):
      for q in range(num_elec_a):  
          for s in [0, 1]:
              gen_s = openfermion.FermionOperator(((2*p+s, 1), (2*q+s, 0))) - \
                      openfermion.FermionOperator(((2*q+s, 1), (2*p+s, 0)))
              if not openfermion.normal_ordered(gen_s) == openfermion.FermionOperator():
                  pool_operators.append(openfermion.get_sparse_operator(gen_s, n_qubits=2*norb))
  

  for p in range(num_elec_a, norb):
      for q in range(num_elec_a):
          for r in range(p, norb):
              for s in range(q, num_elec_b):
                  gen_d = openfermion.FermionOperator(((2*p,1),(2*q,0),(2*r+1,1),(2*s+1,0))) - \
                          openfermion.FermionOperator(((2*s+1,1),(2*r+1,0),(2*q,1),(2*p,0)))
                  if not openfermion.normal_ordered(gen_d) == openfermion.FermionOperator():
                      pool_operators.append(openfermion.get_sparse_operator(gen_d, n_qubits=2*norb))
  
  num_params = len(pool_operators)
  parameters = np.zeros(num_params)
    
  def export_FermionOperator(shift=0):
  
      fermi_op = openfermion.FermionOperator()
  
      for p in range(n_act[0]):
          pa = 2*p +shift                        
          pb = 2*p+1 +shift                       
          for q in range(n_act[0]):
              qa = 2*q +shift                     
              qb = 2*q+1 +shift                  
              fermi_op += openfermion.FermionOperator(((pa,1),(qa,0)), h[p,q])         
              fermi_op += openfermion.FermionOperator(((pb,1),(qb,0)), h[p,q])         
      for p in range(n_act[0]):
          pa = 2*p +shift
          pb = 2*p+1 +shift
          for q in range(n_act[0]):
              qa = 2*q +shift
              qb = 2*q+1 +shift
              for r in range(n_act[0]):
                  ra = 2*r +shift
                  rb = 2*r+1 +shift
                  for s in range(n_act[0]):
                      sa = 2*s +shift
                      sb = 2*s+1 +shift
                      #aa
                      fermi_op += .5* openfermion.FermionOperator(((pa,1),(qa,1),(sa,0),(ra,0)), v[p,r,q,s]) 
                      #ab
                      fermi_op += .5*openfermion.FermionOperator(((pa,1),(qb,1),(sb,0),(ra,0)), v[p,r,q,s]) 
                      #ba
                      fermi_op += .5*openfermion.FermionOperator(((pb,1),(qa,1),(sa,0),(rb,0)), v[p,r,q,s]) 
                      #bb
                      fermi_op += .5*openfermion.FermionOperator(((pb,1),(qb,1),(sb,0),(rb,0)), v[p,r,q,s]) 
  
      return fermi_op
  print("Generating Hamiltonian")
  H = openfermion.get_sparse_operator(export_FermionOperator()) 
  
  
  occupied_list = []
  
  for i in range(num_elec_a):
      occupied_list.append(i*2)
  for i in range(num_elec_b):
      occupied_list.append(i*2+1)
  
  #num_params = len(export_FermionOperator().terms)
  #parameters = np.zeros(num_params)
  
  reference_ket = scipy.sparse.csc_matrix(openfermion.jw_configuration_state(occupied_list, 2*norb)).transpose()
  
  energy = reference_ket.transpose().conj().dot(H.dot(reference_ket))[0,0]
  
  
  #num_params = n_qubits
  #parameters = np.random.uniform(0, 2*np.pi, num_params)
  
  def ene(params):
      energy_val = reference_ket.transpose().conj().dot(H.dot(reference_ket))[0,0].real
      return energy_val
  def ene(params):
    evolved_ket = reference_ket.copy()
    for i, theta in enumerate(params):
        if abs(theta) > theta_threshold:
            evolved_ket = expm_multiply(theta * pool_operators[i], evolved_ket)
    energy_val = evolved_ket.transpose().conj().dot(H.dot(evolved_ket))[0,0].real
    return energy_val

  opt_result = scipy.optimize.minimize(ene, parameters, options=min_options, method='BFGS')

  print(opt_result.fun + ene_in_act)
  with open('VQE_H2_2o_ccpvdz_BFGS.txt', 'a') as f:
    f.write(f'{opt_result.fun}\n')