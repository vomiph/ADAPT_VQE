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
from pycmf.OBMP import OBMP2
from pycmf.OBDF import obmp2_downfold
#from pyscf.fci import direct_uhf, direct_spin1, sci_uhf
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
n_atoms = 0
folder_name = ""

n_atoms, folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2 = minor.pick(molecule)

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)

for r in r_array:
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
  else: 
    raise ValueError(f"Unsupported molecule: {molecule}")
  
  mol.build()
  
  
  if openshell:
    myuhf = scf.UHF(mol)
    myuhf.init_guess = ini_pyscf_dm
    myuhf.kernel()
  else:
    myrhf = scf.RHF(mol)
    myrhf.init_guess = ini_pyscf_dm
    myrhf.kernel()
  
  #============================== FCI ==============================

  #cisolver = fci.FCI(mol, myscf.mo_coeff)
  #efci, fcivec = cisolver.kernel()
  #print("PYSCF: FCI energy: %12.8f" %(efci))
  
  #==============================RHF/UHF + CASCI==============================
  
  if orbital == 'obmp2':
    print("USING OBMP2 ORBITALS")
    if openshell:
      obmp2 = OBMP2(myuhf)
      obmp2.second_order = True
      obmp2.kernel()
    else:
      obmp2 = OBMP2(myrhf)
      obmp2.second_order = True
      obmp2.kernel()
  else: 
    raise ValueError(f"Unsupported orbital type: {orbital}")
  
  obmp2_ene = obmp2.e_tot
  with open("H4_OBMP2_ccpvdz.py", "a") as f:
    f.write(f"{r:>4.2f} {obmp2_ene:.16f} \n")
   
  