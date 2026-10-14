import numpy as np
import math
import os
import json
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


def pick(molecule):
  H2 = False
  H4 = False
  H6 = False 
  H6lattice = False
  H6ring = False
  H4lattice = False
  LiH = False
  BeH2 = False
  N2 = False
  C2H2 = False
  H2O = False
  
  folder_name = ''
  n_atoms = 0
  
  if molecule == 'H2':
    n_atoms = 2
    folder_name = "H2"
    H2 = True
    
  elif molecule == 'H4':
    n_atoms = 4
    folder_name = "H4"
    H4 = True
    
  elif molecule == "H4L":
    n_atoms = 4
    folder_name = "H4"
    H4lattice = True
    
  elif molecule == 'H6':
    n_atoms = 6
    folder_name = "H6"
    H6 = True
    
  elif molecule == 'H6R':
    n_atoms = 6
    folder_name = "H6R"
    H6ring = True
    
  elif molecule == 'H6L':
    n_atoms = 6
    folder_name = "H6L"
    H6lattice = True
    
  elif molecule == 'LiH':
    n_atoms = 4
    folder_name = "LiH"
    LiH = True
  
  elif molecule == 'N2':
    n_atoms = 14
    folder_name = "N2"
    N2 = True
    
  elif molecule == 'BeH2':
    n_atoms = 6
    folder_name = "BeH2"
    BeH2 = True
    
  elif molecule == 'C2H2':
    n_atoms = 14
    folder_name = "C2H2"
    C2H2 = True 
  
  elif molecule == 'H2O':
    n_atoms = 10
    folder_name = "H2O"
    H2O = True 
  else:
    raise ValueError("Not supported molecule!")
    
  return n_atoms, folder_name, H2, H4, H6, H6ring, H4lattice, H6lattice, LiH, N2, BeH2, C2H2, H2O