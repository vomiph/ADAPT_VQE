import warnings

import numpy as np
import math
import random
import openfermion 
from openfermion import *

import sys
sys.path.append('/home/vmphuoc/VQE')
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
import time

import pyscf_helper 
from tVQE import *


basis = 'ccpvdz'
open_shell = False


'''#==============================N2==============================
mol = gto.Mole()
mol.atom = [
    ['N', (0.0, 0.0, 0.0)],
    ['N', (0.0, 0.0, 1.0983)]   # khoảng cách cân bằng N2 ~1.0983 Å
]
mol.basis = basis
mol.spin = 0
mol.build()


#==========N2(full)==========
nocc_inact = [0, 0]
nact = [60, 60]
num_particles = [7, 7]   
caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1)) 
#==========N2(full)==========


#==========N2(active space)==========
nocc_inact = [2, 2]
nact = [8, 8]
num_particles = [5, 5]  
caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))  
#==========N2(active space)==========

  

#==============================H2==============================
mol = gto.Mole()
for j in range(4,7):
  nact = [j,j]
  for i in range(0,35):
    start = time.time()  
    r = 0.5 + i*0.05
    mol.atom = [
        ['H', (0.0, 0.0, 0.0)],
        ['H', (0.0, 0.0, r)]   # khoảng cách cân bằng LiH ~1.595 Å
    ]
    mol.basis = basis
    mol.spin = 0
    mol.build()
    
    
    #==========H2(full)==========
    nocc_inact = [0, 0]      # không có orbital core đóng băng
    nact = [10, 10]            # 2 orbital active (σ, σ*)
    num_particles = [1, 1]   # 2 electron: 1 alpha, 1 beta
    caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
    #==========H2(full)==========
    
    #==========H2(active space)==========
    nocc_inact = [0, 0]      # không có orbital core đóng băng
    # nact = [4,4]           # 2 orbital active (σ, σ*)
    num_particles = [1, 1]   # 2 electron: 1 alpha, 1 beta
    caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
    OUTPUTFILE = f'H2_Dflod_ADAPT_{j}o.txt'
    #==========H2(active space)==========
    
    

    #==============================LiH==============================
    mol = gto.Mole()
    mol.atom = [
        ['Li', (0.0, 0.0, 0.0)],
        ['H', (0.0, 0.0, 1.595)]   # khoảng cách cân bằng LiH ~1.595 Å
    ]
    mol.basis = basis
    mol.spin = 0
    mol.build()
    
    
    #==========LiH(frozen-active space)==========
    nocc_inact = [0, 0]      # không có orbital core đóng băng
    nact = [35, 35]            # 2 orbital active (σ, σ*)
    num_particles = [2, 2]   # 2 electron: 1 alpha, 1 beta
    caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
    #==========H2(frozen-active space)==========
    
    

    #==========LiH(active space)==========
    nocc_inact = [0, 0]      # không có orbital core đóng băng
    nact = [7, 7]            # 2 orbital active (σ, σ*)
    num_particles = [2, 2]   # 2 electron: 1 alpha, 1 beta
    caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
    OUTPUTFILE = 'LiH_Dflod_ADAPT_7o.txt'
    ''' 

    #==============================H6==============================
'''
mol = gto.Mole()
for j in range(6,9):
  nact = [j,j]
  for i in range(0,35):
    start = time.time()  
    r = 0.4 + i*0.05
    mol.atom = [
        ['H', (0.0, 0.0, 0.0)],
        ['H', (0.0, 0.0, r)]
    ]
    
    ['H', (0.0, 0.0, 2*r)],
        ['H', (0.0, 0.0, 3*r)],
        ['H', (0.0, 0.0, 4*r)],
        ['H', (0.0, 0.0, 5*r)],
    ]
    
        
    mol.basis = basis
    mol.spin = 0
    mol.build()

    nocc_inact = [0, 0]      # không có orbital core đóng băng
    num_particles = [1, 1]   # 2 electron: 1 alpha, 1 beta
    caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
    OUTPUTFILE = f'H6_Dflod_ADAPT_{j}o.txt'
    
    
    #==========LiH(frozen-active space)==========
    nocc_inact = [0, 0]      # không có orbital core đóng băng
    nact = [35, 35]            # 2 orbital active (σ, σ*)
    num_particles = [2, 2]   # 2 electron: 1 alpha, 1 beta
    caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
    #==========H2(frozen-active space)==========
    ''' 
    
    
    #==============================H4==============================
mol = gto.Mole()

for i in range(0,35):
  start = time.time()  
  r = 0.4 + i*0.05
  mol.atom = [
      ['H', (0.0, 0.0, 0.0)],
      ['H', (0.0, 0.0, r)],
      ['H', (0.0, 0.0, 2*r)],
      ['H', (0.0, 0.0, 3*r)],
      ['H', (0.0, 0.0, 4*r)],
      ['H', (0.0, 0.0, 5*r)]
  ]
  mol.basis = basis
  mol.spin = 0
  mol.build()
  
  num_particles = [3, 3] 
  caslist_a = list(range(1,mol.nao_nr() + 1))
  caslist_b = caslist_a
  nact = [len(caslist_a), len(caslist_a)]
  
  active_space = (np.array(caslist_a) - 1).tolist()
  num_orbitals = len(active_space)
  caslist = [caslist_a, caslist_b]

  OUTPUTFILE = 'H6_FCI_6o_new.txt'

  '''
  #==============================H2O==============================
  r_OH = 0.96183
  angle = 103.9215 * math.pi / 180.0
  
  mol = gto.Mole()
  mol.atom = [
      ['O', (0.0, 0.0, 0.0)],
      ['H', (r_OH, 0.0, 0.0)],
      ['H', (r_OH * math.cos(angle), r_OH * math.sin(angle), 0.0)],
  ]
  mol.basis = basis
  mol.spin = 0
  mol.build()
  
 
  #==========LiH(frozen-active space)==========
  nocc_inact = [0, 0]      # không có orbital core đóng băng
  nact = [35, 35]            # 2 orbital active (σ, σ*)
  num_particles = [2, 2]   # 2 electron: 1 alpha, 1 beta
  caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
  #==========H2(frozen-active space)==========
 
  
  
  #==========LiH(active space)==========
  nocc_inact = [0, 0]      # không có orbital core đóng băng
  nact = [9, 9]            # 2 orbital active (σ, σ*)
  num_particles = [5, 5]   # 2 electron: 1 alpha, 1 beta
  caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
  #==========LiH(active space)==========
  '''    
  
  myscf = pyscf.scf.RHF(mol).run()
  
  n_electrons = int(sum(myscf.mo_occ[active_space]))
  print('n_electrons: '+ str(n_electrons))
  
  num_elec_a = (n_electrons + mol.spin) // 2 
  num_elec_b = (n_electrons - mol.spin) // 2 
  nelec = (num_elec_a, num_elec_b)
  #print('mol.spin: '+str(mol.spin))
  print('num_elec_a: '+str(num_elec_a))
  print('num_elec_b: '+str(num_elec_b))
  
  nalpha, nbeta = num_particles
  norb = nact[0]

  #==============================UHF==============================
  
  myuhf = scf.UHF(mol)
  myuhf.kernel()
  # Bước này in ra Converged SCF Energy

  #==============================OBMP2 full-space==============================
  
  robmp = UOBMP2_faster(myuhf)
  #robmp.second_order = True
  robmp.kernel()

  #==============================Sort trong biểu diễn MO theo caslist==============================
  
  myucas = pyscf.mcscf.UCASCI(myuhf, ncas=nact[0], nelecas=num_particles)
  mo_sorted = mcscf.sort_mo(myucas, robmp.mo_coeff, caslist_a)
  
  #==============================Dfold==============================
  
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

  #==============================Lấy kết quả downfold==============================
  
  h1mo_act_eff = robact.h1mo_act_eff   
  h2mo_act = robact.h2mo_act   
  ene_inact = robact.ene_inact 
  
  
  h1a, h1b = h1mo_act_eff
  h2aa = h2mo_act[0]
  h2ab = h2mo_act[1]
  h2bb = h2mo_act[3]

  cis = direct_uhf.FCI()
  cis.nroots = 1
  e_dfold_fci, _ = cis.kernel((h1a,h1b), (h2aa, h2ab, h2bb), norb , (nalpha,nbeta))
  e_dfold_fci = e_dfold_fci + ene_inact
  end = time.time()
  elapsed_time = end - start
  
  with open(OUTPUTFILE, "a") as f:
    f.write(f"{e_dfold_fci:>10.8f} {r:>10.2f} time: {elapsed_time:>20.4f}\n")