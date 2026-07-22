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

import pyscf_helper 
from tVQE import *

import time

#==============================Khai báo basis==============================

basis = 'ccpvtz'
open_shell = True


#==============================H2==============================
'''
mol = gto.Mole()
for t in range(2):
  if t == 0:
    a = 0.5
    b = 2.2
  else: 
    a = 0.4
    b = 2.1
  for j in range(4, 7):
    nact = [j, j]
    r_array = np.linspace(a, b, 35)
    print(f'START: nact={j}')
    for ri in r_array: 
      start = time.time()
      if t == 0:
          A = 2
          mol.atom = [
              ['H', (0.0, 0.0, 0.0)],
              ['H', (0.0, 0.0, ri)]
          ]
      else:
          A = 4
          mol.atom = [
              ['H', (0.0, 0.0, 0.0)],
              ['H', (0.0, 0.0, ri)],
              ['H', (0.0, 0.0, 2*ri)],
              ['H', (0.0, 0.0, 3*ri)]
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
      num_particles = [1, 1]   # 2 electron: 1 alpha, 1 beta
      caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
      OUTPUTFILE = f'H{A}_ADAPT_{j}o.txt'
      '''

mol = gto.Mole()
nact = [2, 2]
OUTPUTFILE1 = 'H2_FCI_NEW.txt'
with open(OUTPUTFILE1, "w") as f:
  pass
for i in range(0,35):
  start = time.time()
  r = 0.5 + i*0.05
  mol.atom = [
      ['H', (0.0, 0.0, 0.0)],
      ['H', (0.0, 0.0, r)]
  ]
  mol.basis = basis
  mol.spin = 0
  mol.build()
  '''
  #==========H(frozen-active space)==========
  nocc_inact = [0, 0]      # không có orbital core dóng bang
  nact = [35, 35]            # 2 orbital active (s, s*)
  num_particles = [2, 2]   # 2 electron: 1 alpha, 1 beta
  caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
  #==========H6(frozen-active space)==========
  '''
  #==========H6(active space)==========
  nocc_inact = [0, 0]
  num_particles = [1, 1] 
  caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
  print(f'caslist_a: {caslist_a}')
  caslist_b = caslist_a
  nact = [len(caslist_a), len(caslist_b)]
  
  
  active_space = (np.array(caslist_a) - 1).tolist()
  num_orbitals = len(active_space)
  
  caslist = [caslist_a, caslist_b]
  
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
  norb = nact[0]
  cisolver = fci.FCI(mol, myscf.mo_coeff)
  efci, fcivec = cisolver.kernel()
  print("PYSCF: FCI energy: %12.8f" %(efci))
  
  #==============================RHF==============================
  
  myrhf = pyscf.scf.RHF(mol)
  myrhf.kernel()

  #===========================CASCI===========================
  
  cas = pyscf.mcscf.CASCI(myrhf, nact[0], nelec)
  mo = cas.sort_mo(active_space, base=0)
  
  h1a, ene_inact = cas.get_h1cas(mo)
  h2aa =ao2mo.restore(1, cas.get_h2cas(mo), nact[0])
  
  print(f'h1a.shape: {h1a.shape}')
  print(f'h2aa.shape: {h2aa.shape}')
  
  #==============================ADAPT-VQE==============================
  
  mf = scf.RHF(mol).run()
  S = mf.get_ovlp()
  #print(np.array(mo_sorted).shape)
  #print(np.array(mo_sorted)[0,nocc_inact[0] : nocc_inact[0]+nact[0], nocc_inact[0] : nocc_inact[0]+nact[0]].shape)
  Cact=mo
  
  sq_ham = pyscf_helper.SQ_Hamiltonian()
  sq_ham.init(h1a, h2aa, Cact, S)
  hf_ene = ene_inact + sq_ham.energy_of_determinant(range(nelec[0]),range(nelec[1]))
  print("HF Energy: %12.8f" %hf_ene)
  
  fermi_ham  = sq_ham.export_FermionOperator()
  hamiltonian = openfermion.get_sparse_operator(fermi_ham)
  #print(f"fermi_ham: {fermi_ham}")
  #print(f"HAMILTONIAN: {hamiltonian}")
  
  s2 = vqe_methods.Make_S2(norb)
  
  occupied_list = []
  for i in range(num_elec_a):
      occupied_list.append(i*2)
  for i in range(num_elec_b):
      occupied_list.append(i*2+1)
  
  print(" Build reference state with %4i alpha and %4i beta electrons" %(num_elec_a,num_elec_b), occupied_list)
  
  reference_ket = scipy.sparse.csc_matrix(openfermion.jw_configuration_state(occupied_list, 2*norb)).transpose()
  print(f'REF KET: {reference_ket}')
  
  [e,v] = scipy.sparse.linalg.eigsh(hamiltonian.real,1,which='SA',v0=reference_ket.todense())
  
      
  for ei in range(len(e)):
      S2 = v[:,ei].conj().T.dot(s2.dot(v[:,ei]))
      print(" State %4i: %12.8f au  <S2>: %12.8f" %(ei,e[ei]+ene_inact,S2))
  
      
  fermi_ham += FermionOperator((),ene_inact)
  pyscf.tools.molden.from_mo(mol, "full.molden", sq_ham.C)
  
  pool = operator_pools.singlet_GSD()
  pool.init(norb, num_elec_a, num_elec_b, norb - num_elec_a, norb - num_elec_b)
  
  
  adapt_thresh = 1e-4
  theta_thresh = 1e-4
  adapt_maxiter = 200
  adapt_conver= 'norm'
  random.seed(10)
  [e,v,params] = vqe_methods.adapt_vqe(fermi_ham, pool, reference_ket, adapt_conver, adapt_thresh, 
                                      theta_thresh, adapt_maxiter,
                                      psi4_filename   = "psi4_%12.12f"%random.random())
  
  print(" Final ADAPT-VQE energy: %12.15f" %e)
  print(" <S^2> of final state  : %12.8f" %(v.conj().T.dot(s2.dot(v))[0,0].real))
  
  end = time.time()
  elapsed_time = end - start
  with open(OUTPUTFILE1, "a") as f:
    f.write(f"{efci:>10.8f} {hf_ene:>10.6f} {e:>10.6f} {r:>10.2f} {adapt_thresh:>8.4f} {theta_thresh:>8.4f} time: {elapsed_time:>20.4f}\n")
    
  
  
  
  
  
  
''' 
for i in range(0,28):
  start = time.time()
  r = 0.75 + i*0.05
  mol.atom = [
      ['H', (0.0, 0.0, 0.0)],
      ['H', (0.0, 0.0, r)],
      ['H', (0.0, 0.0, 2*r)],
      ['H', (0.0, 0.0, 3*r)],
      ['H', (0.0, 0.0, 4*r)],
      ['H', (0.0, 0.0, 5*r)],
  ]
  mol.basis = basis
  mol.spin = 0
  mol.build()
  
  #==========H(frozen-active space)==========
  nocc_inact = [0, 0]      # không có orbital core dóng bang
  nact = [35, 35]            # 2 orbital active (s, s*)
  num_particles = [2, 2]   # 2 electron: 1 alpha, 1 beta
  caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
  #==========H6(frozen-active space)==========
  
  #==========H6(active space)==========
  nocc_inact = [0, 0]      # không có orbital core dóng bang
  nact = [8, 8]            # 2 orbital active (s, s*)
  num_particles = [3, 3]   # 2 electron: 1 alpha, 1 beta
  caslist_a = list(range(nocc_inact[0]+1,nact[0]+nocc_inact[0]+1))
  OUTPUTFILE2 = 'H6_ADAPT_8o.txt'
  
  caslist_b = caslist_a
  caslist = [caslist_a, caslist_b]
  #==============================Thông tin đầu vào==============================
  n_frozen = nocc_inact[0]
  print('n_frozen: '+str(n_frozen))
  
  active_space = range(n_frozen, nocc_inact[0]+nact[0])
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
  norb = nact[0]

  #==============================RHF==============================
  
  myrhf = pyscf.scf.RHF(mol)
  myrhf.kernel()

  #===========================CASCI===========================
  
  cas = pyscf.mcscf.CASCI(myrhf, nact[0], nelec)
  mo = cas.sort_mo(active_space, base=0)
  
  h1a, ene_inact = cas.get_h1cas(mo)
  h2aa =ao2mo.restore(1, cas.get_h2cas(mo), nact[0])
  
  print(f'h1a.shape: {h1a.shape}')
  print(f'h2aa.shape: {h2aa.shape}')
  
  #==============================ADAPT-VQE==============================
  
  mf = scf.RHF(mol).run()
  S = mf.get_ovlp()
  #print(np.array(mo_sorted).shape)
  #print(np.array(mo_sorted)[0,nocc_inact[0] : nocc_inact[0]+nact[0], nocc_inact[0] : nocc_inact[0]+nact[0]].shape)
  Cact=mo
  
  sq_ham = pyscf_helper.SQ_Hamiltonian()
  sq_ham.init(h1a, h2aa, Cact, S)
  hf_ene = ene_inact + sq_ham.energy_of_determinant(range(nelec[0]),range(nelec[1]))
  print("HF Energy: %12.8f" %hf_ene)
  
  fermi_ham  = sq_ham.export_FermionOperator()
  hamiltonian = openfermion.get_sparse_operator(fermi_ham)
  #print(f"fermi_ham: {fermi_ham}")
  #print(f"HAMILTONIAN: {hamiltonian}")
  
  s2 = vqe_methods.Make_S2(norb)
  
  occupied_list = []
  for i in range(num_elec_a):
      occupied_list.append(i*2)
  for i in range(num_elec_b):
      occupied_list.append(i*2+1)
  
  print(" Build reference state with %4i alpha and %4i beta electrons" %(num_elec_a,num_elec_b), occupied_list)
  
  reference_ket = scipy.sparse.csc_matrix(openfermion.jw_configuration_state(occupied_list, 2*norb)).transpose()
  print(f'REF KET: {reference_ket}')
  
  [e,v] = scipy.sparse.linalg.eigsh(hamiltonian.real,1,which='SA',v0=reference_ket.todense())
  
      
  for ei in range(len(e)):
      S2 = v[:,ei].conj().T.dot(s2.dot(v[:,ei]))
      print(" State %4i: %12.8f au  <S2>: %12.8f" %(ei,e[ei]+ene_inact,S2))
  
      
  fermi_ham += FermionOperator((),ene_inact)
  pyscf.tools.molden.from_mo(mol, "full.molden", sq_ham.C)
  
  pool = operator_pools.singlet_GSD()
  pool.init(norb, num_elec_a, num_elec_b, norb - num_elec_a, norb - num_elec_b)
  
  
  adapt_thresh = 1e-4
  theta_thresh = 1e-4
  adapt_maxiter = 200
  adapt_conver= 'norm'
  random.seed(10)
  [e,v,params] = vqe_methods.adapt_vqe(fermi_ham, pool, reference_ket, adapt_conver, adapt_thresh, 
                                      theta_thresh, adapt_maxiter,
                                      psi4_filename   = "psi4_%12.12f"%random.random())
  
  print(" Final ADAPT-VQE energy: %12.15f" %e)
  print(" <S^2> of final state  : %12.8f" %(v.conj().T.dot(s2.dot(v))[0,0].real))
  
  end = time.time()
  elapsed_time = end - start
  
  with open(OUTPUTFILE2, "a") as f:
    f.write(f"{hf_ene:>10.6f} {e:>10.6f} {r:>10.2f} {adapt_thresh:>8.4f} {theta_thresh:>8.4f} time: {elapsed_time:>20.4f}\n")
    '''