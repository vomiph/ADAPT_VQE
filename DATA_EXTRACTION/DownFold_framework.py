from pyscf.mp import UOBMP2_faster, UOBMP2_downfold, OBMP2_faster, obmp2_faster, ROBMP2_downfold
  mol = gto.Mole()
  mol.basis = 'sto-6g'
  mol.spin = 0
  mol.build()
  print("Tong so orbital (nao):", mol.nao_nr())
  n_act = [n_orbital, n_orbital]
  nocc_inact = [0, 0]     
  num_particles = [3,3]   # 2 electron: 1 alpha, 1 beta
  caslist_a = list(range(nocc_inact[0]+1,n_act[0]+nocc_inact[0]+1))
 
  caslist_b = caslist_a
  caslist = [caslist_a, caslist_b]
  #==============================Thong tin dau vao==============================
  n_frozen = nocc_inact[0]
  print('n_frozen: '+str(n_frozen))
  
  active_space = range(n_frozen, n_frozen+n_act[0])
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
  e_obmp = getattr(robmp, "ene_tot", None)
  
  if myrhf.mo_occ.ndim == 1:
    nocc = np.count_nonzero(myrhf.mo_occ > 0)
    print(f"So orbital chiem giu (RHF): {nocc}")
  
  mycas = pyscf.mcscf.CASCI(myrhf, ncas=n_act[0], nelecas=sum(nelec))
  mo_sorted = mcscf.sort_mo(mycas, robmp.mo_coeff, caslist_a)
  #mo_sorted = mo_sorted[:, nocc_inact[0]:]
  
  #==============================Dfold==============================
  nocc_act=num_particles[0]
  print(f"nact = {n_act}, nocc_act = {nocc_act} ")
  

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