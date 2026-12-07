"""
ADAPTVQE_Downfold_Proj1.py  (ban cap nhat)
==========================================
ADAPT-VQE tren Hamiltonian downfold OBMP2, voi 4 che do chon toan tu de so sanh
tren CUNG he, CUNG active space:

  grad  : ADAPT goc, chon theo |g|, theta0 = 0                       (baseline 0)
  proj1 : heuristic cu cua proj1: score = g^2/|d_eps|, theta0=-g/(2 d_eps)   (baseline 1)
  fock  : mo hinh hai muc, H_kk ~ 2*N*d_eps (can pool singlet_SD)    (de xuat, ban re)
  exact : mo hinh hai muc, H_kk = <[[H,A],A]> chinh xac (statevector) (oracle, gioi han tren)

Can co cung thu muc:  hkk_selection.py, vqe_methods_hkk.py  (va vqe_methods_proj1.py
neu chay che do proj1), operator_pools.py, pyscf_helper.py, tVQE.py, minor_helper.py.

Cach chon scheme (khong can terminal): trong ADAPT_INPUT.json them muc "SELECTION",
dat scheme nao muon chay = true (bat nhieu scheme -> chay lan luot tat ca o moi diem r,
dung chung 1 lan OBMP2 + downfolding):

  "SELECTION": {
      "grad":  false,
      "proj1": false,
      "fock":  true,
      "exact": false,
      "pool": "SD",                  # tuy chon: "SD" | "GSD" (fock luon bi ep ve SD)
      "hot_start": true,             # tuy chon: ap dung cho fock / exact
      "energy_source": "active_fock",# tuy chon: nguon epsilon cho fock: "active_fock" | "obmp2"
      "proj1_energy_source": "obmp2",# tuy chon: nguon epsilon cho proj1
      "diag": false                  # tuy chon: ghi Spearman moi vong (chi nen bat voi he nho)
  }

Dong lenh (tuy chon, ghi de JSON):  --mode {grad,proj1,fock,exact} --pool {SD,GSD}
  --hot-start {on,off} --energy-source {active_fock,obmp2} --diag
  (--mode chay DUNG 1 scheme va bo qua cac co true/false trong JSON)

Ten file ket qua co them hau to <mode>_<pool>... nen cac scheme khong ghi de nhau.
Cac cot moi (mode, sai so so voi FCI cua active space) nam CUOI moi dong, de khong
lam hong cac script ve do thi dang doc cac cot cu.
"""
import warnings
import argparse
import math
import random
import os
import sys
import json
import time

import numpy as np
import scipy
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
import openfermion
from openfermion import *
import pyscf
from pyscf import lib
from pyscf import gto, scf, mcscf, fci, ao2mo, lo, cc
from pyscf.tools import molden

sys.path.append('/home/vmphuoc/pyCMF/src/')
sys.path.append('/home/vmphuoc/VQE')
from pycmf.OBMP import OBMP2
from pycmf.OBDF import OBMP2_downfold

import vqe_methods_hkk                      # adapt_vqe moi (grad / exact / fock) + Make_S2
import operator_pools
import pyscf_helper
from tVQE import *
import minor_helper as minor
from no_block import build_no_downfold

INPUTFILE_DEFAULT = 'ADAPT_INPUT.json'


# --------------------------------------------------------------------------------------
#  Doc tham so
# --------------------------------------------------------------------------------------
def load_parameters(inputfile):
    if not os.path.exists(inputfile):
        print(f"ERROR: Cannot find input file: {inputfile}")
        return None
    try:
        print(f"Taking data from {inputfile}")
        with open(inputfile, 'r') as f:
            data = json.load(f)
        params = {}
        for key in ("BOND_LENGTH", "STEP", "THRESHOLD", "ADAPT_MAXITER", "BASIS", "MOLECULE",
                    "OPENSHELL", "NUM_of_ORBITALS", "PYSCF", "ORBITAL", "SELECTION", "ACTIVE_SPACE"):
            params.update(data.get(key, {}))
        return params
    except json.JSONDecodeError:
        print(f"ERROR: Invalid input file. Please check file: {inputfile}.")
        return None
    except Exception as e:
        print(f"ERROR when reading input file {inputfile}: {e}")
        return None


ap = argparse.ArgumentParser(description="ADAPT-VQE + OBMP2 downfolding, nhieu che do chon toan tu")
ap.add_argument('--input', default=INPUTFILE_DEFAULT)
ap.add_argument('--mode', choices=['grad', 'plain', 'proj1', 'fock', 'exact'])
ap.add_argument('--pool', choices=['SD', 'GSD'])
ap.add_argument('--hot-start', choices=['on', 'off'])
ap.add_argument('--energy-source', choices=['active_fock', 'obmp2'])
ap.add_argument('--diag', action='store_true', help='ghi tuong quan hang (Spearman) moi vong lap')
cli, _unknown = ap.parse_known_args()

params = load_parameters(cli.input)
if params is None:
    sys.exit(1)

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


def pick(cli_val, key, default):
    return cli_val if cli_val is not None else params.get(key, default)


MODE_KEYS = ['grad', 'proj1', 'fock', 'exact']


def as_bool(x):
    if isinstance(x, str):
        return x.strip().lower() in ('true', '1', 'yes', 'on')
    return bool(x)


# --- scheme nao duoc chay ---
if cli.mode is not None:
    selected = ['grad' if cli.mode == 'plain' else cli.mode]
else:
    selected = [m for m in MODE_KEYS if as_bool(params.get(m, False))]
    if not selected and 'select_mode' in params:          # tuong thich kieu cu
        sm = params['select_mode']
        selected = ['grad' if sm == 'plain' else sm]
if not selected:
    print("ERROR: chua chon scheme nao. Trong ADAPT_INPUT.json, muc \"SELECTION\", dat it nhat mot trong "
          "'grad', 'proj1', 'fock', 'exact' = true (hoac dung --mode).")
    sys.exit(1)
for m in selected:
    if m not in MODE_KEYS:
        print(f"ERROR: scheme '{m}' khong hop le. Chon trong {MODE_KEYS}.")
        sys.exit(1)

# --- cau hinh chung ---
# fock can pool occ->vir (SD). Neu co fock thi mac dinh moi scheme dung SD de so sanh cung pool.
global_pool = pick(cli.pool, 'pool', 'SD' if 'fock' in selected else 'GSD')
if cli.hot_start is not None:
    hot_user = (cli.hot_start == 'on')
elif params.get('hot_start', None) is not None:
    hot_user = as_bool(params['hot_start'])
else:
    hot_user = None
fock_source = pick(cli.energy_source, 'energy_source', 'active_fock')
proj1_source = params.get('proj1_energy_source', 'obmp2')
want_diag = bool(cli.diag or as_bool(params.get('diag', False)))


def make_cfg(mode):
    """Cau hinh cho tung scheme.
    Nguon epsilon:  active_fock = duong cheo Fock cua H_OBDF (h1_eff + J/K orbital active bi chiem)
                    obmp2       = obmp2.mo_energy[active_space]  (cach cu cua proj1)"""
    pool_type = global_pool
    if mode == 'fock' and pool_type != 'SD':
        print("WARNING: scheme 'fock' chi dung duoc voi pool SD (occ->vir). Doi sang SD.")
        pool_type = 'SD'
    hot = (hot_user if hot_user is not None else True) if mode in ('fock', 'exact') else False
    if mode == 'fock':
        es = fock_source
    elif mode == 'proj1':
        es = proj1_source
    else:
        es = 'n/a'
    tag = f"{mode}_{pool_type}"
    if mode in ('fock', 'proj1'):
        tag += f"_{es}"
    if mode in ('fock', 'exact') and hot:
        tag += "_hot"
    return dict(mode=mode, pool_type=pool_type, hot_start=hot, energy_source=es, tag=tag)


CFGS = [make_cfg(m) for m in selected]

print("=" * 80)
print("CAC SCHEME SE CHAY (lan luot o moi diem r):")
for c in CFGS:
    print(f"  - {c['tag']:<40s} pool={c['pool_type']:<3s} hot_start={c['hot_start']!s:<5s} "
          f"energy_source={c['energy_source']}")
print(f"diag: {want_diag}")
print("=" * 80)

# Mot so initial guess khac nhu 'atom', 'minao', 'hcore', '1e'...
# Initial guess mac dinh la 'sad' - superposition of atomic densities

mol = gto.Mole()
mol.basis = basis
mol.spin = spin
mol.max_memory = 10000
print("mol.max_memory =", mol.max_memory)
print(f"Basis: {basis}")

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

folder_name += "_OBDF_actF_NOs"
os.makedirs(folder_name, exist_ok=True)

num_points = int(round((r_final - r_ini) / step)) + 1
r_array = np.linspace(r_ini, r_final, num_points)


def tenfile(folder_name, tag):
    nt = f'NormThre=1e{math.log10(adapt_thresh):.0f}_GradThre=1e{math.log10(gtol):.0f}_ParamThre=1e{math.log10(param_thresh):.0f}'
    suffix = '_AS_5678910' if N2 else ''
    OUTPUTFILE = f'{molecule}_OBDF_actF_NOs_{n_orbital}o_{basis}_{nt}{suffix}_{tag}.txt'
    OUTPUTPATH = os.path.join(folder_name, OUTPUTFILE)
    return OUTPUTFILE, OUTPUTPATH


# --------------------------------------------------------------------------------------
#  Ham phu: Fock cua Hamiltonian active va kiem tra quy uoc ky hieu h2
# --------------------------------------------------------------------------------------
def active_fock(h1, h2, nocc):
    """Fock dong vo: f_pq = h_pq + sum_j [2 (pq|jj) - (pj|jq)]   (h2 o ky hieu chemist (pq|rs))."""
    h1 = np.asarray(h1)
    h2 = np.asarray(h2)
    return (h1
            + 2.0 * np.einsum('pqjj->pq', h2[:, :, :nocc, :nocc])
            - np.einsum('pjjq->pq', h2[:, :nocc, :nocc, :]))


def closed_shell_det_energy(h1, h2, nocc):
    """E(det) = 2 sum_i h_ii + sum_ij [2 (ii|jj) - (ij|ji)]  (khong gom ene_inact)."""
    h1 = np.asarray(h1)
    h2 = np.asarray(h2)
    e1 = 2.0 * np.trace(h1[:nocc, :nocc])
    j = np.einsum('iijj->', h2[:nocc, :nocc, :nocc, :nocc])
    k = np.einsum('ijji->', h2[:nocc, :nocc, :nocc, :nocc])
    return e1 + 2.0 * j - k


def build_spin_energies(h1, h2, nocc, n_orb, e_det_ref, obmp2_energies, source, is_open_shell, tol=1e-6):
    """Tra ve (spin_energies, nguon_thuc_su_dung). Thu tu spin-orbital: 0a,0b,1a,1b,..."""
    if source == 'active_fock' and not is_open_shell:
        try:
            h2a = np.asarray(h2)
            if h2a.shape == (n_orb,) * 4:
                e_chk = closed_shell_det_energy(h1, h2a, nocc)
                if abs(e_chk - e_det_ref) < tol:
                    f_act = active_fock(h1, h2a, nocc)
                    off = np.max(np.abs(f_act - np.diag(np.diag(f_act))))
                    print(f"Active Fock OK (E_det check {e_chk:.10f} vs {e_det_ref:.10f}); "
                          f"max |off-diagonal| = {off:.3e}")
                    print("  diag(f_act) =", np.round(np.diag(f_act), 6))
                    return np.repeat(np.diag(f_act), 2), 'active_fock'
                print(f"WARNING: E_det check FAILED ({e_chk:.10f} vs {e_det_ref:.10f}): h2 co the khong phai "
                      f"ky hieu chemist. Quay ve obmp2.mo_energy.")
            else:
                print(f"WARNING: h2 shape {h2a.shape} khong phai ({n_orb},)*4. Quay ve obmp2.mo_energy.")
        except Exception as ex:
            print(f"WARNING: khong dung duoc Fock active ({ex}). Quay ve obmp2.mo_energy.")
    elif source == 'active_fock' and is_open_shell:
        print("WARNING: Fock active chi cai dat cho dong vo. Dung obmp2.mo_energy.")
    return np.repeat(np.asarray(obmp2_energies), 2), 'obmp2'


# --------------------------------------------------------------------------------------
#  Vong lap theo do dai lien ket
# --------------------------------------------------------------------------------------
written_paths = []

for r in r_array:
  print(f"Bondlength: {r}")
  print(f"ADAPT Norm convergence threshold: {adapt_thresh}")
  print(f"ADAPT optimizer gradient threshold gtol: {gtol}")
  print(f"ADAPT param (CUT) threshold: {param_thresh}")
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
    n_core = [4, 4]
    caslist_a = [5, 6, 7, 8, 9, 10]
    caslist_b = [5, 6, 7, 8, 9, 10]
  elif C2H2:
    n_core = [6, 6]
  elif LiH:
    n_core = [0, 0]
    if n_orbital == 8:
      caslist_a = [1, 2, 3, 6, 7, 15, 16, 19]
      caslist_b = [1, 2, 3, 6, 7, 15, 16, 19]
    elif n_orbital == 6:
      caslist_a = [1, 2, 6, 15, 16, 19]
      caslist_b = [1, 2, 6, 15, 16, 19]
    elif n_orbital == 4:
      caslist_a = [1, 2, 3, 7]
      caslist_b = [1, 2, 3, 7]
  elif H2O:
    n_core = [2, 2]
    caslist_a = [3, 4, 5, 6, 7, 8]
    caslist_b = [3, 4, 5, 6, 7, 8]
  else:
    n_core = [0, 0]
    caslist_a = list(range(n_core[0] + 1, n_act[0] + n_core[0] + 1))
    caslist_b = list(range(n_core[1] + 1, n_act[1] + n_core[1] + 1))

  # ---- Active space tu ADAPT_INPUT.json (ACTIVE_SPACE) ----
  # Uu tien: full_space > caslist > nact > mac dinh theo phan tu
  nmo = mol.nao_nr()
  json_caslist = params.get('caslist', None)
  json_nact = params.get('nact', None)
  if params.get('full_space', False):
    caslist_a = list(range(1, nmo + 1))
    n_core = [0, 0]
    nact_final = nmo
    src = 'full_space'
  elif json_caslist:
    caslist_a = [int(c) for c in json_caslist]
    nact_final = len(caslist_a)
    src = 'caslist (json)'
  elif json_nact is not None:
    nact_final = int(json_nact)
    caslist_a = list(range(n_core[0] + 1, n_core[0] + nact_final + 1))
    src = 'nact (json)'
  else:
    nact_final = n_orbital
    src = 'mac dinh theo phan tu'
  if nact_final > nmo:
    raise ValueError(f"nact = {nact_final} lon hon so MO = {nmo}")
  caslist_b = list(caslist_a)
  n_act = [nact_final, nact_final]
  n_orbital = nact_final
  print(f"ACTIVE SPACE: nact = {nact_final} / nmo = {nmo} | nguon: {src} | caslist = {caslist_a}")

  num_particles = [n_atoms//2, n_atoms - n_atoms//2]  # Closed shell -> num_particles_a = num_particles_b
  print(caslist_a)
  print('NUMBER OF ACTIVE ORBITALS: ' + str(n_orbital))
  caslist = [caslist_a, caslist_b]

  active_space = (np.array(caslist_a) - 1).tolist()
  num_orbitals = len(active_space)

  #==============================Thong tin dau vao==============================

  if openshell:
    myuhf = scf.UHF(mol)
    myuhf.init_guess = ini_pyscf_dm
    myuhf.kernel()
  else:
    myrhf = scf.RHF(mol)
    myrhf.init_guess = ini_pyscf_dm
    myrhf.kernel()

  n_electrons = int(sum(myrhf.mo_occ[active_space]))  # Number of electrons in the active space
  print(f'Number of electrons in active space = {n_electrons}')

  num_elec_a = (n_electrons + mol.spin) // 2
  num_elec_b = (n_electrons - mol.spin) // 2
  nelec = (num_elec_a, num_elec_b)

  print("USING OBMP2 ORBITALS")
  if openshell:
    obmp2 = OBMP2(myuhf)
  else:
    obmp2 = OBMP2(myrhf)
  obmp2.second_order = True
  obmp2.kernel()
  # ============ NO DOWNFOLD (thay cho canonical CASCI) ============
  assert not openshell, "Scheme NO hien chi cho closed-shell"
  S = myrhf.get_ovlp()
  nb = build_no_downfold(obmp2, myrhf, caslist_a, S)
  robact = nb['robact']
  Cact = nb['C_act']                       # AO x nact, cho SQ_Hamiltonian
  nocc_act = nb['nocc_act']                # tu NO that
  no_fallback_energies = nb['fock_act_diag']   # duong cheo Fock NO active (nguon 'obmp2' trong scheme nay)
  print(f"nocc_act = {nocc_act} | n_electrons(canonical active) = {n_electrons}")
  assert n_electrons == 2 * nocc_act, "So electron active canonical khong khop NO active"
  num_elec_a = nocc_act
  num_elec_b = nocc_act
  nelec = (num_elec_a, num_elec_b)

  h1 = robact.h1mo_act_eff
  h2 = robact.h2mo_act
  ene_inact = robact.ene_inact

  assert h1.shape[0] == Cact.shape[1], "h1 phai co kich thuoc nact x nact"
  sq_ham = pyscf_helper.SQ_Hamiltonian()
  sq_ham.init(h1, h2, Cact, S)
  e_det_ref = sq_ham.energy_of_determinant(range(nelec[0]), range(nelec[1]))
  hf_ene = ene_inact + e_det_ref
  print("HF Energy: %12.8f" % hf_ene)

  fermi_ham = sq_ham.export_FermionOperator()
  hamiltonian = openfermion.get_sparse_operator(fermi_ham)

  s2 = vqe_methods_hkk.Make_S2(n_orbital)

  occupied_list = []
  for i in range(num_elec_a):
      occupied_list.append(i*2)
  for i in range(num_elec_b):
      occupied_list.append(i*2+1)

  print(" Build reference state with %4i alpha and %4i beta electrons" % (num_elec_a, num_elec_b), occupied_list)

  reference_ket = scipy.sparse.csc_matrix(openfermion.jw_configuration_state(occupied_list, 2*n_orbital)).transpose()

  [e, v] = scipy.sparse.linalg.eigsh(hamiltonian.real, 1, which='SA', v0=reference_ket.todense())

  for ei in range(len(e)):
      S2 = v[:, ei].conj().T.dot(s2.dot(v[:, ei]))
      print(" State %4i: %12.8f au  <S2>: %12.8f" % (ei, e[ei] + ene_inact, S2))

  # FCI cua CHINH Hamiltonian active (moc so sanh dung; khong dung CCSD/FCI toan he)
  e_fci_active = float(e[0]) + float(ene_inact)

  fermi_ham += FermionOperator((), ene_inact)
  pyscf.tools.molden.from_mo(mol, "full.molden", sq_ham.C)

  t_setup = time.time() - start      # OBMP2 + downfolding + FCI (dung chung cho moi scheme)

  for cfg in CFGS:
      select_mode = cfg['mode']
      pool_type = cfg['pool_type']
      hot_start = cfg['hot_start']
      energy_source = cfg['energy_source']
      tag = cfg['tag']
      t_mode0 = time.time()
      print("-" * 80)
      print(f"[r = {r}] SCHEME: {tag}")

      OUTPUTFILE, OUTPUTPATH = tenfile(folder_name, tag)
      if OUTPUTPATH not in written_paths:
          written_paths.append(OUTPUTPATH)
      with open(OUTPUTPATH, "a") as f:
          f.write('\n')

      # ---------------- Pool ----------------
      if pool_type == 'SD':
          pool = operator_pools.singlet_SD()
      else:
          pool = operator_pools.singlet_GSD()
      pool.init(n_orbital, num_elec_a, num_elec_b, n_orbital - num_elec_a, n_orbital - num_elec_b)
      print(f"Pool {pool_type}: {pool.n_ops} toan tu")

      # ---------------- Nang luong orbital (chi 'fock' va 'proj1' can) ----------------
      spin_energies = None
      energy_source_used = 'n/a'
      if select_mode in ('fock', 'proj1'):
          spin_energies, energy_source_used = build_spin_energies(
              h1, h2, num_elec_a, n_orbital, e_det_ref,
              no_fallback_energies, energy_source, openshell)
          print(f"spin_energies (nguon: {energy_source_used}):", np.round(spin_energies, 6))

      adapt_conver = 'norm'
      random.seed(10)

      diag_file = None
      if want_diag and select_mode in ('grad', 'fock', 'exact'):
          diag_file = os.path.join(folder_name, f"rank_diag_{molecule}_{tag}_r{r:.2f}.txt")
          if os.path.exists(diag_file):
              os.remove(diag_file)

      psi4_name = "psi4_%12.12f" % random.random()
      try:
          if select_mode == 'proj1':
              import vqe_methods_proj1            # baseline cu (chi import khi can)
              [e, v, params_opt, n_iter_final, gradcal_totaltime, optimize_totaltime, nfev, njev, nit] = vqe_methods_proj1.adapt_vqe(
                  fermi_ham, pool, reference_ket, adapt_conver, adapt_thresh,
                  gtol, ftol, xtol, adapt_maxiter,
                  psi4_filename=psi4_name,
                  spin_energies=spin_energies)
          else:
              [e, v, params_opt, n_iter_final, gradcal_totaltime, optimize_totaltime, nfev, njev, nit] = vqe_methods_hkk.adapt_vqe(
                  fermi_ham, pool, reference_ket, adapt_conver, adapt_thresh,
                  gtol, ftol, xtol, adapt_maxiter,
                  psi4_filename=psi4_name,
                  spin_energies=spin_energies,
                  select_mode=select_mode,
                  hot_start=hot_start,
                  diag_file=diag_file)
      except UnboundLocalError:
          # Loi cu cua adapt_vqe: hoi tu ngay o vong 0 (HF da du tot) -> khong co trial_model
          print(" ADAPT hoi tu ngay o vong 0: khong them toan tu nao, dung nang luong HF.")
          e, v, params_opt, n_iter_final = hf_ene, reference_ket.toarray(), [], 0
          gradcal_totaltime, optimize_totaltime = 0.0, 0.0

      print(" Final ADAPT-VQE energy: %12.15f" % e)
      print(" <S^2> of final state  : %12.8f" % (v.conj().T.dot(s2.dot(v))[0, 0].real))
      err_fci = float(e) - e_fci_active
      print(" FCI (active space)    : %12.15f   error = %.3e Ha (%.4f mHa)" % (e_fci_active, err_fci, err_fci*1e3))

      elapsed_time = t_setup + (time.time() - t_mode0)
      with open(OUTPUTPATH, "a") as f:
          f.write(f"{r:>4.2f} {e:>10.16f} reference_ene: {hf_ene:>10.16f} total_runtime: {elapsed_time:>10.2f} gradcal_time: {gradcal_totaltime:>10.2f} optimize_time: {optimize_totaltime:>10.2f} n_ite: {nit} nfev: {nfev} njev: {njev} TotalNorm_threshold: 1e{math.log10(adapt_thresh):.0f} gtol: 1e{math.log10(gtol):.0f}  ftol: 1e{math.log10(ftol):.0f}  xtol: 1e{math.log10(xtol):.0f} "
                  f"mode: {tag} FCI_active: {e_fci_active:>10.16f} err_FCI: {err_fci:.6e} \n")

for _path in written_paths:
  with open(_path, "a") as f:
    f.write('\n ------------------------------ \n')