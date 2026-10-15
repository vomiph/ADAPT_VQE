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


# =============================================================================
#  CẤU HÌNH ĐẦU VÀO — chỉnh sửa ở đây
# =============================================================================

class ADAPTConfig:
    """
    Toàn bộ tham số đầu vào nằm ở đây.
    Bạn chỉ cần chỉnh class này, không cần đụng vào phần còn lại.
    """
    # --- Phân tử ---
    molecule     = "H6"        # tên phân tử: 'H6', 'H4', 'N2', 'LiH', ...
    basis        = "cc-pvdz"   # basis set
    spin         = 0           # 2S (số electron alpha - beta)
    n_orbital    = 6           # số orbital active
    num_particles = [3, 3]     # [n_alpha, n_beta] trong active space
    nocc_inact   = [0, 0]      # [n_frozen_alpha, n_frozen_beta]

    # --- Dải bond length ---
    r_ini        = 0.4         # bond length bắt đầu
    r_final      = 2.05        # bond length kết thúc
    step         = 0.05        # bước nhảy

    # --- ADAPT-VQE ---
    adapt_thresh  = 1e-4       # ngưỡng hội tụ ADAPT
    theta_thresh  = 1e-4       # ngưỡng gradient BFGS
    adapt_maxiter = 200        # số vòng lặp tối đa
    adapt_conver  = "norm"     # tiêu chí hội tụ: 'norm' hoặc 'var'
    random_seed   = 10         # seed random

    # --- PySCF ---
    max_memory       = 10000   # RAM tối đa (MB)
    initial_pyscf_dm = "sad"   # initial guess SCF

    # --- ROBMP2 Downfold ---
    use_downfold  = True       # có dùng downfold không
    second_order  = True       # dùng second-order ROBMP2


# =============================================================================
#  WORKFLOW — không cần chỉnh sửa bên dưới
# =============================================================================

class ADAPTWorkflow:
    """Điều phối toàn bộ workflow ADAPT-VQE dựa trên ADAPTConfig."""

    def __init__(self, config: ADAPTConfig):
        self.cfg = config
        random.seed(config.random_seed)

        # Xác định loại phân tử và thư mục output
        self.n_atoms, self.folder, self.H6ring, self.H4lattice, \
            self.H6lattice, self.LiH, self.N2 = minor.pick(config.molecule)

        base = f"{config.molecule}_DFold_{config.n_orbital}o_{config.basis}_ROBMP2_RAMenhanced"
        self.OUTPUTPATH = os.path.join(self.folder, base + ".txt")
        self.OUTPUT_HF  = os.path.join(self.folder,
            f"{config.molecule}_HFDFold_{config.n_orbital}o_{config.basis}_ROBMP2_RAMenhanced.txt")

        # Khởi tạo file output
        for path in [self.OUTPUTPATH, self.OUTPUT_HF]:
            with open(path, "a") as f:
                f.write("\n")

    # ------------------------------------------------------------------
    def _build_mol(self, r: float) -> gto.Mole:
        """Tạo đối tượng PySCF Mole tại bond length r."""
        cfg = self.cfg
        mol = gto.Mole()
        mol.basis      = cfg.basis
        mol.spin       = cfg.spin
        mol.max_memory = cfg.max_memory

        if self.H6ring:
            mol.atom = [
                ['H', (0, r * np.cos(k * 2 * np.pi / 6),
                           r * np.sin(k * 2 * np.pi / 6))]
                for k in range(self.n_atoms)
            ]
        elif self.H4lattice:
            mol.atom = [
                ['H', (0.0, 0.0, 0.0)], ['H', (0.0, r, 0.0)],
                ['H', (r,   0.0, 0.0)], ['H', (r,   r, 0.0)],
            ]
        elif self.H6lattice:
            mol.atom = [
                ['H', (0.0, 0.0, 0.0)], ['H', (0.0, r,   0.0)],
                ['H', (0.0, 2*r, 0.0)], ['H', (r,   0.0, 0.0)],
                ['H', (r,   r,   0.0)], ['H', (r,   2*r, 0.0)],
            ]
        elif self.N2:
            mol.atom = [['N', (0.0, 0.0, 0.0)], ['N', (0.0, 0.0, r)]]
        else:
            mol.atom = [['H', (0.0, 0.0, i * r)] for i in range(self.n_atoms)]

        mol.build()
        return mol

    # ------------------------------------------------------------------
    def _run_single(self, r: float):
        """Chạy toàn bộ workflow tại 1 giá trị bond length r."""
        cfg   = self.cfg
        start = time.time()

        # ── 1. Build phân tử ──────────────────────────────────────────
        mol = self._build_mol(r)
        print("Tong so orbital (nao):", mol.nao_nr())

        n_act      = [cfg.n_orbital, cfg.n_orbital]
        nocc_inact = cfg.nocc_inact
        n_frozen   = nocc_inact[0]
        active_space = range(n_frozen, n_frozen + n_act[0])
        nalpha, nbeta = cfg.num_particles

        caslist_a = list(range(nocc_inact[0] + 1,
                               n_act[0] + nocc_inact[0] + 1))
        caslist_b = caslist_a

        print(f"CASLIST_a: {caslist_a} ")
        print(f" CASLIST_b: {caslist_b}")
        print(f"NUMBER OF ACTIVE ORBITALS: {cfg.n_orbital}")

        # ── 2. RHF ───────────────────────────────────────────────────
        print(f"n_frozen: {n_frozen}")
        print(f"active_space: {list(active_space)}")
        print(f"num_orbitals: {len(list(active_space))}")
        

        # ── 3. ROBMP2 ─────────────────────────────────────────────────
        mydft = scf.RKS(mol)
        mydft.xc = 'b3lyp'
        mydft.kernel()
        S  = mydft.get_ovlp()

        n_electrons = int(sum(mydft.mo_occ[active_space]))
        num_elec_a  = (n_electrons + mol.spin) // 2
        num_elec_b  = (n_electrons - mol.spin) // 2
        nelec       = (num_elec_a, num_elec_b)
        norb        = n_act[0]

        print(f"n_electrons: {n_electrons}")
        print(f"mol.spin: {mol.spin}")
        print(f"num_elec_a: {num_elec_a}")
        print(f"num_elec_b: {num_elec_b}")

        robmp = OBMP2_faster(mydft)
        robmp.second_order = cfg.second_order
        robmp.kernel()
        e_obmp = getattr(robmp, "ene_tot", None)

        if mydft.mo_occ.ndim == 1:
            nocc = np.count_nonzero(mydft.mo_occ > 0)
            print(f"So orbital chiem giu (RHF): {nocc}")

        mycas     = mcscf.CASCI(mydft, ncas=n_act[0], nelecas=sum(nelec))
        mo_sorted = mcscf.sort_mo(mycas, robmp.mo_coeff, caslist_a)

        # ── 4. ROBMP2 Downfold ────────────────────────────────────────
        nocc_act = cfg.num_particles[0]
        print(f"nact = {n_act}, nocc_act = {nocc_act}")

        robact = ROBMP2_downfold(mydft, nact=n_act[0], nocc_act=nocc_act)
        robact.mo_coeff    = mo_sorted
        robact.mo_energy   = robmp.mo_energy
        robact.c0_tot      = getattr(robmp, "c0_tot", None)
        robact.ene_tot     = getattr(robmp, "ene_tot", None)
        robact.fock_hf     = getattr(robmp, "fock_hf", None)
        robact.c1          = getattr(robmp, "c1", None)
        robact.second_order = cfg.second_order
        robact.tmp1        = robmp.tmp1
        robact.tmp1_bar    = robmp.tmp1_bar
        robact.kernel()

        h1        = robact.h1mo_act_eff
        h2        = robact.h2mo_act
        ene_inact = robact.ene_inact

        # ── 5. Hamiltonian ────────────────────────────────────────────

        sq_ham = pyscf_helper.SQ_Hamiltonian()
        sq_ham.init(h1, h2, mo_sorted, S)
        hf_ene = ene_inact + sq_ham.energy_of_determinant(
            range(nelec[0]), range(nelec[1]))
        print("HF Energy (CASCI): %12.8f" % hf_ene)

        fermi_ham   = sq_ham.export_FermionOperator()
        hamiltonian = openfermion.get_sparse_operator(fermi_ham)

        s2 = vqe_methods.Make_S2(norb)

        # ── 6. Reference state ────────────────────────────────────────
        occupied_list = (
            [i * 2     for i in range(num_elec_a)] +
            [i * 2 + 1 for i in range(num_elec_b)]
        )
        print(f" Build reference state with {num_elec_a:4d} alpha "
              f"and {num_elec_b:4d} beta electrons {occupied_list}")

        reference_ket = scipy.sparse.csc_matrix(
            openfermion.jw_configuration_state(occupied_list, 2 * norb)
        ).transpose()

        [e, v] = scipy.sparse.linalg.eigsh(
            hamiltonian.real, 1, which='SA',
            v0=reference_ket.todense()
        )
        for ei in range(len(e)):
            S2 = v[:, ei].conj().T.dot(s2.dot(v[:, ei]))
            print(f" State {ei:4d}: {e[ei]+ene_inact:.8f} au  <S2>: {S2:.8f}")

        fermi_ham += FermionOperator((), ene_inact)
        pyscf.tools.molden.from_mo(mol, "full.molden", sq_ham.C)

        # ── 7. Operator pool ──────────────────────────────────────────
        pool = operator_pools.singlet_GSD()
        pool.init(norb, num_elec_a, num_elec_b,
                  norb - num_elec_a, norb - num_elec_b)

        # ── 8. ADAPT-VQE ──────────────────────────────────────────────
        [e, v, params, n_iter_final] = vqe_methods.adapt_vqe(
            fermi_ham, pool, reference_ket,
            cfg.adapt_conver,
            cfg.adapt_thresh,
            cfg.theta_thresh,
            cfg.adapt_maxiter,
            psi4_filename=f"psi4_{random.random():.12f}",
        )

        print(f" Final ADAPT-VQE energy: {e:.15f}")
        print(f" <S^2> of final state  :  {v.conj().T.dot(s2.dot(v))[0,0].real:.8f}")

        # ── 9. Ghi kết quả ────────────────────────────────────────────
        elapsed = time.time() - start
        with open(self.OUTPUTPATH, "a") as f:
            f.write(f"{r:>4.2f} {e:>10.16f} runtime: {elapsed:>10.4f} "
                    f"{n_iter_final:>4.0f} {cfg.adapt_thresh:>5.4f} "
                    f"{cfg.theta_thresh:>5.4f}  \n")
        with open(self.OUTPUT_HF, "a") as f:
            f.write(f"{r:>4.2f} {hf_ene:>10.16f} "
                    f"{n_iter_final:>4.0f} {cfg.adapt_thresh:>5.4f} "
                    f"{cfg.theta_thresh:>5.4f}\n")

    # ------------------------------------------------------------------
    def run(self):
        """Chạy ADAPT-VQE trên toàn bộ dải bond length."""
        cfg = self.cfg
        num_points = int(round((cfg.r_final - cfg.r_ini) / cfg.step)) + 1
        r_array    = np.linspace(cfg.r_ini, cfg.r_final, num_points)

        for r in r_array:
            self._run_single(r)

        for path in [self.OUTPUTPATH, self.OUTPUT_HF]:
            with open(path, "a") as f:
                f.write("\n ------------------------------ \n")


if __name__ == "__main__":
    config   = ADAPTConfig()
    workflow = ADAPTWorkflow(config)
    workflow.run()