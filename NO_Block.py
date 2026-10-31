"""
no_block.py -- Downfold trong basis natural orbital (NO) theo đúng scheme của ADAPTVQE_Downfold_NO_custom.py:
  * NO chéo hoá RIÊNG khối occ-occ và vir-vir  ->  ma trận quay không trộn occ/vir
  * sắp theo [core | act_occ | act_vir | ext] bằng cách rotate với U[:, order]
  * active space lấy từ caslist canonical (1-based) bằng ghép cặp 1-1 trong từng khối
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from pycmf.OBDF import OBMP2_downfold
import obdf_no_pycmf


def natural_orbitals_blockwise(rdm1, nocc):
    nmo = rdm1.shape[0]
    U = np.zeros((nmo, nmo))
    noon = np.zeros(nmo)
    for sl in (slice(0, nocc), slice(nocc, nmo)):
        blk = 0.5 * (rdm1[sl, sl] + rdm1[sl, sl].T)
        w, v = np.linalg.eigh(blk)
        o = np.argsort(w)[::-1]
        U[sl, sl] = v[:, o]
        noon[sl] = w[o]
    k = np.argmax(np.abs(U), axis=0)
    U *= np.sign(U[k, np.arange(nmo)])
    return U, noon


def build_no_downfold(obmp2, myrhf, caslist, S, verbose=True):
    nocc = obmp2.nocc
    nmo = obmp2.mo_coeff.shape[1]

    rdm1 = obmp2.make_rdm1()
    U, noon = natural_orbitals_blockwise(rdm1, nocc)

    # Ghép canonical active -> NO (W khối-chéo nên ghép không lẫn occ/vir)
    W = U ** 2
    cidx = [c - 1 for c in caslist]
    row, col = linear_sum_assignment(-W[cidx, :])
    pair = {caslist[r]: int(c) for r, c in zip(row, col)}
    act = sorted(pair.values(), key=lambda j: -noon[j])
    act_occ = [j for j in act if j < nocc]
    act_vir = [j for j in act if j >= nocc]
    if not act_occ or not act_vir:
        raise ValueError("Active space NO cần ít nhất 1 occupied và 1 virtual NO.")

    core = [p for p in range(nocc) if p not in act_occ]
    ext = [p for p in range(nocc, nmo) if p not in act_vir]
    order = core + act_occ + act_vir + ext
    n_core, nact, nocc_act = len(core), len(act_occ) + len(act_vir), len(act_occ)

    if verbose:
        print("\n" + "=" * 80)
        print("NO ACTIVE SPACE (blockwise)")
        print("=" * 80)
        print(f"{'canon':>6} -> {'NO':>4}  NOON")
        for c in caslist:
            print(f"{c:>6} -> {pair[c] + 1:>4}  {noon[pair[c]]:.6f}")
        print(f"core NO (0-based): {core}")
        print(f"act_occ (0-based): {act_occ} | act_vir (0-based): {act_vir} | ext: {ext}")
        print(f"nact = {nact} | nocc_act = {nocc_act} | n_core = {n_core}")
        print(f"caslist_no (1-based, theo NO) = {[j + 1 for j in act]}")

    U_ord = U[:, order]
    rotated = obdf_no_pycmf.rotate_obdf_inputs(obmp2, U_ord)
    C_full = rotated['mo_coeff']
    C_act = C_full[:, n_core:n_core + nact]

    orth = np.abs(C_full.T @ S @ C_full - np.eye(nmo)).max()
    if verbose:
        print(f"C_full shape = {C_full.shape} (vuông) | C_act shape = {C_act.shape}")
        print(f"NO orthonormality error = {orth:.2e}")

    robact = OBMP2_downfold(myrhf, nact=nact, nocc_act=nocc_act)
    robact.mo_coeff = C_full
    robact.mo_energy = rotated['mo_energy']
    robact.c1 = rotated['c1']
    robact.fock_hf = rotated['fock_hf']
    robact.tmp1 = rotated['tmp1']
    robact.tmp1_bar = rotated['tmp1_bar']
    robact.c0_tot = getattr(obmp2, "c0_tot", None)
    robact.ene_tot = getattr(obmp2, "ene_tot", None)
    robact.second_order = True
    robact.kernel()

    # Năng lượng orbital active (dùng cho nguồn 'obmp2' fallback của fock/proj1, theo đúng thứ tự NO)
    fock_act = rotated['fock_hf'][n_core:n_core + nact, n_core:n_core + nact]
    fock_act_diag = np.diag(fock_act).copy()

    return dict(robact=robact, C_act=C_act, nact=nact, nocc_act=nocc_act,
                fock_act_diag=fock_act_diag, noon_act=noon[order][n_core:n_core + nact],
                caslist_no=[j + 1 for j in act], order=order)