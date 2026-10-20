"""
no_mapping.py
Ánh xạ active space từ canonical MO sang natural orbital (NO).
Trọng số W[i,j] = |c_{canon i, NO j}|^2 (cột NO biểu diễn theo canonical MO).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

import numpy as np


def order_no_for_downfold(mf, info, occ_thresh=1.0):
    """
    Sắp NO theo thứ tự [inact occ | act occ | act vir | ext] và trả về
    ma trận hệ số vuông đầy đủ (AO x nmo) cùng vị trí của vùng active.
    """
    noon, nomo, no_active = info['noon'], info['nomo'], info['no_active']
    nmo = nomo.shape[0]

    act_occ = [j for j in no_active if noon[j] > occ_thresh]
    act_vir = [j for j in no_active if noon[j] <= occ_thresh]
    inact = [j for j in range(nmo) if noon[j] > occ_thresh and j not in no_active]
    ext = [j for j in range(nmo) if noon[j] <= occ_thresh and j not in no_active]

    order = inact + act_occ + act_vir + ext
    C_full = mf.mo_coeff @ nomo[:, order]          # vuông: AO x nmo

    n_inact, nact = len(inact), len(no_active)
    return dict(C=C_full, order=order,
                n_inact=n_inact, nact=nact, nocc_act=len(act_occ),
                Cact=C_full[:, n_inact:n_inact + nact])   # chỉ để kiểm tra

def compute_natural_orbitals(obmp2):
    rdm1 = obmp2.make_rdm1()
    noon, nomo = np.linalg.eigh(rdm1)
    idx = np.argsort(noon)[::-1]
    return noon[idx], nomo[:, idx]


def map_canonical_to_no(obmp2, mf, caslist, occ_thresh=1.0,
                        nocc_expected=None, warn_w=0.5, warn_leak=0.1):
    """
    caslist: canonical active MO, đánh số từ 1 (đúng như input).
    Trả về dict gồm no_active (0-based, sắp theo occupation giảm dần),
    caslist_no (1-based), canon_to_no, noon, nomo.
    """
    noon, nomo = compute_natural_orbitals(obmp2)
    nocc = obmp2.nocc
    W = nomo ** 2
    cidx = [c - 1 for c in caslist]
    e_can = np.asarray(mf.mo_energy)
    occ_can = np.asarray(mf.mo_occ)

    # 1. Ghép cặp 1-1: mỗi canonical active -> một NO, tổng trọng số lớn nhất
    row, col = linear_sum_assignment(-W[cidx, :])
    pair = {caslist[r]: int(c) for r, c in zip(row, col)}
    no_active = sorted(pair.values(), key=lambda j: -noon[j])
    caslist_no = [j + 1 for j in no_active]

    print("\n" + "=" * 96)
    print("1) CANONICAL ACTIVE -> NATURAL ORBITAL")
    print("=" * 96)
    print(f"{'canon':>6} {'E_canon':>10} {'occ':>4} | {'NO':>4} {'noon':>8} "
          f"{'w(canon->NO)':>13} {'leak_out':>9}")
    for c in caslist:
        i = c - 1
        j = pair[c]
        w = W[i, j]
        leak = 1.0 - W[i, no_active].sum()
        flag = "  <-- WARNING: trọng số thấp" if w < warn_w else ""
        flag += "  <-- WARNING: rò ra ngoài không gian NO" if leak > warn_leak else ""
        print(f"{c:>6} {e_can[i]:>10.5f} {occ_can[i]:>4.0f} | {j+1:>4} "
              f"{noon[j]:>8.4f} {w:>13.4f} {leak:>9.4f}{flag}")

    print("\n2) NATURAL ORBITAL ĐÃ CHỌN (sắp theo occupation giảm dần)")
    print("=" * 96)
    print(f"{'NO':>4} {'noon':>8} | {'trọng số trong canonical active':>32} | "
          f"top canonical đóng góp")
    for j in no_active:
        in_act = W[cidx, j].sum()
        top = np.argsort(-W[:, j])[:3]
        top_s = ", ".join(f"{t+1}({W[t, j]:.2f})" for t in top)
        print(f"{j+1:>4} {noon[j]:>8.4f} | {in_act:>32.4f} | {top_s}")

    # 3. Kiểm tra khối occupied/virtual (OBDF giả định hai khối này không trộn)
    occ_like = noon > occ_thresh
    leak_occ = W[nocc:, :][:, occ_like].sum(axis=0) if occ_like.any() else np.zeros(1)
    leak_vir = W[:nocc, :][:, ~occ_like].sum(axis=0) if (~occ_like).any() else np.zeros(1)
    block_leak = max(leak_occ.max(), leak_vir.max())
    n_occ_like_act = sum(noon[j] > occ_thresh for j in no_active)

    print("\n3) KIỂM TRA")
    print("=" * 96)
    print(f"Số NO occupied-like (noon > {occ_thresh}) trong active: {n_occ_like_act}")
    if nocc_expected is not None:
        ok = "OK" if n_occ_like_act == nocc_expected else "KHÔNG KHỚP"
        print(f"nocc_act trong code = {nocc_expected} -> {ok}")
    print(f"Trộn khối occ/vir lớn nhất: {block_leak:.2e}")
    if block_leak > 1e-3:
        print("  WARNING: NO bị trộn occ/vir; OBDF trong code này giả định khối không trộn.")

    print("\n4) CASLIST MỚI (đánh số NO từ 1, để đưa vào ADAPT-VQE)")
    print("=" * 96)
    print(f"caslist_no = {caslist_no}")
    print(f"canon -> NO: {dict(sorted(pair.items()))}")

    return dict(no_active=no_active, caslist_no=caslist_no,
                canon_to_no=pair, noon=noon, nomo=nomo)