import os
import numpy as np
from pyscf import gto, scf, mcscf, fci
from pycmf.OBMP import OBMP2
from pycmf.OBDF import OBMP2_downfold


# ==================== NATURAL ORBITALS ====================

def obmp2_rdm1(robmp):
    nocc, nmo = robmp.nocc, robmp.nmo
    t2 = robmp.tmp1.transpose(0, 2, 1, 3)                # -> [i,j,a,b]
    theta = 2.0 * t2 - t2.transpose(0, 1, 3, 2)
    doo = -np.einsum('kiab,kjab->ij', t2, theta)
    dvv = np.einsum('ijca,ijcb->ab', t2, theta)
    dm = np.zeros((nmo, nmo))
    dm[:nocc, :nocc] = 2.0 * np.eye(nocc) + doo + doo.T
    dm[nocc:, nocc:] = dvv + dvv.T
    return dm


def natural_orbitals(robmp, tol=1e-8):
    nocc = robmp.nocc
    dm = obmp2_rdm1(robmp)
    n, U = np.linalg.eigh(dm)
    idx = np.argsort(-n)
    n, U = n[idx], U[:, idx]
    leak = max(np.abs(U[nocc:, :nocc]).max(), np.abs(U[:nocc, nocc:]).max())
    if leak > tol:
        raise RuntimeError(f'NOs tr?n occ/vir (leak={leak:.1e}); '
                           f'n_HONO={n[nocc-1]:.4f}, n_LUNO={n[nocc]:.4f}')
    U[nocc:, :nocc] = 0.0
    U[:nocc, nocc:] = 0.0
    k = np.argmax(np.abs(U), axis=0)
    U *= np.sign(U[k, np.arange(U.shape[1])])
    return n, U


def order_for_obdf(n, U, nocc, act_occ, act_vir):
    act_occ, act_vir = list(act_occ), list(act_vir)
    assert all(p < nocc for p in act_occ) and all(p >= nocc for p in act_vir)
    core = [p for p in range(nocc) if p not in act_occ]
    ext = [p for p in range(nocc, len(n)) if p not in act_vir]
    order = core + act_occ + act_vir + ext
    return n[order], U[:, order]


def rotate_obdf_inputs(robmp, U):
    nocc = robmp.nocc
    Uo, Uv = U[:nocc, :nocc], U[nocc:, nocc:]
    rot = lambda M: U.T @ M @ U
    tmp1 = np.einsum('iajb,iI,aA,jJ,bB->IAJB', robmp.tmp1, Uo, Uv, Uo, Uv, optimize=True)
    tmp1_bar = tmp1 - 0.5 * tmp1.transpose(0, 3, 2, 1)
    fock_no = rot(robmp.fock)
    return dict(
        mo_coeff=robmp.mo_coeff @ U,
        fock_hf=rot(robmp.fock_hf),
        c1=rot(robmp.c1),
        tmp1=tmp1,
        tmp1_bar=tmp1_bar,
        mo_energy=np.diag(fock_no).copy(),
    )


def build_obdf_in_no(myrhf, robmp, act_occ, act_vir, second_order=True):
    n, U = natural_orbitals(robmp)
    n, U = order_for_obdf(n, U, robmp.nocc, act_occ, act_vir)
    robact = OBMP2_downfold(myrhf, nact=len(act_occ) + len(act_vir), nocc_act=len(act_occ))
    for key, val in rotate_obdf_inputs(robmp, U).items():
        setattr(robact, key, val)
    robact.c0_tot = robmp.c0_tot
    robact.ene_tot = robmp.ene_tot
    robact.second_order = second_order
    robact.kernel()
    robact.no_occ = n
    return robact


def run_fci_obdf(robact, n_act_orb, n_act_elec):
    assert n_act_elec % 2 == 0, "Closed shell c?n s? electron ch?n"
    nalpha = nbeta = n_act_elec // 2
    e_act, ci = fci.direct_spin1.FCI().kernel(
        robact.h1mo_act_eff, robact.h2mo_act, n_act_orb, (nalpha, nbeta))
    return e_act + robact.ene_inact, ci



def run_fci_plain(myrhf, n_ao, nelec):
    cas = mcscf.CASCI(myrhf, n_ao, nelec)
    e_fci = cas.kernel()[0]
    return e_fci



def h2o_atoms(r, angle_deg=104.5):
    half = np.radians(angle_deg / 2.0)
    return (f"O 0.0 0.0 0.0; " 
            f"H 0.0 {r * np.sin(half)} {r * np.cos(half)}; "
            f"H 0.0 {-r * np.sin(half)} {r * np.cos(half)}")


def run_one_r(r, basis):
    mol = gto.M(atom=h2o_atoms(r), basis=basis, verbose=0)
    myrhf = scf.RHF(mol).run()
    n_ao = mol.nao_nr()
    nelec = mol.nelectron

    e_hf = myrhf.e_tot
    e_fci = run_fci_plain(myrhf, n_ao, nelec)

    robmp = OBMP2(myrhf)
    robmp.second_order = True
    robmp.kernel()
    nocc = robmp.nocc

    act_occ = list(range(nocc))
    act_vir = list(range(nocc, n_ao))
    robact = build_obdf_in_no(myrhf, robmp, act_occ, act_vir)
    e_no, _ = run_fci_obdf(robact, n_ao, 2 * len(act_occ))

    n_occ_no, _ = natural_orbitals(robmp)
    return dict(r=r, n_ao=n_ao, nelec=nelec, e_hf=e_hf,
                e_fci=e_fci, e_no=e_no, occ=n_occ_no)


# ==================== MAIN ====================

if __name__ == '__main__':
    MOLECULE = 'H2O'
    BASIS = '6-31g'
    R_MIN, R_MAX, R_STEP = 0.7, 2.0, 0.1  
    OUT_DIR = 'H2O_NO'
    os.makedirs(OUT_DIR, exist_ok=True)

    r_grid = np.round(np.arange(R_MIN, R_MAX + R_STEP / 2, R_STEP), 4)
    out_main = os.path.join(OUT_DIR, f'{MOLECULE}_{BASIS}_NO.txt')
    out_occ = os.path.join(OUT_DIR, f'{MOLECULE}_{BASIS}_NO_occupations.txt')

    header = (f"# {MOLECULE}, basis {BASIS}\n"
              f"# r(Ang)   E_HF(au)            E_FCI(au)           E_NO-FCI(au)"
              f"        dE(NO-FCI)[mHa]    status\n")
    with open(out_main, 'w') as f_main, open(out_occ, 'w') as f_occ:
        f_main.write(header)
        f_occ.write(f"# {MOLECULE}, basis {BASIS}: NO occupations (sorted)\n")

        for r in r_grid:
            print(f'\n===== r = {r:.2f} =====')
            try:
                res = run_one_r(r, BASIS)
                if r == r_grid[0]:
                    print(f"n_AO = {res['n_ao']}, nelec = {res['nelec']}")
                de = res['e_no'] - res['e_fci']
                print(f"E_HF   = {res['e_hf']:.10f}")
                print(f"E_FCI  = {res['e_fci']:.10f}")
                print(f"E_NO   = {res['e_no']:.10f}")
                print(f"dE     = {de * 1000:.6f} mHa")
                f_main.write(f"{r:>7.2f}  {res['e_hf']:>18.10f}  {res['e_fci']:>18.10f}"
                             f"  {res['e_no']:>18.10f}  {de * 1000:>18.6f}  ok\n")
                f_occ.write(f"{r:>7.2f}  " + "  ".join(f"{x:.6f}" for x in res['occ']) + "\n")
            except Exception as ex:
                print(f"FAILED: {ex}")
                f_main.write(f"{r:>7.2f}  {'nan':>18}  {'nan':>18}  {'nan':>18}"
                             f"  {'nan':>18}  FAILED: {ex}\n")
            f_main.flush()
            f_occ.flush()

    print(f'\n Written: {out_main}')
    print(f'Written: {out_occ}')