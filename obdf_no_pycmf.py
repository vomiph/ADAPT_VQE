
import numpy as np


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
        raise RuntimeError(f'NOs tr?n occ/vir (leak={leak:.1e}); n_HONO={n[nocc-1]:.4f}, n_LUNO={n[nocc]:.4f}')
    U[nocc:, :nocc] = 0.0
    U[:nocc, nocc:] = 0.0
    k = np.argmax(np.abs(U), axis=0)                       # c? d?nh d?u
    U *= np.sign(U[k, np.arange(U.shape[1])])
    return n, U


def write_molden(mol, robmp, n, U, fname='obmp2_no.molden'):
    from pyscf.tools import molden
    molden.from_mo(mol, fname, robmp.mo_coeff @ U, occ=n)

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

    from pycmf.OBDF import OBMP2_downfold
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


if __name__ == '__main__':
    from pyscf import gto, scf, fci
    from pycmf.OBMP import OBMP2
    for r in np.arange(1.5, 3.0, 0.1):

        #mol = gto.M(atom='0 0 0 -0.0699; H 0 0.7575 0.5184; H 0 -0.7575 0.5184', basis='ccpvdz')
        r = 1.5
        mol = gto.M(atom=f'H 0 0 0; H 0 0 {r}; H 0 0 {2*r}; H 0 0 {3*r}; H 0 0 {4*r}; H 0 0 {5*r}', basis='ccpvdz')
        myrhf = scf.RHF(mol).run()
        robmp = OBMP2(myrhf); robmp.second_order = True; robmp.kernel()
        nocc = robmp.nocc
        print(nocc)

        n, U = natural_orbitals(robmp)
        print('NO occupations:', np.round(n, 4))
        write_molden(mol, robmp, n, U)   

        act_occ = [0, 1, 2]
        act_vir = [3, 4, 5]
        print(act_occ, act_vir)
        
        robact = build_obdf_in_no(myrhf, robmp, act_occ, act_vir)

        e_act, _ = fci.direct_spin1.FCI().kernel(
            robact.h1mo_act_eff, 
            robact.h2mo_act,
            len(act_occ) + len(act_vir), 
            (len(act_occ),) * 2
        )
        print('E(OBDF-NO/FCI) =', e_act + robact.ene_inact)
        
        n_orbital = len(act_occ) + len(act_vir)
        
        OUTPUTPATH = f"H6_NO/H6_NO_test_{n_orbital:.0f}o.txt"
        with open(OUTPUTPATH, "a") as f:
            f.write(f"{r:>4.2f} {e_act + robact.ene_inact:>10.16f}\n")