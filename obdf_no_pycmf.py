import os
import numpy as np
import json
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
        params.update(data.get("ORBITAL", {}))
        return params
    except json.JSONDecodeError:
        print(f"ERROR: Invalid input file. Please check file: {inputfile}.")
        return None
    except Exception as e:
        print(f"ERROR when reading inout file {inputfile}: {e}")
        return None
    
params = load_parameters(INPUTFILE)
def get_params(params):
    r_final = params['r_final']
    r_ini = params['r_ini']
    step = params['step']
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
    return r_final, r_ini, step, basis, molecule, openshell, n_orbital, spin, ini_pyscf_dm, orbital, gtol, ftol, xtol

r_final, r_ini, step, basis, molecule, openshell, n_orbital, spin, ini_pyscf_dm, orbital, gtol, ftol, xtol = get_params(params)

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
        raise RuntimeError(f'NOs mix occ/vir (leak={leak:.1e}); '
                           f'n_HONO={n[nocc-1]:.4f}, n_LUNO={n[nocc]:.4f}')
    U[nocc:, :nocc] = 0.0
    U[:nocc, nocc:] = 0.0
    k = np.argmax(np.abs(U), axis=0)                   
    U *= np.sign(U[k, np.arange(U.shape[1])])
    return n, U


def write_molden(mol, robmp, n, U, fname='obmp2_no.molden'):
    from pyscf.tools import molden
    molden.from_mo(mol, fname, robmp.mo_coeff @ U, occ=n)


def write_molden_mo(mol, robmp, fname='obmp2_mo.molden'):
    """Write the canonical OBMP2 orbitals (before the NO rotation) to a molden file.
    Occupations are 2 for occupied and 0 for virtual MOs; orbital energies are robmp.mo_energy."""
    from pyscf.tools import molden
    mo_coeff = robmp.mo_coeff
    nmo = mo_coeff.shape[1]
    occ = np.zeros(nmo)
    occ[:robmp.nocc] = 2.0
    ene = getattr(robmp, 'mo_energy', None)
    if ene is not None and len(ene) != nmo:
        ene = None
    molden.from_mo(mol, fname, mo_coeff, occ=occ, ene=ene)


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


def run_fci_obdf(robact, n_act_orb, n_act_elec):
    from pyscf import fci
    assert n_act_elec % 2 == 0, "Closed shell needs an even number of active electrons"
    nalpha = nbeta = n_act_elec // 2
    e_act, ci = fci.direct_spin1.FCI().kernel(
        robact.h1mo_act_eff,
        robact.h2mo_act,
        n_act_orb,
        (nalpha, nbeta),
    )
    e_total = e_act + robact.ene_inact
    return e_total, ci


if __name__ == '__main__':
    from pyscf import gto, scf
    from pycmf.OBMP import OBMP2

    # ---------------- settings specific to H2O ----------------
    HOH_ANGLE_DEG = 104.5   # fixed H-O-H angle; r below is the O-H bond length (Angstrom)
    N_CORE = 2              # frozen core NOs (same as n_core = [2,2] for H2O in Main_NO.py)

    if molecule.upper() != 'H2O':
        print(f"WARNING: geometry in this script is H2O but 'molecule' in {INPUTFILE} is '{molecule}'")

    # r scan taken from ADAPT_INPUT.json (same rule as Main_NO.py)
    num_points = int(round((r_final - r_ini) / step)) + 1
    r_list = np.linspace(r_ini, r_final, num_points)

    n_act_orb = n_orbital                       # number of active orbitals from the input file
    out_dir = f'{molecule}_NO'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{molecule}_NO_test_{n_act_orb}o.txt')

    mo_dir = f'{molecule}'                      # folder for the canonical (unrotated) MO molden files
    os.makedirs(mo_dir, exist_ok=True)

    half = np.radians(HOH_ANGLE_DEG / 2.0)

    for ir, r in enumerate(r_list):
        mol = gto.Mole()
        mol.atom = [
            ['O', (0.0, 0.0, 0.0)],
            ['H', (0.0,  r * np.sin(half), r * np.cos(half))],
            ['H', (0.0, -r * np.sin(half), r * np.cos(half))],
        ]
        mol.basis = basis
        mol.spin = spin
        mol.build()

        myrhf = scf.RHF(mol)
        myrhf.init_guess = ini_pyscf_dm
        myrhf.kernel()

        robmp = OBMP2(myrhf)
        robmp.second_order = True
        robmp.kernel()
        nocc = robmp.nocc
        print(f'r = {r:.2f} | nocc = {nocc} | nmo = {robmp.nmo}')

        # active space = NOs [N_CORE, N_CORE + n_orbital): occupied NOs after the core, then the first virtual NOs
        nocc_act = nocc - N_CORE
        act_occ = list(range(N_CORE, nocc))
        act_vir = list(range(nocc, N_CORE + n_act_orb))
        if nocc_act < 1 or len(act_vir) < 1 or N_CORE + n_act_orb > robmp.nmo:
            raise ValueError(f'n_orbital={n_act_orb} is not valid: nocc={nocc}, N_CORE={N_CORE}, nmo={robmp.nmo}')

        n, U = natural_orbitals(robmp)
        print('NO occupations:', np.round(n, 4))

        # canonical OBMP2 orbitals (before NO rotation) -> folder {molecule}
<<<<<<< HEAD
        mo_molden_path = os.path.join(mo_dir, f'{molecule}_MO_orbitals_r{r:.2f}.molden')
=======
        mo_molden_path = os.path.join(mo_dir, f'{molecule}_MO_orbitals_{basis}_r{r:.2f}.molden')
>>>>>>> 71de6bf (update)
        write_molden_mo(mol, robmp, fname=mo_molden_path)
        print(f'Written: {mo_molden_path}')

        # NO molden file goes in the same folder as the output .txt
<<<<<<< HEAD
        molden_path = os.path.join(out_dir, f'{molecule}_NO_orbitals_r{r:.2f}.molden')
=======
        molden_path = os.path.join(out_dir, f'{molecule}_NO_orbitals_{basis}_r{r:.2f}.molden')
>>>>>>> 71de6bf (update)
        write_molden(mol, robmp, n, U, fname=molden_path)
        print(f'Written: {molden_path}')

        print('act_occ =', act_occ, '| act_vir =', act_vir)
        robact = build_obdf_in_no(myrhf, robmp, act_occ, act_vir)

        n_act_elec = 2 * len(act_occ)
        e_fci, _ = run_fci_obdf(robact, n_act_orb, n_act_elec)
        print(f'E(OBDF-NO/FCI) = {e_fci:.12f}')

        mode = 'w' if ir == 0 else 'a'
        with open(out_path, mode) as f:
            f.write(f'{r:>4.2f} {e_fci:>18.12f}\n')
        print(f'Written: {out_path}')