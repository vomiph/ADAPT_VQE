"""
Simplified VQE with manual UCCSD operators - FIXED
Kh?c ph?c dimension mismatch issue
"""

import warnings
import numpy as np
import math
import random
import openfermion 
from openfermion import *
import pyscf
from pyscf import lib, gto, scf, mcscf, fci, ao2mo, lo, cc
from pyscf.cc import ccsd
from pyscf.tools import molden
from pyscf.fci import direct_uhf, direct_spin1
import scipy
import scipy.linalg
import scipy.sparse
import scipy.optimize
import os
import json
import time
import sys
import copy as cp


def create_uccsd_operators(n_qubits, n_electrons):
    
    operators = []
    
    n_occ = n_electrons // 2
    n_vir = n_qubits // 2 - n_occ
    
    print(f"Occupied orbitals: {n_occ}, Virtual orbitals: {n_vir}")
    

    for i in range(n_occ):
        for a in range(n_occ, n_occ + n_vir):
            # Alpha
            op_alpha = (openfermion.FermionOperator(f"{2*a}^ {2*i}") - 
                       openfermion.FermionOperator(f"{2*i}^ {2*a}"))
            operators.append(op_alpha)
            
            # Beta
            op_beta = (openfermion.FermionOperator(f"{2*a+1}^ {2*i+1}") - 
                      openfermion.FermionOperator(f"{2*i+1}^ {2*a+1}"))
            operators.append(op_beta)
    

    for i in range(n_occ):
        for j in range(i+1, n_occ):
            for a in range(n_occ, n_occ + n_vir):
                for b in range(a+1, n_occ + n_vir):
                    # Alpha-alpha
                    op_aa = (openfermion.FermionOperator(f"{2*a}^ {2*b}^ {2*j} {2*i}") - 
                            openfermion.FermionOperator(f"{2*i}^ {2*j}^ {2*b} {2*a}"))
                    operators.append(op_aa)
                    
                    # Beta-beta
                    op_bb = (openfermion.FermionOperator(f"{2*a+1}^ {2*b+1}^ {2*j+1} {2*i+1}") - 
                            openfermion.FermionOperator(f"{2*i+1}^ {2*j+1}^ {2*b+1} {2*a+1}"))
                    operators.append(op_bb)
    
    print(f"Created {len(operators)} UCCSD operators")
    return operators

def apply_uccsd_ansatz(params, uccsd_operators, reference_ket, hamiltonian, n_qubits):

    state = reference_ket.copy().astype(complex)
    dim = 2**n_qubits
    
    if state.shape[0] != dim:
        print(f"WARNING: state dim {state.shape[0]} != {dim}, fixing...")
        state = scipy.sparse.csc_matrix((state.data, state.indices, state.indptr), 
                                       shape=(dim, 1))
    
    # Simple first-order approximation
    for param, op in zip(params, uccsd_operators):
        if abs(param) < 1e-10:
            continue
        
        try:
            # Convert operator to qubit operator (Pauli)
            qubit_op = jordan_wigner(op)
            op_mat = get_sparse_operator(qubit_op, n_qubits=n_qubits)
            
            if op_mat.shape[0] != dim:
                print(f"WARNING: op_mat dim {op_mat.shape[0]} != {dim}")
                continue
            
            # Apply: (I - i*?*T) |??
            state = state - 1j * param * (op_mat @ state)
            
        except Exception as e:
            print(f"Error in operator application: {e}")
            continue
    
    # Normalize
    norm = np.linalg.norm(state.toarray())
    if norm > 1e-10:
        state = state / norm
    
    # Calculate energy: ??|H|??
    energy = np.real(state.transpose().conj().dot(hamiltonian @ state)[0,0])
    
    return energy

# ============================================================================
# MAIN VQE CODE
# ============================================================================

norb = 4
num_elec_a = num_elec_b = 2
min_options = {'gtol': 1e-5, 'disp': False}

num_points = int(round((3.0 - 0.4) / 0.05)) + 1
r_array = np.linspace(0.4, 3.0, num_points)

for r in r_array:
    print(f"\n{'='*80}")
    print(f"Processing r = {r:.2f}")
    print(f"{'='*80}")
    
    try:
        # Create molecule
        mol = gto.Mole()
        mol.basis = 'ccpvdz'
        mol.spin = 0
        mol.atom = [['H', (0.0, 0.0, i * r)] for i in range(4)]
        mol.build()
        
        n_act = [norb, norb]
        nelec = (num_elec_a, num_elec_b)
        n_qubits = 2 * n_act[0] 
        
    
        caslist_a = list(range(1, n_act[0] + 1))
        active_space = (np.array(caslist_a) - 1).tolist()
        myrhf = scf.RHF(mol).run()
        cas = mcscf.CASCI(myrhf, n_act[0], nelec)
        Cact = cas.sort_mo(active_space, base=0)
        
        # Get integrals
        h1a, ene_in_act = cas.get_h1cas(Cact)
        h2aa = ao2mo.restore(1, cas.get_h2cas(Cact), n_act[0])
        
        h = h1a
        v = h2aa
        
        # Build Hamiltonian
        def export_FermionOperator(shift=0):
            fermi_op = openfermion.FermionOperator()
            
            # One-body
            for p in range(n_act[0]):
                pa = 2*p + shift
                pb = 2*p + 1 + shift
                for q in range(n_act[0]):
                    qa = 2*q + shift
                    qb = 2*q + 1 + shift
                    fermi_op += openfermion.FermionOperator(((pa,1),(qa,0)), h[p,q])
                    fermi_op += openfermion.FermionOperator(((pb,1),(qb,0)), h[p,q])
            
            # Two-body
            for p in range(n_act[0]):
                pa = 2*p + shift
                pb = 2*p + 1 + shift
                for q in range(n_act[0]):
                    qa = 2*q + shift
                    qb = 2*q + 1 + shift
                    for r in range(n_act[0]):
                        ra = 2*r + shift
                        rb = 2*r + 1 + shift
                        for s in range(n_act[0]):
                            sa = 2*s + shift
                            sb = 2*s + 1 + shift
                            fermi_op += .5 * openfermion.FermionOperator(((pa,1),(qa,1),(sa,0),(ra,0)), v[p,r,q,s])
                            fermi_op += .5 * openfermion.FermionOperator(((pa,1),(qb,1),(sb,0),(ra,0)), v[p,r,q,s])
                            fermi_op += .5 * openfermion.FermionOperator(((pb,1),(qa,1),(sa,0),(rb,0)), v[p,r,q,s])
                            fermi_op += .5 * openfermion.FermionOperator(((pb,1),(qb,1),(sb,0),(rb,0)), v[p,r,q,s])
            
            return fermi_op
        
        H = openfermion.get_sparse_operator(export_FermionOperator(), n_qubits=n_qubits)
        
        # Reference state
        occupied_list = []
        for i in range(num_elec_a):
            occupied_list.append(i*2)
        for i in range(num_elec_b):
            occupied_list.append(i*2 + 1)
        
        reference_ket = scipy.sparse.csc_matrix(
            openfermion.jw_configuration_state(occupied_list, 2*norb)
        ).transpose()
        
        print(f"H shape: {H.shape}, ref_ket shape: {reference_ket.shape}")
        
        # UCCSD operators
        uccsd_ops = create_uccsd_operators(n_qubits, num_elec_a + num_elec_b)
        

        num_ops_to_use = min(len(uccsd_ops), 10)  
        uccsd_ops = uccsd_ops[:num_ops_to_use]
        
        num_parameters = len(uccsd_ops)
        
        # Random params
        np.random.seed(42)
        initial_params = np.random.normal(loc=0.0, scale=0.01, size=num_parameters)
        
        print(f"Using {num_parameters} UCCSD operators (out of {len(create_uccsd_operators(n_qubits, num_elec_a + num_elec_b))})")
        ref_energy = reference_ket.transpose().conj().dot(H @ reference_ket)[0,0].real
        print(f"Reference HF energy: {ref_energy:.8f}")
        
        # VQE optimization
        def energy_func(params):
            return apply_uccsd_ansatz(params, uccsd_ops, reference_ket, H, n_qubits)
        
        print("Starting optimization...")
        opt_result = scipy.optimize.minimize(
            energy_func, 
            initial_params,
            options=min_options, 
            method='BFGS'
        )
        
        vqe_energy = opt_result.fun
        total_energy = vqe_energy + ene_in_act
        
        print(f"VQE energy: {vqe_energy:.12f}")
        print(f"Frozen core: {ene_in_act:.12f}")
        print(f"Total energy: {total_energy:.12f}")
        
        # Write output
        with open(f'VQE_H4_SIMPLIFIED_{mol.basis}.txt', 'a') as f:
            f.write(f"{r:.2f}  {total_energy:.12f}\n")
    
    except Exception as e:
        print(f"Error processing r={r:.2f}: {e}")
        import traceback
        traceback.print_exc()

print("\nDone!")