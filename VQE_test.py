"""
Simple VQE with random UCCSD coefficients
Không dùng: uccsd_generator_nnz_outer_indicator, uccsd_singles_doubles_store
Ch? dùng: OpenFermion for JW mapping + SciPy for optimization
"""

import numpy as np
import openfermion
from scipy.optimize import minimize
from scipy.linalg import expm

class SimpleUCCSD:
    """
    VQE with simple UCCSD ansatz
    - T?o random single/double excitation operators
    - Áp d?ng lên reference state
    """
    
    def __init__(self, hamiltonian_fermion, n_qubits, n_electrons, seed=42):
        """
        Args:
            hamiltonian_fermion: FermionOperator (H_ferm)
            n_qubits: s? qubits
            n_electrons: s? electrons
            seed: random seed
        """
        self.ham_ferm = hamiltonian_fermion
        self.n_qubits = n_qubits
        self.n_electrons = n_electrons
        
        np.random.seed(seed)
        
        # JW transformation
        print("Applying Jordan-Wigner transformation...")
        self.ham_qubit = openfermion.jordan_wigner(hamiltonian_fermion)
        self.ham_sparse = openfermion.get_sparse_operator(self.ham_qubit)
        
        print(f"Hamiltonian shape: {self.ham_sparse.shape}")
        
        # T?o reference state (HF): |0...010101...?
        self.ref_state = self._create_hf_state()
        
        # T?o UCCSD operators (random)
        self.uccsd_ops = self._create_uccsd_operators()
        
    def _create_hf_state(self):
        """T?o Hartree-Fock state: t?t c? n_electrons qubit d?u = 1"""
        state = np.zeros(2**self.n_qubits, dtype=complex)
        
        # HF state: electron chi?m qubit 0, 1, 2, ..., n_electrons-1
        hf_idx = 0
        for i in range(self.n_electrons):
            hf_idx |= (1 << i)  # Set bit i
        
        state[hf_idx] = 1.0
        
        return state / np.linalg.norm(state)
    
    def _create_uccsd_operators(self, seed_offset=0):
        """
        T?o danh sách UCCSD operators (Pauli strings)
        Bao g?m:
        - Single excitations: i?a (i: occupied, a: virtual)
        - Double excitations: ij?ab
        
        Return: list of Pauli strings (as FermionOperator)
        """
        np.random.seed(42 + seed_offset)
        
        operators = []
        
        # Single excitations: i?a
        for i in range(self.n_electrons):  # occupied
            for a in range(self.n_electrons, self.n_qubits):  # virtual
                # Toán t?: a†_a a_i - a†_i a_a (hermitian)
                op = (openfermion.FermionOperator(f"{a}^ {i}") - 
                      openfermion.FermionOperator(f"{i}^ {a}"))
                operators.append(op)
        
        # Double excitations: ij?ab
        for i in range(self.n_electrons):
            for j in range(i+1, self.n_electrons):
                for a in range(self.n_electrons, self.n_qubits):
                    for b in range(a+1, self.n_qubits):
                        # Toán t?: a†_a a†_b a_j a_i + (h.c.)
                        op = (openfermion.FermionOperator(f"{a}^ {b}^ {j} {i}") - 
                              openfermion.FermionOperator(f"{i}^ {j}^ {b} {a}"))
                        operators.append(op)
        
        print(f"Created {len(operators)} UCCSD operators")
        
        # Chuy?n sang Pauli strings (JW mapping)
        pauli_ops = []
        for op in operators:
            pauli_op = openfermion.jordan_wigner(op)
            pauli_ops.append(pauli_op)
        
        return pauli_ops
    
    def apply_ansatz(self, params):
        """
        Áp d?ng ansatz: exp(-i * sum_a params_a * T_a) |?_HF?
        
        Args:
            params: array of coefficients
            
        Return: state vector sau apply ansatz
        """
        state = self.ref_state.copy()
        
        for param, uccsd_op in zip(params, self.uccsd_ops):
            # Convert Pauli operator ? sparse matrix
            op_mat = openfermion.get_sparse_operator(uccsd_op)
            
            # Exponential: exp(-i * param * op_mat)
            # X?p x?: I - i*param*op_mat (linear order)
            # Ho?c dùng scipy.linalg.expm cho chính xác
            exp_op = expm(-1j * param * op_mat.toarray())
            exp_op = openfermion.get_sparse_operator(exp_op)
            
            state = exp_op @ state
            state = state / np.linalg.norm(state)  # Normalize
        
        return state
    
    def energy(self, params):
        """Tính nang lu?ng ??|H|??"""
        state = self.apply_ansatz(params)
        e = np.real(state.conj() @ self.ham_sparse @ state)
        return e
    
    def run_vqe(self, max_iter=100, method='BFGS'):
        """Ch?y VQE optimization"""
        # Initial params: random nh?
        n_params = len(self.uccsd_ops)
        x0 = np.random.randn(n_params) * 0.01
        
        print(f"\nRunning VQE with {n_params} parameters...")
        print(f"Initial energy: {self.energy(x0):.8f}")
        
        result = minimize(self.energy, x0, method=method, 
                         options={'maxiter': max_iter, 'disp': True})
        
        print(f"\nFinal energy: {result.fun:.8f}")
        print(f"Converged: {result.success}")
        print(f"Iterations: {result.nit}")
        
        return result

def main():
    print("="*80)
    print("SIMPLE VQE WITH RANDOM UCCSD")
    print("="*80)
    
    # Example: H2 molecule
    # Hamiltonian (s?n có t? PySCF ho?c t? t?o)
    from openfermion.chem import MolecularData
    
    # T?o H2 molecule (có s?n)
    geometry = [('H', (0., 0., 0.)), ('H', (0., 0., 0.74))]
    
    try:
        # Th? load t? PySCF
        from pyscf import gto, scf, ao2mo
        
        mol = gto.M(atom=geometry, basis='sto-3g', verbose=0)
        myhf = scf.RHF(mol)
        myhf.kernel()
        
        # Chuy?n sang FermionOperator
        from openfermion.chem import molecular_hamiltonian
        ham_ferm, _ = molecular_hamiltonian(mol)
        
    except:
        # N?u không có PySCF, t?o Hamiltonian don gi?n
        print("Creating simple test Hamiltonian...")
        ham_ferm = (
            openfermion.FermionOperator('0^ 0', -1.0) +
            openfermion.FermionOperator('1^ 1', -1.0) +
            openfermion.FermionOperator('0^ 1^ 1 0', 0.5)
        )
    
    # T?o VQE solver
    vqe = SimpleUCCSD(ham_ferm, n_qubits=4, n_electrons=2)
    
    # Ch?y optimization
    result = vqe.run_vqe(max_iter=50, method='BFGS')
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Final VQE energy: {result.fun:.12f}")
    print(f"Optimal parameters: {result.x}")

if __name__ == "__main__":
    main()