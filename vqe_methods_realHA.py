"""
Complete HA-ADAPT-VQE Implementation - All-in-One File
Includes:
  - Energy gradient computation for each pool operator
  - Total norm and max gradient printing after each iteration
  - Optimized energy logging
  - Complete implementation with no external imports needed beyond standard libs
"""

import json
import os
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg
from scipy.optimize import minimize
import openfermion
from openfermion import FermionOperator


# ========================================================================
# HELPER FUNCTIONS
# ========================================================================

def to_save(file_path: str, method: str, point, data_type: str, data):
    """Append (method, point, data_type) -> data into JSON log file."""
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                target = json.load(f)
            except json.JSONDecodeError:
                target = {}
    else:
        target = {}

    if method not in target:
        target[method] = {}
    point_key = f"point_{point}"
    if point_key not in target[method]:
        target[method][point_key] = {}
    target[method][point_key][data_type] = data

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(target, f, ensure_ascii=False, indent=4)


# ========================================================================
# MEASUREMENT COUNTER
# ========================================================================

class MeasureCounter:
    """Track expectation value evaluations."""
    def __init__(self):
        self.count = 0

    def increase(self, n: int = 1):
        self.count += n

    def reset(self):
        self.count = 0


# ========================================================================
# TRIAL MODEL
# ========================================================================

class _HATrialModel:
    """Minimal stand-in for tVQE's tUCCSD trial_model."""
    def __init__(self, study, ansatz_ops):
        self.study = study
        self.ansatz_ops = list(ansatz_ops)
        self.curr_energy = None
        self.curr_grad = None
        self._cache_x = None

    def _ensure(self, parameters):
        x = np.asarray(parameters, dtype=np.float64)
        if self._cache_x is not None and x.shape == self._cache_x.shape and np.array_equal(x, self._cache_x):
            return
        e, g = self.study._energy_and_grad(self.study.ref_ket, self.ansatz_ops, x, self.study.H_sparse)
        self.study.counter.increase(2 * len(x) * self.study.H_terms_count)
        self._cache_x = x.copy()
        self.curr_energy = e
        self.curr_grad = g

    def energy(self, parameters):
        self._ensure(parameters)
        return self.curr_energy

    def gradient(self, parameters):
        self._ensure(parameters)
        return self.curr_grad


# ========================================================================
# MAIN HA-ADAPT-VQE CLASS
# ========================================================================

class HA_OpenFermion_Study:
    """
    Complete Pure SciPy/OpenFermion implementation of Hamiltonian-Aware ADAPT-VQE.
    With comprehensive energy gradient computation and detailed logging.
    """

    def __init__(self, fermi_ham: FermionOperator, n_orbitals: int,
                 reference_ket: sp.csc_matrix, pool,
                 max_iter: int = 50, tol: float = 1e-4, gtol: float = 1e-5,
                 prune_tol: float = 5e-4,
                 fci_energy: float = None, hf_energy: float = None,
                 filter_pool_by_ham: bool = True):
        self.fermi_ham = fermi_ham
        self.n_qubits = 2 * n_orbitals
        self.ref_ket = reference_ket
        self.max_size = max_iter
        self.tol = tol
        self.gtol = gtol
        self.prune_tol = prune_tol
        self.fci_energy = fci_energy
        self.hf_energy = hf_energy

        # Sparse matrix c?a full Hamiltonian
        self.H_sparse = openfermion.get_sparse_operator(self.fermi_ham, n_qubits=self.n_qubits).real
        self.H_terms_count = len(self.fermi_ham.terms)

        # Pool management
        self.pool = pool
        all_ops = pool.fermi_ops
        self.n_pool_ops = len(all_ops)

        # Pool filtering
        ham_terms = set(self.fermi_ham.terms.keys())
        if filter_pool_by_ham:
            active = [i for i, op in enumerate(all_ops) if any(t in ham_terms for t in op.terms.keys())]
            if active:
                print(f" Pool filter: kept {len(active)}/{len(all_ops)} operators")
            else:
                print(" WARNING: Pool filter removed every operator. Using full pool.")
                active = list(range(len(all_ops)))
        else:
            active = list(range(len(all_ops)))
        self.active_indices = active

        # Per-operator bookkeeping
        self.pool_sparse = {i: openfermion.get_sparse_operator(all_ops[i], n_qubits=self.n_qubits)
                             for i in self.active_indices}
        self.pool_cores = {i: self._fop_to_core(all_ops[i]) for i in self.active_indices}
        self.cores_weight = self._get_cores_weight(all_ops)
        self.sub_hams_sparse, self.sub_hams_sizes = self._build_sub_hams(all_ops)

        # Measurement counter and ansatz state
        self.counter = MeasureCounter()
        self.ansatz_ops = []
        self.parameters = np.array([], dtype=np.float64)
        if self.hf_energy is not None:
            self.energys = [self.hf_energy]
            self.errors = [abs(self.hf_energy - self.fci_energy) if self.fci_energy is not None else np.nan]
            self.mcounts = [np.nan]
            self.size_his = [0]
        else:
            self.energys = []
            self.errors = []
            self.mcounts = []
            self.size_his = []

        # Gradient tracking
        self.gradient_norms = []
        self.max_gradients = []
        self.iteration_energies = []  # Track optimized energy after each iteration

        self.total_gradcal_time = 0.0
        self.total_optimize_time = 0.0

    # ------------------------------------------------------------------
    # POOL / HAMILTONIAN BOOKKEEPING
    # ------------------------------------------------------------------

    def _fop_to_core(self, fop: FermionOperator):
        """Extract orbital indices involved in an operator."""
        term = next(iter(fop.terms.keys()))
        return tuple(op[0] for op in term)

    def _get_cores_weight(self, all_ops):
        """Extract coupling coefficients from molecular Hamiltonian."""
        weights = {}
        for i in self.active_indices:
            term = next(iter(all_ops[i].terms.keys()))
            weights[self.pool_cores[i]] = abs(self.fermi_ham.terms.get(term, 0.0))
        return weights

    def _build_sub_hams(self, all_ops):
        """Decompose full Hamiltonian into core-specific sub-Hamiltonians."""
        sub_hams = {}
        sub_hams_sizes = {}
        for i in self.active_indices:
            core_set = set(self.pool_cores[i])
            sub_h = FermionOperator()
            for term, coeff in self.fermi_ham.terms.items():
                term_orbitals = {op[0] for op in term}
                if core_set & term_orbitals:
                    sub_h += FermionOperator(term, coeff)
            sub_hams[i] = openfermion.get_sparse_operator(sub_h, n_qubits=self.n_qubits).real
            sub_hams_sizes[i] = len(sub_h.terms)
        return sub_hams, sub_hams_sizes

    # ------------------------------------------------------------------
    # STATE PREPARATION
    # ------------------------------------------------------------------

    def _apply_ansatz(self, ket, ansatz_ops, parameters):
        """Evolve the state vector through the sequence of unitary excitations."""
        curr_state = ket.copy()
        for idx, theta in zip(ansatz_ops, parameters):
            A = self.pool_sparse[idx]
            curr_state = sp.linalg.expm_multiply(theta * A, curr_state)
        return curr_state

    # ------------------------------------------------------------------
    # ENERGY + GRADIENT COMPUTATION
    # ------------------------------------------------------------------

    def _energy_and_grad(self, start_ket, ansatz_ops, parameters, H_sparse):
        """Exact analytic energy and gradient using adjoint-mode differentiation."""
        states = [start_ket]
        cur = start_ket
        for idx, theta in zip(ansatz_ops, parameters):
            cur = sp.linalg.expm_multiply(theta * self.pool_sparse[idx], cur)
            states.append(cur)
        psi_n = states[-1]

        energy = (psi_n.conj().T.dot(H_sparse.dot(psi_n)))[0, 0].real

        lam = H_sparse.dot(psi_n)
        n = len(parameters)
        grads = np.zeros(n, dtype=np.float64)
        for k in range(n - 1, -1, -1):
            idx = ansatz_ops[k]
            A = self.pool_sparse[idx]
            phi_k = states[k + 1]
            grads[k] = 2.0 * (lam.conj().T.dot(A.dot(phi_k)))[0, 0].real
            lam = sp.linalg.expm_multiply(-parameters[k] * A, lam)

        return energy, grads

    def _compute_pool_gradients(self, current_state):
       
        gradients = {}
        H_psi = self.H_sparse.dot(current_state)
        
        for idx in self.active_indices:
            A = self.pool_sparse[idx]
            # <?| A_i H |?>
            A_H_psi = A.dot(H_psi)
            term1 = current_state.conj().T.dot(A_H_psi)[0, 0].real
            
            # <?| H A_i |?>
            H_A_psi = self.H_sparse.dot(A.dot(current_state))
            term2 = current_state.conj().T.dot(H_A_psi)[0, 0].real
            
            # Gradient = 2 * Re[<[A_i, H]>]
            gradients[idx] = 2.0 * (term1 - term2)
        
        return gradients

    def _get_cores_init_param(self, current_state):
        """Estimate optimal theta for each pool operator."""
        init_params = {}
        for idx in self.active_indices:
            H_sub = self.sub_hams_sparse[idx]
            sub_size = self.sub_hams_sizes[idx]

            def _sub_cost(theta_arr, idx=idx, H_sub=H_sub, sub_size=sub_size):
                self.counter.increase(2 * sub_size)
                return self._energy_and_grad(current_state, [idx], theta_arr, H_sub)

            res = minimize(_sub_cost, x0=np.array([0.0]), jac=True, method='BFGS')
            init_params[idx] = res.x[0]
        return init_params

    def _consider_weight(self, init_params):
        """Calculate Hamiltonian-Aware priority scores."""
        scores = {}
        for idx, theta in init_params.items():
            w = self.cores_weight.get(self.pool_cores[idx], 0.0)
            scores[idx] = 0.5 * abs(np.sin(2.0 * theta) * w)
        return scores

    # ------------------------------------------------------------------
    # LOGGING & OUTPUT
    # ------------------------------------------------------------------

    def _op_string(self, idx):
        """Human-readable term string for pool operator idx."""
        try:
            return self.pool.get_string_for_term(idx)
        except:
            pass
        return str(self.pool.fermi_ops[idx]).replace('\n', ' ').strip()

    def _print_pool_table(self, init_params, scores, max_rows=None):
        """Print candidate pool operators this iteration."""
        print(f" {'#':>4s} {'theta0':>12s} {'HA_score':>12s}  Term")
        n_printed = 0
        for idx in self.active_indices:
            t, s = init_params[idx], scores[idx]
            if abs(t) < 1e-8 and abs(s) < 1e-8:
                continue
            if max_rows is not None and n_printed >= max_rows:
                print("   ... (more operators not shown)")
                break
            print(f" {idx:4d} {t: 12.8f} {s: 12.8f}  {self._op_string(idx)}")
            n_printed += 1
        if n_printed == 0:
            print("   (no operator has detectable theta/score)")

    def _print_ansatz_table(self):
        """Print current ansatz."""
        print(" -----------New ansatz----------- ")
        print(" %4s %12s %18s" % ("#", "Coeff", "Term"))
        for si in range(len(self.ansatz_ops)):
            opstring = self._op_string(self.ansatz_ops[si])
            print(" %4i %12.8f %s" % (si, self.parameters[si], opstring))

    def _print_gradient_summary(self, gradients):
        """Print energy gradient summary."""
        if not gradients:
            return None, None
        
        grad_vals = np.array(list(gradients.values()))
        curr_norm = np.linalg.norm(grad_vals)
        max_grad = np.max(np.abs(grad_vals))
        
        print(f" Norm of <[H,A]> = {curr_norm:.8f}")
        print(f" Max  of <[H,A]> = {max_grad:.8f}")
        
        return curr_norm, max_grad

    # ------------------------------------------------------------------
    # GLOBAL OPTIMIZATION
    # ------------------------------------------------------------------

    def _global_optimize(self, ansatz_ops, parameters, verbose: bool = False):
        """Re-optimize every parameter of the current ansatz."""
        trial_model = _HATrialModel(self, ansatz_ops)

        iter_count = [0]

        def _callback(xk):
            if verbose:
                g = trial_model.curr_grad
                gnorm = float(np.linalg.norm(g)) if g is not None else float('nan')
                gmax = float(np.max(np.abs(g))) if g is not None and len(g) else float('nan')
                print(f" Iter: {iter_count[0]:3d} Energy = {trial_model.curr_energy:20.10f} "
                      f"Grad Norm {gnorm:10.2e} Grad Max {gmax:10.2e}")
            iter_count[0] += 1

        t0 = time.time()
        opt_result = minimize(fun=trial_model.energy, x0=parameters, jac=trial_model.gradient,
                               method='BFGS', callback=_callback if verbose else None,
                               options={'gtol': self.gtol})
        elapsed_global_opt = time.time() - t0
        self.total_optimize_time += elapsed_global_opt

        if verbose:
            print(f" Global Optimization time: {elapsed_global_opt:.2f}s")
            print(f" Number of iterations: {opt_result.nit}")
            print(f" Function evaluations: {opt_result.nfev}")
            print(f" Success: {opt_result.success}")

        return opt_result.fun, opt_result.x, trial_model, elapsed_global_opt

    def _prune_check(self, verbose: bool = True):
        """Prune small-parameter operators."""
        if len(self.parameters) == 0:
            return
        abs_p = np.abs(self.parameters)
        mask_less = abs_p < self.prune_tol
        indices_not_less = [j for j, v in enumerate(mask_less) if not v]
        if not indices_not_less:
            return
        last_index = max(indices_not_less)

        del_candidates = [i for i in range(last_index) if abs_p[i] < self.prune_tol]
        if not del_candidates:
            return

        keep_indices = [i for i in range(len(self.parameters)) if i not in del_candidates]
        if not keep_indices:
            return

        self.ansatz_ops = [self.ansatz_ops[i] for i in keep_indices]
        new_p = self.parameters[keep_indices]

        if verbose:
            print(f" Pruning: removing {len(del_candidates)} operator(s) with |coeff| < {self.prune_tol:.1e}")

        energy, self.parameters, trial_model, _ = self._global_optimize(self.ansatz_ops, new_p, verbose=verbose)
        self.energys[-1] = energy
        self.mcounts[-1] = self.counter.count
        self.size_his[-1] = len(self.ansatz_ops)

        if verbose:
            print(" Finished (post-pruning): %20.12f" % trial_model.curr_energy)
            self._print_ansatz_table()

    # ------------------------------------------------------------------
    # MAIN RUN LOOP
    # ------------------------------------------------------------------

    def run(self, verbose: bool = True, max_pool_print: int = None):
        """Main adaptive loop for HA-ADAPT-VQE with comprehensive logging."""
        if verbose:
            print(" Start HA-ADAPT-VQE algorithm (Hamiltonian-Aware)")
            print(f" Number of operators in pool: {self.n_pool_ops}")
            if self.hf_energy is not None:
                print(f" Reference Energy: {self.hf_energy:.8f}")
            print(" Now start to grow the ansatz")

        it = 0
        while len(self.ansatz_ops) < self.max_size:
            if verbose:
                print("\n\n\n")
                print(" --------------------------------------------------------------------------")
                print(f"                         HA-ADAPT-VQE iteration: {it:3d}")
                print(" --------------------------------------------------------------------------")
                print(" Check each pool operator via Hamiltonian-Aware sub-VQE:")

            current_state = self._apply_ansatz(self.ref_ket, self.ansatz_ops, self.parameters)

            t0 = time.time()
            
            # COMPUTE POOL GRADIENTS
            pool_gradients = self._compute_pool_gradients(current_state)
            
            init_params = self._get_cores_init_param(current_state)
            scores = self._consider_weight(init_params)
            t_grad = time.time() - t0
            self.total_gradcal_time += t_grad

            if verbose:
                print(f"CURRENT pool.n_ops: {self.n_pool_ops}")
                self._print_pool_table(init_params, scores, max_rows=max_pool_print)
                print(f"Gradient computation time: {t_grad:.2f}s")
                
                # PRINT GRADIENT INFORMATION
                norm, max_grad = self._print_gradient_summary(pool_gradients)
                if norm is not None and max_grad is not None:
                    self.gradient_norms.append(norm)
                    self.max_gradients.append(max_grad)

            # Stopping criterion
            theta_vals = np.array(list(init_params.values()))
            norm = np.linalg.norm(theta_vals)
            if verbose:
                print(f" Norm of theta (unweighted) = {norm:.8f}")
            if norm < self.tol:
                if verbose:
                    print(" Converged: norm(theta) below tol")
                break

            best_idx = max(scores, key=scores.get)
            if verbose:
                print(f" Selected op {best_idx:4d} via HA_score = {scores[best_idx]:.8e}")
                print(f" Add operator {best_idx}: {self._op_string(best_idx)}")

            self.ansatz_ops.append(best_idx)
            p0 = np.append(self.parameters, init_params[best_idx])

            energy, self.parameters, trial_model, elapsed_global_opt = self._global_optimize(
                self.ansatz_ops, p0, verbose=verbose)

            self.energys.append(energy)
            self.iteration_energies.append(energy)  # Track optimized energy
            self.mcounts.append(self.counter.count)
            self.size_his.append(len(self.ansatz_ops))
            self.errors.append(abs(energy - self.fci_energy) if self.fci_energy is not None else np.nan)

            if verbose:
                print(f"PARAMETERS: {list(self.parameters)}")
                print(" Finished: %20.12f" % trial_model.curr_energy)
                self._print_ansatz_table()
                if self.fci_energy is not None:
                    print(f" Error vs FCI: {self.errors[-1]:.3e}")
                print(f" Total measurement counts: {self.counter.count}")

            self._prune_check(verbose=verbose)
            it += 1

        if verbose:
            final_energy_str = "%20.12f" % self.energys[-1] if self.energys else "n/a"
            print("\n\n\n")
            print(" --------------------------------------------------------------------------")
            print(f" HA-ADAPT-VQE finished after {len(self.ansatz_ops)} operator(s)")
            print(f" Final energy: {final_energy_str}")
            print(f" Gradient computation time: {self.total_gradcal_time:.2f}s")
            print(f" Optimization time: {self.total_optimize_time:.2f}s")
            print(f" Total measurement counts: {self.counter.count}")
            print(" --------------------------------------------------------------------------")

        final_state = self._apply_ansatz(self.ref_ket, self.ansatz_ops, self.parameters)
        final_energy = self.energys[-1] if self.energys else None
        return final_energy, final_state

    def save_log(self, file_path: str, point, method: str = "ha_adapt"):
        """Persist run data into JSON log file."""
        def _clean(seq):
            out = []
            for v in seq:
                if v is None:
                    out.append(None)
                elif isinstance(v, float) and np.isnan(v):
                    out.append(None)
                elif isinstance(v, np.integer):
                    out.append(int(v))
                elif isinstance(v, np.floating):
                    out.append(float(v))
                else:
                    out.append(v)
            return out

        to_save(file_path, method, point, "energys", _clean(self.energys))
        to_save(file_path, method, point, "errors", _clean(self.errors))
        to_save(file_path, method, point, "mcounts", _clean(self.mcounts))
        to_save(file_path, method, point, "size_his", _clean(self.size_his))
        to_save(file_path, method, point, "gradient_norms", _clean(self.gradient_norms))
        to_save(file_path, method, point, "max_gradients", _clean(self.max_gradients))
        to_save(file_path, method, point, "iteration_energies", _clean(self.iteration_energies))

        print(f" Log written: {file_path}")
        print(f"  Method: {method}, Point: {point}")
        print(f"  Steps: {len(self.energys)}")
        print(f"  Gradient norms saved: {len(self.gradient_norms)}")


# ========================================================================
# USAGE EXAMPLE
# ========================================================================

if __name__ == "__main__":
    print("Complete HA-ADAPT-VQE Implementation Ready")
    print("\nUsage Example:")
    print("""
    from ha_adapt_vqe_complete import HA_OpenFermion_Study
    
    study = HA_OpenFermion_Study(
        fermi_ham=hamiltonian,
        n_orbitals=n_orb,
        reference_ket=hf_state,
        pool=pool,
        max_iter=50,
        tol=1e-4,
        fci_energy=fci_energy,
        hf_energy=hf_energy
    )
    
    final_energy, final_state = study.run(verbose=True)
    study.save_log("results.json", point=0)
    
    # Access gradient data
    print(f"Gradient norms: {study.gradient_norms}")
    print(f"Max gradients: {study.max_gradients}")
    print(f"Iteration energies: {study.iteration_energies}")
    """)