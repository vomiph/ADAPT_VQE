import scipy
import vqe_methods 
import operator_pools
import pyscf_helper 
import random

import pyscf
from pyscf import lib
from pyscf import gto, scf, mcscf, fci, ao2mo, lo, cc
from pyscf.cc import ccsd
from pyscf.tools import molden

import openfermion 
from openfermion import *
from tVQE import *
    
def test():
    r = 0.74
    geometry = [('H', (0,0,0)), ('H', (0,0,r))]

    charge = 0
    spin = 0
    basis = 'sto-3g'

    [n_orb, n_a, n_b, h, g, mol, E_nuc, E_scf, C, S] = pyscf_helper.init(geometry,charge,spin,basis,r)
    #[n_orb, n_a, n_b, h, g, mol, E_nuc, E_scf, C, S] = pyscf_helper.init_pyscf(geometry,charge,spin,basis,orbitals = 'boys')
    print(f"h.shape: {h.shape}")
    print(f"g.shape: {g.shape}")
    print(f"g[1]: {g[1]}, g[0]: {g[0]}")
    print(f"C: {C}")

    print(" n_orb: %4i" %n_orb)
    print(" n_a  : %4i" %n_a)
    print(" n_b  : %4i" %n_b)

    sq_ham = pyscf_helper.SQ_Hamiltonian()
    sq_ham.init(h, g, C, S)
    print(" HF Energy: %12.8f" %(E_nuc + sq_ham.energy_of_determinant(range(n_a),range(n_b))))

    fermi_ham  = sq_ham.export_FermionOperator()                # Trả về 1 "kho" chứa các toán tử sinh, hủy, số hạt,... với trọng số năng lượng tương ứng dưới dạng biểu diễn fermionic

    hamiltonian = openfermion.get_sparse_operator(fermi_ham)    # Biến ma trận fermi_ham dày đặc các số 0 thành 1 thư viện chỉ chứa các cặp tọa độ và năng lượng tương ứng của những hệ số khác 0

    s2 = vqe_methods.Make_S2(n_orb)     # Tính ma trận của toán sử S^2 và trả kết quả dưới dạng ma trận thưa tương tự như sparse_operator
    #build reference configuration
    occupied_list = []
    for i in range(n_a):
        occupied_list.append(i*2)
    for i in range(n_b):
        occupied_list.append(i*2+1)

    print(" Build reference state with %4i alpha and %4i beta electrons" %(n_a,n_b), occupied_list)

    reference_ket = scipy.sparse.csc_matrix(openfermion.jw_configuration_state(occupied_list, 2*n_orb)).transpose()
    # Dòng trên chuyển trạng thái spin-orbital xác định của hệ (chính là occupied list) sang dạng 1 vector trạng thái trong không gian qubit
    # vì thế nó có 1 hàng và 2^(2*n_orb) cột, nhưng chỉ có 1 vị trí có giá trị là 1 tương ứng với trạng thái trong không gian fermion, tất cả
    # slot còn lại bằng 0. Vì thế mới có bước chuyển vector hàng đó sang dạng ma trận thưa nhờ csc_matrix. 
    # Sau khi có được dang ma trận hàng thưa, ta chuyển vị ma trận đó thành vector cột (sử dụng transpose) để đúng với dạng biểu diễn của 1 ket trong khogn6 gian qubit 

    [e,v] = scipy.sparse.linalg.eigsh(hamiltonian.real,1,which='SA',v0=reference_ket.todense())         #Lưu ý bước này H chưa tính đóng góp từ hạt nhân
    print(f'e: {e}, v: {v}')
    # Trả về 1 cặp năng lượng e (dạng mảng) và trạng thái v (dạng ma trận) của trạng thái măng lượng thấp nhất (SA= Smallest Algebric)
    # v0 là hàm số khởi tạo vector ban đầu để thuật toán lặp tìm vector riêng hội tụ nhanh hơn, ở đây reference_ket là hàm sóng Hartree-Fock
    
    for ei in range(len(e)):
        S2 = v[:,ei].conj().T.dot(s2.dot(v[:,ei]))
        print(" State %4i: %12.8f au  <S2>: %12.8f" %(ei,e[ei]+E_nuc,S2))
    # Kẹp sandwich toán tử s^2 để tìm giá trị trung bình của s^2 trong trạng thái v[:,ei]
    
    fermi_ham += FermionOperator((),E_nuc)  # Cộng thêm năng lượng của hạt nhân vào H, dấu () biểu diễn toán tử đơn vị và E_nuc là 1 số thực
    pyscf.tools.molden.from_mo(mol, "full.molden", sq_ham.C)    # Xuất thông tin của hệ ra file full.molden, biến mol để lấy thông tin chỉ số, biến C để lấy thông tin về hình dạng, vùng cần vẽ

    pool = operator_pools.singlet_GSD()
    pool.init(n_orb, n_a, n_b, n_orb-n_a, n_orb-n_b)

    [e,v,params] = vqe_methods.adapt_vqe(fermi_ham, pool, reference_ket, adapt_conver= 'norm', adapt_thresh = 1e-5, 
                                        theta_thresh=1e-5, adapt_maxiter = 200,
                                        psi4_filename   = "psi4_%12.12f"%random.random())

    print(" Final ADAPT-VQE energy: %12.15f" %e)
    print(" <S^2> of final state  : %12.8f" %(v.conj().T.dot(s2.dot(v))[0,0].real))

    with open("H2_energy.txt","a") as f:
        f.write("%12.2f  %12.15f\n"%(r,e))

if __name__== "__main__":
    test()