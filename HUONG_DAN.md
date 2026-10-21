# Sửa ADAPT-VQE để chọn toán tử theo H_kk

Các file trong thư mục:
- `hkk_selection.py`: tính g, N, H_kk và mô hình hai mức cho từng toán tử.
- `vqe_methods_hkk.py`: bản sao của `vqe_methods_proj1.py`. Chỉ hàm `adapt_vqe` được sửa, ở hai chỗ: bước chọn toán tử và giá trị khởi tạo θ.

## Thay đổi trong driver (`ADAPTVQE_Downfold_Proj1.py`)

```python
import vqe_methods_hkk as vqe_methods_proj1   # thay cho import cũ

# (1) Năng lượng orbital: dùng Fock của chính Hamiltonian active đang giải (H_OBDF),
#     tức là h1 cộng thế J/K của các orbital active bị chiếm.
nocc_a = num_elec_a
f_act = h1 + 2*np.einsum('pqjj->pq', h2[:, :, :nocc_a, :nocc_a]) \
           -   np.einsum('pjjq->pq', h2[:, :nocc_a, :nocc_a, :])
spin_energies = np.repeat(np.diag(f_act), 2)      # thứ tự 0a,0b,1a,1b,...
# (cách cũ: obmp2.mo_energy[active_space], là trị riêng của f̄ OBMP2 trên toàn hệ)

# (2) Chế độ 'fock' cần pool occ->vir:
pool = operator_pools.singlet_SD()                # chế độ 'grad' và 'exact' dùng được với singlet_GSD

[e, v, params, n_iter_final, t_grad, t_opt] = vqe_methods_proj1.adapt_vqe(
    fermi_ham, pool, reference_ket, adapt_conver, adapt_thresh,
    gtol, ftol, xtol, adapt_maxiter,
    spin_energies = spin_energies,
    select_mode   = 'exact',        # 'grad' | 'exact' | 'fock'
    hot_start     = True,
    diag_file     = 'rank_diag.txt')
```

## Thứ tự chạy đề xuất (cùng hệ, cùng pool)

1. `grad`: ADAPT gốc, làm mốc so sánh.
2. `exact`: H_kk tính chính xác trên statevector. Đây là giới hạn trên của mọi tiêu chí dựa trên H_kk. Nếu `exact` không tốt hơn `grad`, thì xấp xỉ `fock` cũng sẽ không tốt hơn.
3. `fock`: H_kk ≈ 2NΔε. Đây là phiên bản không tốn thêm phép đo, và là thứ có thể đưa vào bài báo.

Nên vẽ sai số so với FCI của chính Hamiltonian active, theo số toán tử (hoặc số CNOT). Không nên so bằng norm gradient. File `rank_diag.txt` ghi tương quan Spearman giữa từng tiêu chí và ΔE chính xác ở mỗi vòng lặp.
