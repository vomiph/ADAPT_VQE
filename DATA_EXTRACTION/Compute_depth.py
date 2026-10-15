"""
compute_depth.py
================
Tính circuit depth cho ADAPT-VQE output files.

Công thức ĐÚNG cho Pauli exponential exp(iθ·P):
  - Cần CNOT ladder trên tất cả qubit từ min_idx đến max_idx (span)
  - depth = 2*(span-1) + 1    [fan-in + Rz + fan-out]
  
  Lý do: dù qubit ở giữa là I, vẫn cần CNOT để truyền parity qua chúng
  (đây là yêu cầu của Jordan-Wigner string).
  Ví dụ: qubit 0=Y, 1=I, 2=Y => span=3, cần CNOT(0->1), CNOT(1->2), Rz, CNOT(1->2), CNOT(0->1)
  => 4 CNOT + 1 Rz = depth 5 = 2*(3-1)+1 ✓

Encoding Pauli strings (2 bits / qubit):
  00=I, 01=X, 10=Y, 11=Z
"""

import re
import argparse
import os

GATE_MAP = {"00": "I", "01": "X", "10": "Y", "11": "Z"}

def decode_pauli_tokens(tokens):
    """
    Giải mã list token -> dict {qubit_index: gate} (chỉ non-Identity).
    Token 4-bit = 2 qubits, token 2-bit = 1 qubit.
    """
    qubit_idx = 0
    qubits = {}
    for tok in tokens:
        if len(tok) == 4:
            for i in range(0, 4, 2):
                gate = GATE_MAP.get(tok[i:i+2], "I")
                if gate != "I":
                    qubits[qubit_idx] = gate
                qubit_idx += 1
        elif len(tok) == 2:
            gate = GATE_MAP.get(tok, "I")
            if gate != "I":
                qubits[qubit_idx] = gate
            qubit_idx += 1
    return qubits


def pauli_term_depth(tokens):
    """
    Tính depth của 1 Pauli exponential từ list token.
    
    depth = 2*(span-1) + 1
    trong đó span = max_qubit_index - min_qubit_index + 1
    
    Nếu chỉ có 1 non-I qubit: depth = 1 (chỉ 1 rotation gate, không CNOT)
    Nếu không có non-I qubit: depth = 0
    """
    qubits = decode_pauli_tokens(tokens)
    if not qubits:
        return 0, qubits
    indices = sorted(qubits.keys())
    if len(indices) == 1:
        return 1, qubits          # chỉ 1 qubit: 1 rotation, không CNOT
    span = indices[-1] - indices[0] + 1
    depth = 2 * (span - 1) + 1   # fan-in CNOT + Rz + fan-out CNOT
    return depth, qubits


def parse_operator_line(line):
    """
    Parse 1 dòng toán tử dạng:
      "   idx  coeff  (op_str) : pauli_tokens..."
    Trả về (op_idx, op_str, pauli_tokens) hoặc None nếu không match.
    """
    if ":" not in line:
        return None
    m = re.match(r"\s+(\d+)\s+([-\d.eE+]+)\s+(\(.*?\))\s*:\s*(.+)", line)
    if not m:
        return None
    op_idx    = int(m.group(1))
    op_str    = m.group(3).strip()
    pauli_str = m.group(4).strip()
    tokens    = pauli_str.split()
    return op_idx, op_str, tokens


def compute_op_depth(tokens):
    """
    Tính tổng depth của 1 operator (gồm nhiều Pauli terms).
    Mỗi Pauli term là 1 nhóm tokens liên tiếp trong 1 dòng.
    Trong file output của bạn, toàn bộ Pauli strings của 1 operator
    nằm trên 1 dòng, mỗi token cách nhau 1 space.
    
    => toàn bộ token_list là CÁC Pauli strings nối tiếp nhau.
    Ta cần tách chúng ra.
    
    Quy tắc tách: dựa vào độ dài token (4-bit = 1 cặp qubit, 2-bit = 1 qubit đơn).
    Số qubit mỗi Pauli term = cố định theo loại toán tử.
    
    Tuy nhiên, từ phân tích file: mỗi Pauli term là 1 "word group" phân tách bởi
    pattern lặp lại. Ta tính depth theo cách: mỗi token_group = 1 Pauli exponential.
    
    CÁCH ĐƠN GIẢN & ĐÚNG: 
    Trong format file của bạn, tất cả Pauli strings của 1 operator
    được ghi trên 1 dòng. Mỗi Pauli string dùng CÙNG số qubit.
    Số token mỗi Pauli string = tổng token / số Pauli terms.
    
    Nhưng ta không biết số Pauli terms trước. 
    
    CÁCH TỐT HƠN: đọc số lượng Pauli terms từ pattern đã biết:
    - 4 tokens/Pauli  (4x4-bit = 8 qubits) cho double kích thích orbital gần
    - 12 tokens/Pauli cho double kích thích orbital xa  
    - 2 tokens/Pauli  cho diagonal
    - 2 tokens/Pauli  (2-bit) cho single
    
    THỰC TẾ NHẤT: mỗi nhóm token tạo thành 1 Pauli string hoàn chỉnh
    khi tất cả qubit được cover. Ta xử lý toàn bộ token list như 1 Pauli string
    duy nhất để tính span, rồi nhân với số lần lặp pattern.
    """
    # Đếm tổng số token
    n_tokens = len(tokens)
    
    # Phát hiện loại: token 2-bit hay 4-bit
    has_2bit = any(len(t) == 2 for t in tokens)
    has_4bit = any(len(t) == 4 for t in tokens)
    
    # Xác định tokens_per_term dựa trên pattern
    # Pattern từ phân tích file:
    #   - "1010 1010"                      -> 2 tokens x 4-bit = 4 qubits, diagonal, 1 term? hay 2?
    #   - "1010 1001 1010 0110"            -> 4 tokens x 4-bit = 8 qubits
    #   - "1010 0101 1001 0110 1010 0101 0110 1001" -> 8 tokens
    #   - "0000 1111 1010 0101 ... "       -> 12 tokens
    #   - "00 11 00 11"                    -> 4 tokens x 2-bit = 4 qubits (single excitation)
    
    # Cách tiếp cận: tính depth từng Pauli term riêng lẻ
    # bằng cách chia tokens thành các nhóm đều nhau
    
    # Phát hiện tokens_per_term:
    # Các giá trị quan sát được: 2, 4, 8, 12 (cho 4-bit tokens)
    # và 4 (cho 2-bit tokens)
    
    if n_tokens == 0:
        return 0, 0
    
    # Tìm tokens_per_term: thử chia đều
    # Ưu tiên: 4, 8, 12, 2 (cho 4-bit); 4 (cho 2-bit)
    
    if has_2bit and not has_4bit:
        # Single excitation: "00 11 00 11" -> 4 terms, mỗi term = 1 qubit
        # Nhưng thực ra đây là 1 Pauli string trên 4 qubits
        tokens_per_term = n_tokens  # xem tất cả là 1 term
        # Thường gặp: n_tokens = 4 => 1 Pauli string 4 qubit
    elif has_4bit:
        # Các pattern 4-bit thường gặp
        if n_tokens in [2, 4, 8, 12]:
            tokens_per_term = n_tokens  # 1 Pauli string
        else:
            # Thử chia: 12 terms? 8 terms?
            for tpt in [12, 8, 4, 2]:
                if n_tokens % tpt == 0:
                    tokens_per_term = tpt
                    break
            else:
                tokens_per_term = n_tokens
    else:
        tokens_per_term = n_tokens
    
    # Tính depth cho từng Pauli term
    n_terms = n_tokens // tokens_per_term
    total_depth = 0
    for i in range(n_terms):
        term_tokens = tokens[i*tokens_per_term : (i+1)*tokens_per_term]
        d, _ = pauli_term_depth(term_tokens)
        total_depth += d
    
    return total_depth, n_terms


def parse_ansatz_block(block_lines, ansatz_start_idx):
    """Parse toán tử từ vị trí ansatz_start_idx trong block."""
    ops = []
    cum_depth = 0
    for line in block_lines[ansatz_start_idx:]:
        parsed = parse_operator_line(line)
        if not parsed:
            continue
        op_idx, op_str, tokens = parsed
        depth, n_terms = compute_op_depth(tokens)
        cum_depth += depth
        ops.append({
            "op_idx":   op_idx,
            "op_str":   op_str,
            "depth":    depth,
            "cum_depth": cum_depth,
            "n_terms":  n_terms,
        })
    return ops


def parse_blocks(filepath):
    with open(filepath, "r") as f:
        lines = f.readlines()

    caslist_idx = [i for i, l in enumerate(lines) if "Bondlength" in l]
    final_idx   = [i for i, l in enumerate(lines) if "Final ADAPT-VQE energy:" in l]

    if len(caslist_idx) != len(final_idx):
        print(f"  WARNING: số CASLIST ({len(caslist_idx)}) != số Final energy ({len(final_idx)})")

    n_blocks = min(len(caslist_idx), len(final_idx))
    print(f"Tìm thấy {n_blocks} block")

    results = []
    for b in range(n_blocks):
        start = caslist_idx[b]
        end   = final_idx[b]
        block = lines[start:end+2]

        # HF energy
        hf_energy = None
        for line in block:
            m = re.search(r"HF Energy \(CASCI\):\s*([-\d.]+)", line)
            if m:
                hf_energy = float(m.group(1))
                break

        # Final energy
        final_energy = None
        m = re.search(r"Final ADAPT-VQE energy:\s*([-\d.]+)", lines[end])
        if m:
            final_energy = float(m.group(1))

        # Converged?
        converged = any("Ansatz Growth Converged" in l for l in block)

        # Tìm ansatz cuối: ưu tiên "Final ansatz", fallback "New ansatz" cuối
        ansatz_idx = None
        for i, line in enumerate(block):
            if re.search(r"-+Final ansatz-+", line):
                ansatz_idx = i
        if ansatz_idx is None:
            for i, line in enumerate(block):
                if re.search(r"-+New ansatz-+", line):
                    ansatz_idx = i  # lấy cái cuối cùng

        if ansatz_idx is None:
            print(f"  Block {b+1}: SKIP - không tìm thấy ansatz")
            continue

        ops = parse_ansatz_block(block, ansatz_idx + 1)
        if not ops:
            print(f"  Block {b+1}: SKIP - không parse được ops")
            continue

        total_depth = ops[-1]["cum_depth"]
        n_ops = len(ops)
        status = "converged" if converged else "maxiter"

        results.append({
            "block":        b + 1,
            "hf_energy":    hf_energy,
            "final_energy": final_energy,
            "n_ops":        n_ops,
            "total_depth":  total_depth,
            "status":       status,
            "ops":          ops,
        })
        print(f"  Block {b+1:3d} | n_ops={n_ops:4d} | depth={total_depth:6d} | {status}")

    return results


def write_summary(results, out_path):
    with open(out_path, "w") as f:
        f.write("# block  hf_energy             final_energy          n_ops  total_depth  status\n")
        for r in results:
            f.write(
                f"{r['block']:5d}  {r['hf_energy']:20.10f}  {r['final_energy']:20.10f}"
                f"  {r['n_ops']:6d}  {r['total_depth']:11d}  {r['status']}\n"
            )
    print(f"Đã ghi: {out_path}")


def write_per_op(results, out_path):
    with open(out_path, "w") as f:
        f.write("# block  op_index  op_depth  cumulative_depth  n_pauli_terms\n")
        for r in results:
            for op in r["ops"]:
                f.write(
                    f"{r['block']:5d}  {op['op_idx']:5d}  {op['depth']:8d}"
                    f"  {op['cum_depth']:16d}  {op['n_terms']:5d}\n"
                )
    print(f"Đã ghi: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Tính circuit depth từ ADAPT-VQE output file."
    )
    parser.add_argument("input_file", help="File .txt output của ADAPT-VQE")
    parser.add_argument(
        "--out_summary", default=None,
        help="Tên file summary (default: <input>_depth_summary.txt)"
    )
    parser.add_argument(
        "--out_per_op", default=None,
        help="Tên file per-operator (default: <input>_depth_per_op.txt)"
    )
    args = parser.parse_args()

    base = os.path.splitext(args.input_file)[0]
    out_summary = args.out_summary or base + "_depth_summary.txt"
    out_per_op  = args.out_per_op  or base + "_depth_per_op.txt"

    print(f"Input : {args.input_file}")
    results = parse_blocks(args.input_file)

    if not results:
        print("Không có kết quả nào!")
        return

    write_summary(results, out_summary)
    write_per_op(results, out_per_op)

    n_conv = sum(1 for r in results if r["status"] == "converged")
    n_max  = sum(1 for r in results if r["status"] == "maxiter")
    print(f"\nTổng: {len(results)} block  (converged={n_conv}, maxiter={n_max})")
    print(f"Depth min={min(r['total_depth'] for r in results)}, "
          f"max={max(r['total_depth'] for r in results)}, "
          f"avg={sum(r['total_depth'] for r in results)/len(results):.1f}")

if __name__ == "__main__":
    main()