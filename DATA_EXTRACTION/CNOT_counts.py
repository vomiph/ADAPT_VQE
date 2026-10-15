import re
import sys

def parse_pauli_tokens(tokens):
    """
    Decode Pauli string từ tokens.
    Mỗi token 4 ký tự = 2 qubits (2 bit cho mỗi qubit)
    Mỗi token 2 ký tự = 1 qubit
    
    Encoding: 00=I, 01=X, 10=Y, 11=Z
    """
    GATE_MAP = {"00": "I", "01": "X", "10": "Y", "11": "Z"}
    qubit_idx = 0
    qubits = {}
    
    for tok in tokens:
        if len(tok) == 4:
            # 4-bit token: 2 qubits
            for i in range(0, 4, 2):
                gate = GATE_MAP.get(tok[i:i+2], "I")
                if gate != "I":
                    qubits[qubit_idx] = gate
                qubit_idx += 1
        elif len(tok) == 2:
            # 2-bit token: 1 qubit
            gate = GATE_MAP.get(tok, "I")
            if gate != "I":
                qubits[qubit_idx] = gate
            qubit_idx += 1
    
    return qubits

def calc_cnot(tokens):
    """
    Tính số CNOT gates cần để implement 1 Pauli exponential.
    
    Công thức: CNOT = 2 * (span - 1)
    trong đó span = max_qubit_index - min_qubit_index + 1
    
    Ý tưởng: Jordan-Wigner transformation cần CNOT ladder 
    nối từ qubit min đến qubit max để cảm ứng parity.
    """
    qubits = parse_pauli_tokens(tokens)
    
    if not qubits:
        # Không có qubit nào → Identity → 0 CNOT
        return 0
    
    indices = sorted(qubits.keys())
    
    if len(indices) == 1:
        # Chỉ 1 qubit → one-body → 0 CNOT (chỉ cần single-qubit gate)
        return 0
    
    # Multiple qubits → cần CNOT ladder
    span = indices[-1] - indices[0] + 1
    return 2 * (span - 1)

def is_one_body(tokens):
    """Kiểm tra nếu là one-body operator (tác dụng trên 1 qubit)"""
    qubits = parse_pauli_tokens(tokens)
    return len(qubits) <= 1

def is_two_body(tokens):
    """Kiểm tra nếu là two-body operator (tác dụng trên 2 qubits)"""
    qubits = parse_pauli_tokens(tokens)
    return len(qubits) == 2

def is_multi_body(tokens):
    """Kiểm tra nếu là multi-body operator (tác dụng trên 3+ qubits)"""
    qubits = parse_pauli_tokens(tokens)
    return len(qubits) >= 3

def extract_r_from_line(line):
    """
    Trích xuất bond length r từ các dòng có thể có:
    - "Bondlength: 2.5"
    - "r = 2.5"
    - "r=2.5"
    - "bond_length: 2.5"
    """
    patterns = [
        r"Bondlength:\s*([\d.]+)",
        r"bond[_\s]*length:\s*([\d.]+)",
        r"r\s*=\s*([\d.]+)",
    ]
    
    for pattern in patterns:
        m = re.search(pattern, line, re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None

def analyze_file(input_file):
    """
    Phân tích file VQE output.
    Tìm từng block (bắt đầu bằng CASLIST_a: hoặc Bondlength:)
    Lấy final ansatz, tính CNOT.
    """
    with open(input_file) as f:
        lines = f.readlines()
    
    results = []
    current_r = None
    in_block = False
    
    i = 0
    while i < len(lines):
        line = lines[i]
        
        # Tìm bắt đầu block (CASLIST_a: hoặc Bondlength:)
        if "CASLIST_a:" in line or "Bondlength:" in line:
            in_block = True
            # Trích r từ dòng này
            r = extract_r_from_line(line)
            if r is not None:
                current_r = r
        
        # Tìm Final ansatz (trong block)
        if in_block and "Final ansatz" in line:
            ansatz_start = i + 1
            
            # Tìm end marker (<S^2> hoặc Finished: hoặc CASLIST_a: của block tiếp theo)
            j = i + 1
            while j < len(lines):
                if "<S^2>" in lines[j] or "Finished:" in lines[j]:
                    break
                # Nếu gặp dòng mới bắt đầu block khác, dừng
                if ("CASLIST_a:" in lines[j] or "Bondlength:" in lines[j]) and j > i + 1:
                    break
                j += 1
            
            # Parse ansatz lines
            total_cnot = 0
            num_one_body = 0
            num_two_body = 0
            num_multi_body = 0
            all_operators = []
            
            for k in range(ansatz_start, j):
                line_op = lines[k].strip()
                
                # Skip header và empty lines
                if not line_op or "Coeff" in line_op or "#" in line_op or "Term" in line_op:
                    continue
                
                # Skip nếu là dòng bắt đầu block mới
                if "CASLIST_a:" in line_op or "Bondlength:" in line_op:
                    break
                
                # Parse: "idx coeff (term) : tokens"
                if ":" in line_op:
                    tokens_str = line_op.split(":")[-1].strip().split()
                    cnot = calc_cnot(tokens_str)
                    total_cnot += cnot
                    
                    all_operators.append({
                        'tokens': tokens_str,
                        'cnot': cnot,
                        'line': line_op
                    })
                    
                    if is_one_body(tokens_str):
                        num_one_body += 1
                    elif is_two_body(tokens_str):
                        num_two_body += 1
                    elif is_multi_body(tokens_str):
                        num_multi_body += 1
            
            if current_r is not None:
                results.append({
                    'r': current_r,
                    'total_cnot': total_cnot,
                    'num_1body': num_one_body,
                    'num_2body': num_two_body,
                    'num_multi': num_multi_body,
                    'num_ops': num_one_body + num_two_body + num_multi_body,
                    'operators': all_operators
                })
            
            in_block = False
            i = j
        
        i += 1
    
    return results

def print_results(results):
    """In kết quả"""
    print("=" * 90)
    print("CNOT GATE COUNT ANALYSIS")
    print("=" * 90)
    print()
    
    # Sort theo r
    results.sort(key=lambda x: x['r'])
    
    # Header
    print(f"{'r':>8} {'Total_CNOT':>12} {'1-body':>8} {'2-body':>8} {'Multi':>8} {'Ops':>6}")
    print("-" * 90)
    
    for res in results:
        print(f"{res['r']:>8.2f} {res['total_cnot']:>12d} "
              f"{res['num_1body']:>8d} {res['num_2body']:>8d} "
              f"{res['num_multi']:>8d} {res['num_ops']:>6d}")
    
    print()

def write_output(results, output_file):
    """Ghi kết quả ra file"""
    results.sort(key=lambda x: x['r'])
    
    with open(output_file, 'w') as f:
        f.write("# bondlength  total_cnot  num_1body  num_2body  num_multi\n")
        for res in results:
            f.write(f"{res['r']:>12.2f}  {res['total_cnot']:>10d}  "
                   f"{res['num_1body']:>9d}  {res['num_2body']:>9d}  "
                   f"{res['num_multi']:>9d}\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python calculate_cnot.py <input_file> [output_file]")
        print()
        print("Mô tả:")
        print("  Tính số CNOT gates trong final ansatz ở từng bondlength.")
        print()
        print("Input file format:")
        print("  - Mỗi block bắt đầu với 'CASLIST_a:' hoặc 'Bondlength: ...'")
        print("  - Hoặc bất cứ dòng nào có 'r = ...' hoặc 'bond_length: ...'")
        print("  - Final ansatz: dòng có 'Final ansatz' → ansatz blocks")
        print("  - End of block: dòng có '<S^2>' hoặc 'Finished:' hoặc block mới")
        print()
        print("Output format (5 cột):")
        print("  bondlength  total_cnot  num_1body  num_2body  num_multi")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "cnot_analysis.txt"
    
    print(f"Processing: {input_file}")
    results = analyze_file(input_file)
    
    if not results:
        print("⚠️  Không tìm được dữ liệu. Kiểm tra file input format.")
        sys.exit(1)
    
    print_results(results)
    write_output(results, output_file)
    print(f"✓ Results saved to: {output_file}")
