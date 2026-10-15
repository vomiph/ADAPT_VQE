"""
Extract Parameters from HA-ADAPT-VQE output by bondlength VALUE
Input: File txt với format:
  - Bondlength: X.XX
  - Nhiều iterations (mỗi iteration: PARAMETERS: [...])
  - Kết thúc bằng <S^2> of final state

Output:
  1. File 1: Tất cả giá trị parameters (trị tuyệt đối) nối liền nhau theo thứ tự iteration
  2. File 2: Max params (trị tuyệt đối) tại mỗi iteration
"""

import re
import sys
import os

def extract_parameters_for_bondlength(content, target_bondlength):
    """
    Extract parameters cho 1 bondlength cụ thể dựa vào giá trị (ví dụ: 2.6)
    """
    
    # Tìm tất cả "Bondlength:" dòng
    bondlength_pattern = r"Bondlength:\s+([\d.]+)"
    bondlength_matches = list(re.finditer(bondlength_pattern, content))
    
    print(f"Found {len(bondlength_matches)} bondlengths in file")
    
    # Tìm index của bondlength có giá trị khớp với target_bondlength
    target_idx = -1
    for i, match in enumerate(bondlength_matches):
        if float(match.group(1)) == float(target_bondlength):
            target_idx = i
            break
            
    if target_idx == -1:
        print(f"❌ Không tìm thấy Bondlength có giá trị {target_bondlength} trong file!")
        return None
    
    # Lấy thông tin bondlength tìm được
    target_match = bondlength_matches[target_idx]
    bondlength_value = target_match.group(1)
    start_pos = target_match.start()
    
    # Tìm end position
    if target_idx + 1 < len(bondlength_matches):
        end_pos = bondlength_matches[target_idx + 1].start()
    else:
        end_search = content.find("<S^2> of final state:", start_pos)
        end_pos = end_search if end_search != -1 else len(content)
    
    block = content[start_pos:end_pos]
    
    print(f"\nTarget Bondlength: r = {bondlength_value}")
    
    # Tìm tất cả "PARAMETERS:" dòng
    params_pattern = r"PARAMETERS:\s*\[(.*?)\]"
    params_matches = list(re.finditer(params_pattern, block))
    
    print(f"Found {len(params_matches)} iterations")
    
    # Extract parameters từ mỗi iteration
    all_iterations = []
    for iter_idx, match in enumerate(params_matches):
        params_str = match.group(1)
        
        # Parse giá trị từ "np.float64(...)"
        values_pattern = r"np\.float64\(([-\d.eE+]+)\)"
        values = re.findall(values_pattern, params_str)
        
        if values:
            params_float = [float(v) for v in values]
            params_abs = [abs(p) for p in params_float]
            all_iterations.append(params_abs)
            
            print(f"  Iteration {iter_idx + 1}: {len(params_abs)} parameters")
    
    return all_iterations

def write_all_parameters(all_iterations, output_file):
    """
    Ghi file 1: Tất cả parameters (trị tuyệt đối) nối liền nhau
    """
    with open(output_file, 'w') as f:
        for iter_idx, params in enumerate(all_iterations):
            for param in params:
                # Đổi .12e thành .12f để in ra số thập phân bình thường
                f.write(f"{param:.12f}\n")
    
    print(f"\n✓ Written to: {output_file}")
    print(f"  Format: Tam giác (iteration 1 → 1 param, iteration n → n params)")
    print(f"  Total iterations: {len(all_iterations)}")
    print(f"  Total parameters: {sum(len(p) for p in all_iterations)}")

def write_max_parameters(all_iterations, output_file):
    """
    Ghi file 2: Max parameter (trị tuyệt đối) tại mỗi iteration
    """
    with open(output_file, 'w') as f:
        for iter_idx, params in enumerate(all_iterations):
            if params:
                max_param = max(params)
                # Đổi .12e thành .12f để in ra số thập phân bình thường
                f.write(f"{max_param:.12f}\n")
    
    print(f"\n✓ Written to: {output_file}")
    print(f"  Format: 1 cột duy nhất")
    print(f"  Total lines: {len(all_iterations)}")
    
    # Statistics
    max_values = [max(p) for p in all_iterations if p]
    if max_values:
        print(f"  Max of max params: {max(max_values):.6f}")
        print(f"  Min of max params: {min(max_values):.6f}")
        mean_val = sum(max_values) / len(max_values)
        print(f"  Mean of max params: {mean_val:.6f}")

def main():
    if len(sys.argv) < 3:
        print("Usage: python param_extract.py <input_file> <target_bondlength> [output_file_base]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    target_bondlength_str = sys.argv[2]
    
    try:
        float(target_bondlength_str)
    except ValueError:
        print(f"❌ Invalid bondlength value: {target_bondlength_str}. Please enter a number like 2.6.")
        sys.exit(1)
    
    output_base = sys.argv[3] if len(sys.argv) > 3 else f"bondlength_{target_bondlength_str}"
    params_output = f"{output_base}_params.txt"
    max_params_output = f"{output_base}_max_params.txt"
    
    if not os.path.exists(input_file):
        print(f"❌ File not found: {input_file}")
        sys.exit(1)
    
    print(f"{'='*80}")
    print(f"EXTRACT PARAMETERS BY BONDLENGTH VALUE")
    print(f"{'='*80}")
    print(f"Input file: {input_file}")
    print(f"Target Bondlength: {target_bondlength_str}\n")
    
    with open(input_file, 'r') as f:
        content = f.read()
    
    all_iterations = extract_parameters_for_bondlength(content, target_bondlength_str)
    
    if all_iterations is None or len(all_iterations) == 0:
        print("❌ No parameters extracted or bondlength not found!")
        sys.exit(1)
    
    write_all_parameters(all_iterations, params_output)
    write_max_parameters(all_iterations, max_params_output)
    
    print(f"\n{'='*80}")
    print("Done!")

if __name__ == "__main__":
    main()