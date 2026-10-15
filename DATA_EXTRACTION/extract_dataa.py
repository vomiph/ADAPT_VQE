"""
Extract energy and norm data from ADAPT-VQE output files
Works with both H2 format (H2_ADAPTCUT_6o_04_30_result.txt) 
and BeH2 format (realHA_ADAPT_BeH2_HF_r225_norm1e-4_gtol-4_result.txt)

Mục tiêu: Lấy giá trị năng lượng và norm sau mỗi lần tối ưu hóa
"""

import re
import os

def extract_energy_and_norm(input_file, output_file, target_energy=None, precision=5):
    """
    Extract năng lượng (Finished) và norm (Norm of theta) từ file VQE output
    
    Args:
        input_file: Path to input file (Windows or Linux path)
        output_file: Path to output file
        target_energy: (optional) Filter for specific energy value
        precision: Độ chính xác so sánh energy
    """
    
    # ← FIX: Normalize path cho cả Windows và Linux
    input_file = os.path.normpath(input_file)
    output_file = os.path.normpath(output_file)
    
    print(f"Reading: {input_file}")
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()
    except OSError as e:
        print(f"❌ Error reading file: {e}")
        print(f"   Hãy kiểm tra:")
        print(f"   1. Đường dẫn tồn tại?")
        print(f"   2. File tồn tại?")
        print(f"   3. Bạn có quyền đọc?")
        return False
    
    # Tìm tất cả dòng "Finished:" và "Norm of"
    finished_pattern = r"Finished:\s+([-\d.]+)"
    norm_pattern = r"Norm of theta \(unweighted\)\s*=\s*([\d.]+)"
    
    finished_matches = list(re.finditer(finished_pattern, content))
    norm_matches = list(re.finditer(norm_pattern, content))
    
    print(f"✓ Found {len(finished_matches)} 'Finished:' lines")
    print(f"✓ Found {len(norm_matches)} 'Norm of theta' lines\n")
    
    # Ghép energy và norm lại
    data_pairs = []
    for i in range(min(len(finished_matches), len(norm_matches))):
        energy = float(finished_matches[i].group(1))
        norm = float(norm_matches[i].group(1))
        data_pairs.append((energy, norm))
    
    # Filter by target_energy nếu có
    if target_energy is not None:
        target_val = round(float(target_energy), precision)
        data_pairs = [(e, n) for e, n in data_pairs 
                      if round(e, precision) == target_val]
        print(f"Filtered to {len(data_pairs)} pairs matching energy {target_val}\n")
    
    # Ghi output
    try:
        with open(output_file, 'w', encoding='utf-8') as f_out:
            f_out.write("# Energy | Norm\n")
            for energy, norm in data_pairs:
                f_out.write(f"{energy:.12f} | {norm:.12f}\n")
        
        print(f"✓ Written to: {output_file}")
        print(f"  Total pairs: {len(data_pairs)}")
        
        if data_pairs:
            print(f"  First pair: Energy={data_pairs[0][0]:.12f}, Norm={data_pairs[0][1]:.12f}")
            print(f"  Last pair:  Energy={data_pairs[-1][0]:.12f}, Norm={data_pairs[-1][1]:.12f}")
        
        return True
    
    except OSError as e:
        print(f"❌ Error writing output file: {e}")
        return False


def extract_iteration_data(input_file, output_file, target_energy=None, precision=5):
    """
    Extract dữ liệu chi tiết từng iteration (Energy + Norm)
    Ghi ra 2 cột: Energy | Norm (theo thứ tự iteration)
    """
    
    input_file = os.path.normpath(input_file)
    output_file = os.path.normpath(output_file)
    
    print(f"Reading: {input_file}")
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except OSError as e:
        print(f"❌ Error: {e}")
        return False
    
    # Parse line by line để giữ thứ tự iteration
    energies = []
    norms = []
    
    for i, line in enumerate(lines):
        # Tìm Finished: (energy)
        if "Finished:" in line:
            match = re.search(r"Finished:\s+([-\d.]+)", line)
            if match:
                energies.append(float(match.group(1)))
        
        # Tìm Norm of theta
        if "Norm of theta (unweighted)" in line:
            match = re.search(r"Norm of theta \(unweighted\)\s*=\s*([\d.]+)", line)
            if match:
                norms.append(float(match.group(1)))
    
    print(f"✓ Found {len(energies)} energies")
    print(f"✓ Found {len(norms)} norms\n")
    
    # Ghép lại (take min để tránh mismatch)
    n_pairs = min(len(energies), len(norms))
    data_pairs = [(energies[i], norms[i]) for i in range(n_pairs)]
    
    # Filter
    if target_energy is not None:
        target_val = round(float(target_energy), precision)
        data_pairs = [(e, n) for e, n in data_pairs 
                      if round(e, precision) == target_val]
        print(f"Filtered to {len(data_pairs)} pairs matching energy {target_val}\n")
    
    # Output
    try:
        with open(output_file, 'w', encoding='utf-8') as f_out:
            for iter_num, (energy, norm) in enumerate(data_pairs):
                f_out.write(f"{energy:.12f}\t{norm:.12f}\n")
        
        print(f"✓ Written to: {output_file}")
        print(f"  Total pairs: {len(data_pairs)}")
        return True
    
    except OSError as e:
        print(f"❌ Error writing: {e}")
        return False


# ========================================================================
# MAIN: Usage examples
# ========================================================================

if __name__ == "__main__":
    
    # ← FIX: Dùng raw string (r'...') hoặc forward slash (/)
    
    # Ví dụ 1: H2 file
    h2_file = r'P:\THESIS\H2_ADAPTCUT_6o_04_30_result.txt'
    # Hoặc: h2_file = 'P:/THESIS/H2_ADAPTCUT_6o_04_30_result.txt'
    
    # Ví dụ 2: BeH2 file
    beh2_file = r'P:\THESIS\realHA_ADAPT_BeH2_HF_r225_norm1e-4_gtol-4_result.txt'
    # Hoặc: beh2_file = 'P:/THESIS/realHA_ADAPT_BeH2_HF_r225_norm1e-4_gtol-4_result.txt'
    
    print("="*80)
    print("EXTRACT ENERGY AND NORM DATA")
    print("="*80)
    print()
    
    # Uncomment một trong hai để test:
    
    # Test BeH2
    print("Testing BeH2 file:")
    extract_iteration_data(
        beh2_file,
        r'P:\THESIS\realHA_ADAPT_BeH2_HF_r225_norm1e-4_gtol-4_result.txt',
        target_energy=-15.583520789378,
        precision=5
    )
    
    # Test H2
    # print("Testing H2 file:")
    # extract_iteration_data(
    #     h2_file,
    #     r'P:\THESIS\H2_energy_norm.txt'
    # )