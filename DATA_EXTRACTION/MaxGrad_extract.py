"""
Extract Max grad of operators từ file VQE output
Mỗi cột tương ứng với 1 bondlength, mỗi hàng là 1 gradient value
Output: Tab-separated (tự động phân cột Excel)
"""
 
import re
import sys
 
def parse_gradient_list(grad_string):
    """
    Parse gradient list từ format: [np.float64(...), np.float64(...), ...]
    Return: list of floats
    """
    # Tìm tất cả np.float64(number)
    pattern = r'np\.float64\(([-\d.eE+]+)\)'
    matches = re.findall(pattern, grad_string)
    
    if not matches:
        return []
    
    return [float(m) for m in matches]
 
def extract_max_grad_by_bondlength(input_file):
    """
    Extract max grad từng bondlength
    Return: dict {bondlength: [grad_values]}
    """
    with open(input_file, 'r') as f:
        content = f.read()
    
    bondlength_pattern = r"Bondlength:\s+([\d.]+)"
    max_grad_pattern = r"Max grad of operators:\s+(\[.*?\])"
    
    # Tìm tất cả Bondlength
    bondlengths = re.findall(bondlength_pattern, content)
    
    # Tìm tất cả Max grad (greedy, sẽ match tới `]` cuối cùng)
    max_grads = re.findall(max_grad_pattern, content, re.DOTALL)
    
    print(f"Tìm được {len(bondlengths)} bondlengths")
    print(f"Tìm được {len(max_grads)} max_grad lists")
    
    if len(bondlengths) != len(max_grads):
        print(f"⚠️  Cảnh báo: số bondlengths ({len(bondlengths)}) != "
              f"số max_grad ({len(max_grads)})")
    
    # Parse từng max_grad
    data = {}
    for i, (r, grad_str) in enumerate(zip(bondlengths, max_grads)):
        r_val = float(r)
        grad_values = parse_gradient_list(grad_str)
        
        print(f"Bondlength {r_val}: {len(grad_values)} gradients")
        
        if grad_values:
            data[r_val] = grad_values
    
    return data
 
def write_output(data, output_file, decimal_places=12):
    """
    Ghi output: Tab-separated (Excel-friendly)
    Mỗi cột là 1 bondlength, mỗi hàng là 1 gradient (định dạng số thập phân)
    """
    # Sắp xếp bondlengths
    bondlengths = sorted(data.keys())
    
    # Tìm số hàng max
    max_rows = max(len(data[r]) for r in bondlengths) if data else 0
    
    print(f"\nGhi output:")
    print(f"  Số cột (bondlengths): {len(bondlengths)}")
    print(f"  Số hàng max: {max_rows}")
    print(f"  Format: Tab-separated (để copy-paste vào Excel)")
    print(f"  Số chữ số thập phân: {decimal_places}")
    
    with open(output_file, 'w') as f:
        # Header: bondlengths (tab-separated)
        header = "\t".join(f"{r:.2f}" for r in bondlengths)
        f.write("bondlength\t" + header + "\n")
        
        # Dữ liệu: mỗi hàng là gradient tại index đó (tab-separated)
        for row_idx in range(max_rows):
            row_values = []
            for r in bondlengths:
                if row_idx < len(data[r]):
                    # Format số thập phân (không dùng e-notation)
                    val = data[r][row_idx]
                    formatted = f"{val:.{decimal_places}f}"
                    row_values.append(formatted)
                else:
                    row_values.append("")  # Empty cell
            
            f.write("\t".join(row_values) + "\n")
    
    print(f"✓ Output written to: {output_file}")
 
def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_max_grad_by_bondlength.py <input_file> [output_file] [decimal_places]")
        print("\nExample:")
        print("  python extract_max_grad_by_bondlength.py DF_H6_result.txt gradient_output.txt")
        print("  python extract_max_grad_by_bondlength.py DF_H6_result.txt gradient_output.txt 10")
        print("\nNotes:")
        print("  - Output là tab-separated (auto copy-paste vào Excel)")
        print("  - Default: 12 chữ số thập phân")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "max_grad_by_bondlength.txt"
    decimal_places = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    
    print("="*80)
    print("EXTRACT MAX GRAD BY BONDLENGTH")
    print("="*80)
    print(f"Input: {input_file}")
    print(f"Output: {output_file}\n")
    
    # Parse input
    data = extract_max_grad_by_bondlength(input_file)
    
    if not data:
        print("❌ No data found!")
        sys.exit(1)
    
    # Write output
    write_output(data, output_file, decimal_places=decimal_places)
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    for r in sorted(data.keys()):
        print(f"r={r:.2f}: {len(data[r])} gradients, "
              f"min={min(data[r]):.6e}, max={max(data[r]):.6e}")
    
    print("\n💡 Tip: Copy dữ liệu từ file .txt và paste vào Excel tự động phân cột!")
 
if __name__ == "__main__":
    main()
 
 