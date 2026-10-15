"""
Extract max gradient từ file có structure:
- CASLIST_a: ... (bắt đầu block)
- Nhiều iterations với "Add operator X"
- Uncertainty: ... gradient values (dòng chứa list gradient)
- <S^2> of final state: ... (kết thúc block)

Output: n cột (n blocks), mỗi cột là các max gradients theo thứ tự
"""

import re
import sys

def extract_blocks(input_file):
    """
    Tách file thành các blocks (từ CASLIST_a đến <S^2>)
    Return: list of (block_num, block_content)
    """
    with open(input_file, 'r') as f:
        content = f.read()
    
    # Pattern: CASLIST_a: ... <S^2> of final state
    blocks = []
    block_pattern = r"CASLIST_a:(.*?)(?=<S\^2> of final state|$)"
    
    matches = re.finditer(block_pattern, content, re.DOTALL)
    
    for i, match in enumerate(matches, 1):
        block_content = "CASLIST_a:" + match.group(1)
        blocks.append((i, block_content))
    
    return blocks

def extract_add_operators(block_content):
    """
    Từ 1 block, extract tất cả "Add operator X"
    Return: list of operator indices
    """
    # Pattern: "Add operator   123" hoặc "Add operator 123"
    pattern = r"Add operator\s+(\d+)"
    matches = re.findall(pattern, block_content)
    return [int(m) for m in matches]

def extract_gradients_from_uncertainty(block_content):
    """
    Từ dòng "Uncertainty: X.XXX" hoặc "Measure Operator Pool Gradients:" tìm list gradients
    Pattern: list format [val1, val2, ...]
    Return: list of floats
    """
    # Tìm list gradient sau dòng "Measure Operator Pool Gradients:" hoặc tương tự
    # Hoặc tìm trong dòng có format "[val1, val2, ...]"
    
    gradients = []
    
    # Tìm các dòng có format số trong dòng chứa nhiều số (gradient list)
    lines = block_content.split('\n')
    
    for i, line in enumerate(lines):
        # Tìm dòng có "Measure" hoặc chứa nhiều số float
        if 'Measure' in line or 'Pool Gradients' in line or 'Uncertainty' in line:
            # Kiếm trong dòng này và các dòng sau
            # Tìm pattern như: [number, number, ...] hoặc từ dòng kế
            remaining_text = '\n'.join(lines[i:i+10])
            
            # Extract tất cả số float từ dòng này
            nums = re.findall(r'[-+]?[\d.]+[eE]?[-+]?\d*', remaining_text)
            if nums:
                # Lọc ra các số có dấu - hoặc có dấu . để xác nhận là gradient
                grad_list = [float(n) for n in nums if '.' in n or 'e' in n.lower()]
                if len(grad_list) > 5:  # Phải có ít nhất vài gradient
                    gradients = grad_list
                    break
    
    return gradients

def get_max_grad_for_block(block_num, block_content):
    """
    Từ 1 block, lấy max gradient của các operator được add
    Return: list of gradient values (max grad của mỗi lần add)
    """
    # Lấy danh sách operator được add
    added_ops = extract_add_operators(block_content)
    
    # Lấy gradient list từ block
    all_grads = extract_gradients_from_uncertainty(block_content)
    
    print(f"Block {block_num}:")
    print(f"  Operators added: {len(added_ops)} lần")
    print(f"  Total gradients found: {len(all_grads)}")
    
    if not added_ops or not all_grads:
        print(f"  ⚠️  Missing data!")
        return []
    
    # Lấy gradient của mỗi operator được add
    max_grads = []
    for op_idx in added_ops:
        if op_idx < len(all_grads):
            max_grads.append(all_grads[op_idx])
        else:
            print(f"  ⚠️  Operator {op_idx} vượt quá bounds ({len(all_grads)})")
    
    print(f"  Max gradients collected: {len(max_grads)}")
    
    return max_grads

def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_grad_from_caslist_blocks.py <input_file> [output_file] [decimal_places]")
        print("\nExample:")
        print("  python extract_grad_from_caslist_blocks.py vqe_result.txt gradients_output.txt")
        print("  python extract_grad_from_caslist_blocks.py vqe_result.txt gradients_output.txt 10")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "max_grad_by_block.txt"
    decimal_places = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    
    print("="*80)
    print("EXTRACT GRADIENTS FROM CASLIST BLOCKS")
    print("="*80)
    print(f"Input: {input_file}\n")
    
    # Extract blocks
    blocks = extract_blocks(input_file)
    print(f"Found {len(blocks)} blocks\n")
    
    if not blocks:
        print("❌ No blocks found!")
        sys.exit(1)
    
    # Extract max gradients từ mỗi block
    all_data = {}
    for block_num, block_content in blocks:
        max_grads = get_max_grad_for_block(block_num, block_content)
        if max_grads:
            all_data[block_num] = max_grads
    
    # Write output (tab-separated, Excel-friendly)
    print(f"\n" + "="*80)
    print("WRITING OUTPUT")
    print("="*80)
    
    if not all_data:
        print("❌ No gradients extracted!")
        sys.exit(1)
    
    # Tìm số hàng max
    max_rows = max(len(grads) for grads in all_data.values())
    
    with open(output_file, 'w') as f:
        # Header: block numbers
        block_nums = sorted(all_data.keys())
        header = "\t".join(f"Block_{num}" for num in block_nums)
        f.write("Block\t" + header + "\n")
        
        # Dữ liệu
        for row_idx in range(max_rows):
            row_values = []
            for block_num in block_nums:
                if row_idx < len(all_data[block_num]):
                    val = all_data[block_num][row_idx]
                    formatted = f"{val:.{decimal_places}f}"
                    row_values.append(formatted)
                else:
                    row_values.append("")
            
            f.write("\t".join(row_values) + "\n")
    
    print(f"✓ Output written to: {output_file}")
    print(f"  Số cột: {len(all_data)}")
    print(f"  Số hàng max: {max_rows}")
    print(f"  Format: Tab-separated (Excel-friendly)")
    print(f"\n💡 Tip: Copy-paste vào Excel tự động phân cột!")

if __name__ == "__main__":
    main()