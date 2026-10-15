import re

def extract_last_iteration_parameters_v4(input_file_path, output_file_path):
    with open(input_file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Bóc tách Block 1 (Từ 'Bondlength:' đầu tiên đến 'Final ADAPT-VQE energy:' đầu tiên)
    block_matches = list(re.finditer(r'Bondlength:', content))
    if not block_matches:
        print("Không tìm thấy dữ liệu 'Bondlength:' hợp lệ.")
        return
    
    start_pos = block_matches[0].start()
    end_match = re.search(r'Final ADAPT-VQE energy:', content[start_pos:])
    
    if end_match:
        block_1_text = content[start_pos : start_pos + end_match.start()]
    else:
        block_1_text = content[start_pos:]

    # 2. Tìm tất cả các đoạn "ADAPT-VQE iteration:" trong Block 1
    iter_chunks = re.split(r'ADAPT-VQE iteration:\s+', block_1_text)
    
    if len(iter_chunks) <= 1:
        print("Không tìm thấy iteration nào trong Block 1.")
        return

    # Lấy phần văn bản của iteration cuối cùng trước khi kết thúc block
    last_iter_chunk = iter_chunks[-1]
    
    iter_num_match = re.match(r'(\d+)', last_iter_chunk)
    last_iter_num = iter_num_match.group(1) if iter_num_match else "Unknown"
    print(f"Đang xử lý file: {input_file_path}")
    print(f"-> Phát hiện Iteration cuối cùng của Block 1 là Iteration {last_iter_num}")

    # 3. Quét tất cả các dòng trong iteration cuối để tìm cặp (Số thứ tự gốc, Giá trị tham số)
    lines = last_iter_chunk.split('\n')
    parsed_parameters = []

    for line in lines:
        line_clean = line.strip()
        parts = line_clean.split()
        
        # Một dòng chứa toán tử hợp lệ phải:
        # - Có ít nhất 2 phần tử trở lên
        # - Phần tử đầu tiên là số nguyên (Index của toán tử)
        # - Dòng đó phải chứa ký tự dấu đóng mở ngoặc '(' hoặc dấu hai chấm ':' (đặc trưng của dòng in toán tử)
        if len(parts) >= 2 and parts[0].isdigit() and ("(" in line_clean or ":" in line_clean):
            try:
                idx = int(parts[0])
                coeff_val = float(parts[1])
                parsed_parameters.append((idx, coeff_val))
            except ValueError:
                continue

    if not parsed_parameters:
        print("[-] Vẫn không trích xuất được tham số nào. Vui lòng kiểm tra lại cấu trúc file.")
        return

    # Sử dụng dict để loại bỏ trùng lặp nếu trùng index (giữ lại giá trị xuất hiện sau cùng)
    unique_params = {}
    for idx, coeff in parsed_parameters:
        unique_params[idx] = coeff
    
    # Sắp xếp lại theo thứ tự Index gốc từ nhỏ đến lớn (0 -> cuối)
    ordered_list = sorted(unique_params.items(), key=lambda x: x[0])

    # Tách riêng danh sách chỉ chứa các giá trị tham số (Coeff)
    coeff_only_list = [coeff for idx, coeff in ordered_list]

    # ĐẢO NGƯỢC mảng giá trị tham số này để lấy từ CUỐI NGƯỢC VỀ 0
    coeff_only_list.reverse()

    # 4. Ghi dữ liệu ra file output .txt thành 3 cột thẳng hàng
    # Cột thứ 2 (Index) sẽ tự động chạy tăng dần từ 0, 1, 2... cho đến hết nhờ enumerate
    output_lines = [f"{'Block':<10}{'Index':<10}{'Parameter_Value':<20}"]
    
    for new_idx, coeff in enumerate(coeff_only_list):
        line_str = f"{1:<10}{new_idx:<10}{str(coeff):<20}"
        output_lines.append(line_str)

    with open(output_file_path, 'w', encoding='utf-8') as f_out:
        f_out.write('\n'.join(output_lines))
        
    print(f"[+] Xử lý thành công! Đã trích xuất {len(coeff_only_list)} toán tử.")
    print(f"    Kết quả lưu tại: {output_file_path}\n")

# --- CHẠY THỰC THI ---
extract_last_iteration_parameters_v4(
    input_file_path="BeH2_ADAPT_r26_result.txt", 
    output_file_path="output2_ADAPT_BeH2_r26.txt"
)