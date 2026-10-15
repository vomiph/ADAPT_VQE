import re

def process_adapt_log(input_file_path, output_file_path):
    with open(input_file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Bóc tách Block 1: Bắt đầu từ 'Bondlength' đầu tiên đến 'Final ADAPT-VQE energy:' đầu tiên
    block_matches = list(re.finditer(r'Bondlength:', content))
    if not block_matches:
        print("Không tìm thấy cấu trúc dữ liệu hợp lệ (Bondlength).")
        return
    
    start_pos = block_matches[0].start()
    end_match = re.search(r'Final ADAPT-VQE energy:', content[start_pos:])
    
    if end_match:
        block_1_text = content[start_pos : start_pos + end_match.start()]
    else:
        # Nếu block chưa kết thúc hoàn toàn bằng dòng Final, lấy hết phần còn lại từ Bondlength đầu tiên
        block_1_text = content[start_pos:]

    # Tìm tất cả các phân đoạn Iteration trong Block 1
    # Mỗi iteration bắt đầu bằng "ADAPT-VQE iteration:"
    iter_chunks = re.split(r'ADAPT-VQE iteration:\s+', block_1_text)
    
    # Dòng tiêu đề cho file kết quả đầu ra
    output_lines = [f"{'Block':<8}{'Iter':<8}{'Parameter':<18}{'Gradient':<18}{'Energy':<18}"]

    # Duyệt qua từng iteration tìm được (bỏ phần text rác trước Iteration 0)
    for chunk in iter_chunks[1:]:
        # 1. Lấy số thứ tự Iteration
        iter_num_match = re.match(r'(\d+)', chunk)
        if not iter_num_match:
            continue
        iter_num = int(iter_num_match.group(1))

        # 2. Xây dựng bộ tra cứu Gradient cho các toán tử trong Iteration hiện tại
        # Các dòng chứa thông tin gradient nằm giữa "Measure Operator Pool Gradients:" và "Norm of <[H,A]>"
        grad_dict = {}
        grad_section = re.search(r'Measure Operator Pool Gradients:(.*?)Norm of <\[H,A\]>', chunk, re.DOTALL)
        if grad_section:
            # Tìm các dòng có định dạng: [Mã toán tử] [Giá trị Gradient] [Ký hiệu cấu trúc toán tử]
            # Ví dụ: "  337  -0.22244441      (2' 1' 6  3  ) : ..."
            lines = grad_section.group(1).split('\n')
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        op_id = int(parts[0])
                        grad_val = float(parts[1])
                        grad_dict[op_id] = grad_val
                    except ValueError:
                        continue

        # 3. Tìm phần New ansatz để lấy tham số và mã toán tử mới nhất
        ansatz_section = re.search(r'-----------New ansatz-----------(.*)', chunk, re.DOTALL)
        coeff_val = "N/A"
        grad_val_final = "N/A"
        
        if ansatz_section:
            # Tìm dòng đầu tiên có chứa số thứ tự toán tử (thường là số 0 hoặc số nhỏ nhất trong list)
            # Định dạng: [STT trong list] [Giá trị Coeff] [Tên toán tử]
            # Ví dụ: "    0  -0.73043048      (2' 2' 3  3  ) : ..." 
            # Hoặc trường hợp Iteration 0: "  0   0.36160322      (2' 1' 6  3  ) : ..."
            ansatz_lines = ansatz_section.group(1).split('\n')
            for a_line in ansatz_lines:
                a_parts = a_line.strip().split()
                if len(a_parts) >= 3 and a_parts[0].isdigit():
                    try:
                        coeff_val = float(a_parts[1])
                        # Xác định mã toán tử bằng cách tìm số đầu tiên đứng trước dấu mở ngoặc (
                        # Ví dụ trong chuỗi gốc: "Add operator  337" hoặc so khớp dựa trên cấu trúc Term
                        # Tuy nhiên cách chính xác nhất là lấy từ dòng "Add operator XYZ" trước phần PARAMETERS
                        break
                    except ValueError:
                        continue

        # Tra cứu số hiệu toán tử được add vào tại iteration này (ví dụ: "Add operator  337")
        op_added_match = re.search(r'Add operator\s+(\d+)', chunk)
        if op_header := op_added_match:
            op_id_added = int(op_header.group(1))
            # Lấy giá trị gradient tuyệt đối/thực tế từ bảng tra cứu ở trên dựa vào ID toán tử vừa add
            if op_id_added in grad_dict:
                grad_val_final = grad_dict[op_id_added]

        # 4. Tìm giá trị Energy ngay sau chữ "Finished:"
        energy_match = re.search(r'Finished:\s+([-\d.]+)', chunk)
        energy_val = energy_match.group(1) if energy_match else "N/A"

        # Định dạng dòng xuất ra (5 cột thẳng hàng)
        line_str = f"{1:<8}{iter_num:<8}{str(coeff_val):<18}{str(grad_val_final):<18}{str(energy_val):<18}"
        output_lines.append(line_str)

    # Ghi kết quả ra file txt mới
    with open(output_file_path, 'w', encoding='utf-8') as f_out:
        f_out.write('\n'.join(output_lines))
        
    print(f"Đã xử lý xong! Kết quả được lưu tại: {output_file_path}")

# --- HƯỚNG DẪN CHẠY CODE ---
# Thay đổi đường dẫn file input và output cho phù hợp với máy của bạn
input_file = "BeH2_ADAPTCUT_ROBMP2_r26_result.txt"
output_file = "output1_ROBMP2_BeH2_r26.txt"

process_adapt_log(input_file, output_file)