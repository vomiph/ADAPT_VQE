def filter_lines_by_char(input_file, output_file, target_char):
    try:
        # Mở file nguồn để đọc và file đích để ghi
        with open(input_file, 'r', encoding='utf-8') as f_in, \
             open(output_file, 'w', encoding='utf-8') as f_out:
            
            count = 0
            for line in f_in:
                # Kiểm tra nếu kí tự mục tiêu nằm trong dòng
                if target_char in line:
                    f_out.write(line)
                    count += 1
            
            print(f"Xong! Đã lọc {count} dòng vào file '{output_file}'.")
            
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file input. Vui lòng kiểm tra lại đường dẫn.")
    except Exception as e:
        print(f"Có lỗi xảy ra: {e}")

# --- CẤU HÌNH TẠI ĐÂY ---
input_path = 'Plot.txt'      # Tên file cần đọc
output_path = 'Split_plot.txt'    # Tên file sẽ lưu
char_to_find = 'Norm of'            # Kí tự bạn muốn tìm (ví dụ: dấu @)

# Chạy chương trình
filter_lines_by_char(input_path, output_path, char_to_find)