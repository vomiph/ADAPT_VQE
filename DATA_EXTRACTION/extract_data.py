import re

def extract_structure_by_energy(input_file, output_file, target_energy, precision=8):
    with open(input_file, 'r', encoding='utf-8') as f:
        content = f.read()

    blocks = re.split(r'(?=n_frozen: 0)', content)
    
    found = False
    target_val = round(float(target_energy), precision)

    with open(output_file, 'w', encoding='utf-8') as f_out:
        for block in blocks:
            if not block.strip():
                continue

            match = re.search(r'Final ADAPT-VQE energy:\s*([\d\.-]+)', block)
            
            if match:
                current_energy = float(match.group(1))
                
                if round(current_energy, precision) == target_val:
                    f_out.write(block)
                    f_out.write("\n" + "-"*50 + "\n")
                    found = True
                    print(f"Đã tìm thấy cấu trúc với năng lượng: {current_energy}")

    if not found:
        print(f"Không tìm thấy cấu trúc nào có năng lượng xấp xỉ {target_val} với độ chính xác {precision}.")
    else:
        print(f"Kết quả đã được ghi vào file: {output_file}")
def filter_lines_by_char(input_file, output_file, target_char):
    try:
        with open(input_file, 'r', encoding='utf-8') as f_in, \
             open(output_file, 'w', encoding='utf-8') as f_out:
            
            count = 0
            for line in f_in:
                if target_char in line:
                    f_out.write(line)
                    count += 1
            
            print(f"Xong! Đã lọc {count} dòng vào file '{output_file}'.")
            
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file input. Vui lòng kiểm tra lại đường dẫn.")
    except Exception as e:
        print(f"Có lỗi xảy ra: {e}")


def clean_and_format_plot(input_file, output_file, terms_to_remove):
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()

        for term in terms_to_remove:
            content = content.replace(term, "")

        content = content.replace(".", ",")

        with open(output_file, 'w', encoding='utf-8') as f_out:
            f_out.write(content)
            
        print(f"--- Đã xử lý xong! File kết quả: {output_file} ---")

    except FileNotFoundError:
        print("Không tìm thấy file Split_Plot.txt")

keywords = ["Finished:", "Norm of <[H,A]> =", "*"]

input_txt = 'P:\THESIS\H6_NO_AdaptDF_r10_15_step01_norm1e-4_grad1e-5_result.txt'  

energies = [-3.363169626777858, -3.340295100647651,  -3.306374544457019, -3.267756043881170, -3.228277442983203, -3.190253971865157]
sai_so = 5

a = 'Norm of <[H,A]>'
b = 'Finished' 
for i in range(len(energies)):
    input_path = f'Block_Plot_{i}.txt'    
    output_path = f'Split_plot_{i}.txt' 
    output_txt = f'Block_Plot_{i}.txt' 
    extract_structure_by_energy(input_txt, output_txt, energies[i], sai_so)
    char_to_find = a

    filter_lines_by_char(input_path, output_path, char_to_find)

    clean_and_format_plot(f"Split_Plot_{i}.txt", f"Result_Plot_{i}.txt", keywords)