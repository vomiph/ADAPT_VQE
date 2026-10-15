import re

def extract_energies(input_filename, output_filename):
    """
    Trích xuất các giá trị năng lượng sau chuỗi "Finished:" từ file văn bản.
    """
    try:
        with open(input_filename, 'r', encoding='utf-8') as infile:
            lines = infile.readlines()

        energies = []
        for line in lines:
            if "Finished:" in line:
                # Tách chuỗi tại vị trí "Finished:" và lấy phần phía sau
                parts = line.split("Finished:")
                if len(parts) > 1:
                    energy_str = parts[1].strip()
                    
                    # Dùng Regex để tìm giá trị số (bao gồm cả số âm và số thập phân)
                    match = re.search(r'[-+]?\d*\.\d+|\d+', energy_str)
                    if match:
                        # Thay thế dấu chấm thành dấu phẩy cho số thập phân
                        energy_val = match.group(0).replace('.', ',')
                        energies.append(energy_val)

        # Ghi kết quả ra file output
        with open(output_filename, 'w', encoding='utf-8') as outfile:
            for energy in energies:
                outfile.write(energy + '\n')

        print(f"Hoàn thành! Đã trích xuất thành công {len(energies)} giá trị.")
        print(f"Kết quả đã được lưu vào file: '{output_filename}'")

    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file '{input_filename}'. Vui lòng đảm bảo file đang nằm cùng thư mục với script này.")
    except Exception as e:
        print(f"Đã xảy ra lỗi không mong muốn: {e}")

if __name__ == "__main__":
    # Bạn có thể thay đổi tên file đầu vào và đầu ra ở đây
    # Đảm bảo bạn đã đổi tên file dữ liệu của mình thành "input.txt" 
    # HOẶC sửa chữ "input.txt" dưới đây thành "realHA_ADAPT_BeH2_HF_r225_norm1e-4_gtol-4_result_2.txt"
    INPUT_FILE = "P:/THESIS/realHA_ADAPT_BeH2_HF_r225_norm1e-4_gtol-4_result.txt"
    OUTPUT_FILE = "output.txt"
    
    extract_energies(INPUT_FILE, OUTPUT_FILE)